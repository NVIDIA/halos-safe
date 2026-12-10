# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Estimate full-population metrics using public x4val learners and estimators."""

import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from x4val.base import MeanEstimate
from x4val.methods.simple_mc import SimpleMC
from x4val.methods.x4val import X4Val


def run_estimation(config: DictConfig) -> dict:
    """Estimate with direct control variates or a cross-fitted neural surrogate.

    Args:
        config: Resolved data_science/estimate settings. Other policy datasets are
            training-only; only the target snapshot supplies estimation populations.

    Returns:
        JSON-compatible estimates, confidence bounds, sample counts and MC cost projection.
        Also writes results.json and config.yaml to a fresh output directory.
    """
    config = config.copy()
    destination = Path(config.output_dir)
    if destination.exists():
        raise FileExistsError(destination)
    confidence = config.confidence_level
    if not 0 < confidence < 1:
        raise ValueError("confidence_level must be between zero and one")
    if config.auxiliary_dataset_dirs and not config.allow_auxiliary_training:
        raise ValueError(f"{config.method_name} cannot train on auxiliary policy datasets")
    roots = [Path(config.dataset_dir).resolve()]
    roots.extend(Path(root).resolve() for root in config.auxiliary_dataset_dirs)
    if len(set(roots)) != len(roots):
        raise ValueError("Target and auxiliary dataset directories must be distinct")
    metric = config.metric_key
    for keys in (config.feature_keys, config.control_variate_keys):
        if len(keys) != len(set(keys)):
            raise ValueError("Feature and control lists must each contain unique columns")
    columns = list(dict.fromkeys([*config.feature_keys, *config.control_variate_keys]))
    pairs, scenarios, counts = load_evaluation_tables(roots[0], metric, columns)
    shapes = {key: np.shape(pairs[key].iat[0]) for key in columns}
    if any(shapes[key] for key in config.control_variate_keys):
        raise ValueError("Control variates must be scalar columns")
    config.feature_dim = sum(math.prod(shapes[key]) for key in config.feature_keys)
    auxiliaries = []
    auxiliary_counts = []
    for root in roots[1:]:
        frame, _, summary = load_evaluation_tables(
            root, metric, columns, load_scenarios=False
        )
        if any(np.shape(frame[key].iat[0]) != shape for key, shape in shapes.items()):
            raise ValueError("Feature shapes must agree across policies")
        auxiliaries.append(frame)
        auxiliary_counts.append(summary)
    estimator = hydra.utils.instantiate(config.method, _convert_="all")
    estimate = estimator.estimate_mean(pairs, auxiliaries, scenarios, config)
    baseline = SimpleMC().estimate_mean(pairs, [], scenarios, config)
    report = {
        "schema_version": 2,
        "method": config.method_name,
        "metric_key": metric,
        "confidence_level": confidence,
        "sampling_unit": "scene_window_mean",
        "feature_dim": config.feature_dim,
        "counts": {**counts, "auxiliary_policies": auxiliary_counts},
        config.method_name: _summarize_estimate(estimate, confidence),
        "simple_mc": _summarize_estimate(baseline, confidence),
        "precision": compare_precision(
            float(baseline.mean_var), float(estimate.mean_var), len(pairs), method=config.method_name
        ),
        "inputs": [],
        "x4val_version": version("x4val"),
    }
    for index, root in enumerate(roots):
        filenames = (
            ["pairs.parquet", "unpaired_open_loop.parquet"]
            if index == 0
            else ["pairs.parquet"]
        )
        for filename in filenames:
            with (root / filename).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            report["inputs"].append({"path": str(root / filename), "sha256": digest})
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    destination.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(config, destination / "config.yaml", resolve=True)
    (destination / "results.json").write_text(serialized)
    print(serialized, end="")
    return report


def load_evaluation_tables(
    root: str | Path,
    metric_key: str,
    feature_keys: list[str],
    load_scenarios: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read features, average repeat targets and require one scene window per clip.

    Args:
        root: Feature-extraction output directory.
        metric_key: Finite scalar CL target; missing values fail rather than select a population.
        feature_keys: Ordered finite scalar/vector inputs shared by all populations.
        load_scenarios: Read unused OL rows for the target policy only.

    Returns:
        Clip-indexed paired scenes, clip-disjoint unused scenarios, and preparation counts.
        Repeated rollouts must agree on their input features and reference timestamp.
    """
    if (
        not feature_keys
        or len(set(feature_keys)) != len(feature_keys)
        or metric_key in feature_keys
    ):
        raise ValueError("Select unique feature columns that do not include the target")
    if set(feature_keys) & {"pair_id", "scene_window_id", "clip_id", "timestamp_us"}:
        raise ValueError("Identity and reference columns cannot be predictor features")
    columns = ["clip_id", "timestamp_us", *feature_keys]
    pairs = pd.read_parquet(
        Path(root) / "pairs.parquet",
        columns=[
            "pair_id",
            "scene_window_id",
            *columns,
            metric_key,
        ],
    )
    if (
        pairs.empty
        or pairs[["pair_id", "scene_window_id", "clip_id"]].isna().any().any()
    ):
        raise ValueError("Require nonempty paired data with complete identities")
    if pairs.pair_id.duplicated().any():
        raise ValueError("Duplicate paired rollout identities")
    targets = pairs[metric_key].to_numpy(dtype=float)
    if not np.isfinite(targets).all():
        raise ValueError("Selected target must be finite on every paired rollout")
    pairs[metric_key] = targets
    shapes = _feature_shapes(pairs, feature_keys)
    scenes = []
    for _, repeats in pairs.groupby("scene_window_id", sort=True):
        row = repeats.iloc[0].copy()
        for key in columns:
            if any(not np.array_equal(value, row[key]) for value in repeats[key]):
                raise ValueError(f"Repeated rollout inputs disagree: {key}")
        row[metric_key] = repeats[metric_key].mean()
        scenes.append(row)
    labeled = pd.DataFrame(scenes).sort_values("clip_id").reset_index(drop=True)
    if labeled.clip_id.duplicated().any():
        raise ValueError(
            "Require one scene window per clip; select the desired windows first"
        )
    scenarios = pd.DataFrame(columns=columns)
    excluded = 0
    if load_scenarios:
        if len(labeled) < 2:
            raise ValueError("Require at least two paired scenes for mean variance")
        scenarios = pd.read_parquet(
            Path(root) / "unpaired_open_loop.parquet", columns=columns
        )
        if scenarios.clip_id.isna().any() or scenarios.clip_id.duplicated().any():
            raise ValueError("Unused OL rows must identify unique clips")
        overlap = scenarios.clip_id.isin(labeled.clip_id)
        excluded = int(overlap.sum())
        scenarios = (
            scenarios.loc[~overlap].sort_values("clip_id").reset_index(drop=True)
        )
        if len(scenarios) < 2:
            raise ValueError("Require at least two clip-disjoint unused OL scenarios")
        if _feature_shapes(scenarios, feature_keys) != shapes:
            raise ValueError("Paired and unused feature shapes differ")
    return (
        labeled.set_index("clip_id", drop=False),
        scenarios.set_index("clip_id", drop=False),
        {
            "paired_rollouts": len(pairs),
            "paired_scenes": len(labeled),
            "scenario_only_scenes": len(scenarios),
            "excluded_scenario_clips": excluded,
        },
    )


class CrossFittedX4Val(X4Val):
    """Use reproducible outer folds and support target-only fits with X4Val 0.1.0."""

    def estimate_mean(self, dataset, auxiliary_datasets, auxiliary_scenarios, cfg) -> MeanEstimate:
        if self.num_folds < 2 or len(dataset) < 2 * self.num_folds:
            raise ValueError("Require >=2 folds and at least two paired scenes per fold")
        if len(auxiliary_scenarios) < 2:
            raise ValueError("Require at least two unused OL scenarios")
        if cfg.metric_key == "metric_prediction":
            raise ValueError("X4Val reserves metric_prediction for its predictions")
        self.kfolds.random_state = cfg.random_seed
        # The pinned implementation concatenates its auxiliary tables even in a target-only run.
        return super().estimate_mean(
            dataset, auxiliary_datasets or [dataset.iloc[:0]], auxiliary_scenarios, cfg
        )


def compare_precision(
    mc_variance: float, x4val_variance: float, paired_scenes: int, *, method: str = "x4val"
) -> dict:
    """Project independent MC scene counts at fixed observed per-scene variance.

    Counts refer to scene means with the same repeat protocol. A positive MC
    variance cannot match zero estimated X4Val variance with any finite count;
    represent that case with null rather than nonstandard JSON infinity.

    Args:
        mc_variance: Variance of the Monte Carlo mean on the paired scenes.
        x4val_variance: Variance of the X4Val corrected mean.
        paired_scenes: Number of independent CL scene means in the baseline.
        method: Selected estimator name used to label the precision projection.

    Returns:
        Variance reduction and total/additional MC scenes needed at equal precision.
    """
    if (
        not np.isfinite([mc_variance, x4val_variance]).all()
        or min(mc_variance, x4val_variance) < 0
    ):
        raise ValueError("Mean variances must be finite and nonnegative")
    required = (
        math.ceil(paired_scenes * mc_variance / x4val_variance)
        if x4val_variance > 0
        else (0 if mc_variance == 0 else None)
    )
    return {
        "variance_reduction_fraction": 1 - x4val_variance / mc_variance
        if mc_variance > 0
        else None,
        "variance_reduction_factor": mc_variance / x4val_variance if x4val_variance > 0 else None,
        f"mc_scenes_for_{method}_precision": required,
        "additional_mc_scenes": max(0, required - paired_scenes) if required is not None else None,
        "mc_precision_requires_unbounded_samples": mc_variance > 0 and x4val_variance == 0,
    }


def _feature_shapes(frame: pd.DataFrame, keys: list[str]) -> list[tuple[int, ...]]:
    """Require finite numeric scalars or fixed-width vectors and return their shapes."""
    shapes = []
    for key in keys:
        values = [np.asarray(value) for value in frame[key]]
        if not values or any(
            value.ndim > 1
            or not value.size
            or value.dtype.kind not in "fiu"
            or not np.isfinite(value).all()
            or value.shape != values[0].shape
            for value in values
        ):
            raise ValueError(
                f"Require finite scalar or fixed-width vector features: {key}"
            )
        shapes.append(values[0].shape)
    return shapes


def _summarize_estimate(estimate: MeanEstimate, confidence_level: float) -> dict:
    """Convert public x4val estimates to finite JSON scalars and normal confidence bounds."""
    if (
        not np.isfinite([estimate.mean, estimate.mean_var]).all()
        or estimate.mean_var < 0
    ):
        raise ValueError("x4val produced an invalid estimate or mean variance")
    return {
        "mean": float(estimate.mean),
        "mean_variance": float(estimate.mean_var),
        "confidence_interval": [
            float(bound) for bound in estimate.confidence_interval(confidence_level)
        ],
    }
