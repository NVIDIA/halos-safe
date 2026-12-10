# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materialize reusable scalar measurements and scenario vectors as plain Parquets."""

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from halos_safe.schema.data_science import read_dataset


def augment_dataset(config: dict) -> None:
    """Extract multiple CL scalars, OL reductions and scenario features once.

    Args:
        config: Resolved data_science/extract_features configuration. Each metrics entry
            selects a CL summary and optional clip bounds. Each control_variates entry names
            an OL metric, optional clip bounds and reductions. Extractors receive unique
            clip/time references at their configured first or last OL observation, and
            return aligned values/start_us/end_us frames.

    Write paired and unpaired Parquets plus the extraction config to a fresh directory.
    Retain raw measurements and individual rollouts. Clip derived CL scalars and OL samples
    before reduction when configured; preserve NaN. Each consumer chooses columns and rows.
    """
    root = Path(config["output_dir"])
    if root.exists():
        raise FileExistsError(root)
    pairs, unpaired, source = read_dataset(config["dataset_dir"])
    if not config["feature_extractors"]:
        raise ValueError("Require at least one feature extractor")
    for spec in [*config["metrics"].values(), *config["control_variates"].values()]:
        if spec["clip"] is not None:
            bounds = np.asarray(spec["clip"], dtype=float)
            if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
                raise ValueError("Clip bounds must be a finite ordered pair or null")
    generated = ["timestamp_us", *config["metrics"]]
    for key, spec in config["control_variates"].items():
        generated.extend(f"{key}_{reduction}" for reduction in spec["reductions"])
    for key in config["feature_extractors"]:
        generated.extend([key, key + "_start_us", key + "_end_us"])
    if (
        any(not isinstance(key, str) or not key for key in generated)
        or len(set(generated)) != len(generated)
        or set(generated).intersection(set(pairs.columns) | set(unpaired.columns))
    ):
        raise ValueError(
            "Generated feature and metric column names must be unique and not overwrite raw data"
        )

    for key, spec in config["metrics"].items():
        values = []
        if not pairs.empty:
            column = source.summary_names.index(spec["summary"])
            values = [row[column] for row in pairs.summary_values]
        pairs[key] = pd.Series(values, dtype=float)
        if spec["clip"] is not None:
            pairs[key] = pairs[key].clip(*spec["clip"])
    for frame in [pairs, unpaired]:
        frame["timestamp_us"] = pd.Series(
            [int(times[-1]) for times in frame.metric_timestamps_us], dtype=np.int64
        )
        for key, spec in config["control_variates"].items():
            column = source.metric_names.index(spec["metric"])
            observations = [np.stack(sequence)[:, column] for sequence in frame.metric_values]
            if spec["clip"] is not None:
                observations = [np.clip(values, *spec["clip"]) for values in observations]
            for name in spec["reductions"]:
                reduction = {
                    "mean": np.mean,
                    "min": np.min,
                    "max": np.max,
                    "last": lambda values: values[-1],
                }[name]
                frame[f"{key}_{name}"] = pd.Series(
                    [float(reduction(values)) for values in observations], dtype=float
                )

    for key, specification in config["feature_extractors"].items():
        options = dict(specification)
        observation = options.pop("reference_observation", "last")
        if observation not in ("first", "last"):
            raise ValueError(f"Unknown reference_observation for {key}: {observation}")
        lookup_keys = []
        for frame in [pairs, unpaired]:
            keys = frame[["clip_id", "timestamp_us"]].copy()
            if observation == "first":
                keys["timestamp_us"] = frame.metric_timestamps_us.map(
                    lambda times: times[0]
                ).astype("int64")
            lookup_keys.append(keys)
        references = pd.concat(lookup_keys, ignore_index=True).drop_duplicates(ignore_index=True)
        features: pd.DataFrame = hydra.utils.call(
            OmegaConf.create(options), references=references, _convert_="all"
        )
        if not features.index.equals(references.index) or list(features.columns) != [
            "values",
            "start_us",
            "end_us",
        ]:
            raise ValueError("Feature extractor must return aligned values/start_us/end_us rows")
        vectors = [np.asarray(value) for value in features["values"]]
        if any(
            vector.ndim != 1
            or not vector.size
            or vector.shape != vectors[0].shape
            or vector.dtype.kind not in "fiu"
            or not np.isfinite(vector).all()
            for vector in vectors
        ):
            raise ValueError("Feature vectors must be finite and have consistent width")
        bounds = features[["start_us", "end_us"]].to_numpy()
        if (
            bounds.dtype.kind not in "iu"
            or np.any(bounds[:, 0] > bounds[:, 1])
            or np.any(bounds[:, 1] > references.timestamp_us.to_numpy())
        ):
            raise ValueError("Feature contexts must end at or before their reference")
        indexed = pd.concat([references, features], axis=1).set_index(["clip_id", "timestamp_us"])
        for frame, keys in zip([pairs, unpaired], lookup_keys, strict=True):
            positions = pd.MultiIndex.from_frame(keys)
            selected = indexed.reindex(positions)
            frame[key] = pd.Series(selected["values"].to_list(), dtype=object)
            frame[key + "_start_us"] = pd.Series(selected["start_us"].to_numpy(), dtype=np.int64)
            frame[key + "_end_us"] = pd.Series(selected["end_us"].to_numpy(), dtype=np.int64)

    root.mkdir(parents=True, exist_ok=False)
    pairs.to_parquet(root / "pairs.parquet", index=False)
    unpaired.to_parquet(root / "unpaired_open_loop.parquet", index=False)
    OmegaConf.save(OmegaConf.create(config), root / "config.yaml")
