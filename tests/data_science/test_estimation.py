# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise public x4val on extracted feature tables and compare precision."""

import json
from pathlib import Path
from typing import override

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.errors import MissingConfigException
from hydra.utils import instantiate
from scipy.stats import norm
from x4val.base import LearningAlgorithm
from x4val.methods.x4val import X4Val

from halos_safe.data_science.estimation import (
    CrossFittedX4Val,
    compare_precision,
    load_evaluation_tables,
    run_estimation,
)


def estimation_config(*overrides):
    config_dir = Path(__file__).parents[2] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(config_name="data_science/estimate", overrides=list(overrides))


class LinearLearner(LearningAlgorithm):
    """Fit an actual least-squares predictor while checking clip exclusion."""

    @override
    def fit(
        self,
        dataset,
        auxiliary_datasets,
        metric_key,
        control_variate_keys,
        feature_keys,
        paired_unpaired_ratio,
        random_seed=0,
    ):
        """Fit the target relation using all supplied training rows."""
        self.target_training_clips = set(dataset.clip_id)
        self.auxiliary_training_clips = [set(frame.clip_id) for frame in auxiliary_datasets]
        training = pd.concat([dataset, *auxiliary_datasets], ignore_index=True)
        x = np.column_stack([np.ones(len(training)), training.x])
        self.weights = np.linalg.lstsq(x, training[metric_key], rcond=None)[0]
        return self

    def predict(self, features, control_variates):
        """Predict only rows absent from this fold's target training population."""
        assert not set(features.index).intersection(self.target_training_clips)
        return pd.Series(
            self.weights[0] + self.weights[1] * features.x, index=features.index
        )


def test_ensemble_averages_independent_cached_backbones(tmp_path):
    settings = estimation_config().method.learning_algorithm
    settings.model_constructor.update(input_dim=1, hidden_dim=4, num_layers=1)
    settings.train_epochs = 1
    settings.cache_dir = str(tmp_path / "cache")
    learner = instantiate(settings, _convert_="all")
    x = np.linspace(-1.0, 1.0, 16)
    frame = pd.DataFrame({"x": x, "score": x * x}, index=np.arange(16)[::-1])

    def fit():
        return learner.fit(frame, [], "score", [], ["x"], 0.25, random_seed=17)

    prior_state = torch.get_rng_state()
    predictor = fit()
    assert torch.equal(torch.get_rng_state(), prior_state)
    predictions = [m.predict(frame[["x"]], frame[[]]) for m in predictor.members]
    assert len(predictions) == 3
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        assert not predictions[i].equals(predictions[j])
    expected = pd.Series(np.mean(predictions, axis=0, dtype=float), index=frame.index)
    pd.testing.assert_series_equal(predictor.predict(frame[["x"]], frame[[]]), expected)
    pd.testing.assert_series_equal(fit().predict(frame[["x"]], frame[[]]), expected)


def test_cross_fitting_uses_recorded_feature_values(tmp_path):
    keys = ["x", "embedding"]
    for name in ["target", "older"]:
        make_tables(tmp_path / name, prefix=name)
    pairs, scenarios, _ = load_evaluation_tables(tmp_path / "target", "score", keys)
    older, _, _ = load_evaluation_tables(tmp_path / "older", "score", keys)
    expected = pd.concat([pairs, scenarios, older])[keys]

    def check_features(frame):
        pd.testing.assert_frame_equal(frame[keys], expected.loc[frame.index, keys])

    class CheckingLearner(LinearLearner):
        def fit(self, dataset, auxiliary_datasets, *args, **kwargs):
            check_features(dataset)
            for auxiliary in auxiliary_datasets:
                check_features(auxiliary)
            return super().fit(dataset, auxiliary_datasets, *args, **kwargs)

        def predict(self, features, control_variates):
            check_features(features)
            return super().predict(features, control_variates)

    cfg = estimation_config("metric_key=score", "feature_keys=[x,embedding]")
    CrossFittedX4Val(CheckingLearner(), num_folds=4).estimate_mean(pairs, [older], scenarios, cfg)


def make_tables(root: Path, prefix="target", count=24):
    """Write feature-workflow Parquets with repeated rollouts and partially paired clips."""
    root.mkdir()
    rng = np.random.default_rng(51)
    x = rng.normal(size=count)
    rows = pd.DataFrame(
        {
            "clip_id": [f"{prefix}-{i}" for i in range(count)],
            "scene_window_id": [f"window-{prefix}-{i}" for i in range(count)],
            "pair_id": [f"pair-{prefix}-{i}" for i in range(count)],
            "timestamp_us": 100,
            "x": x,
            "embedding": [np.array([v, v * v]) for v in x],
            "score": 2 + 3 * x + rng.normal(scale=0.3, size=count),
        }
    )
    repeats = rows.copy()
    repeats["pair_id"] += "-repeat"
    repeats["score"] += 0.2
    pd.concat([rows, repeats]).to_parquet(root / "pairs.parquet", index=False)
    scenarios = rows.drop(columns=["pair_id", "scene_window_id", "score"]).copy()
    scenarios["clip_id"] += "-unpaired"
    scenarios = pd.concat(
        [scenarios, scenarios.iloc[[0]].assign(clip_id=f"{prefix}-0")]
    )
    scenarios.to_parquet(root / "unpaired_open_loop.parquet", index=False)
    return rows


def test_repeat_averaging_and_disjoint_scenarios(tmp_path):
    """Average repeats without giving heavily repeated clips extra estimation weight."""
    original = make_tables(tmp_path / "target")
    pairs, scenarios, counts = load_evaluation_tables(
        tmp_path / "target", "score", ["x"]
    )
    assert len(pairs) == len(original) == len(scenarios)
    np.testing.assert_allclose(pairs.score, original.sort_values("clip_id").score + 0.1)
    assert set(pairs.clip_id).isdisjoint(scenarios.clip_id)
    assert counts["paired_rollouts"] == 48
    assert counts["excluded_scenario_clips"] == 1


@pytest.mark.parametrize("count", [2, 24])
@pytest.mark.parametrize("optimize_weights", [False, True])
def test_direct_control_variates_without_model_or_embeddings(tmp_path, count, optimize_weights):
    """Recover the analytic correction and variance without fitting any surrogate."""
    original = make_tables(tmp_path / "target", count=count)
    path = tmp_path / "target/unpaired_open_loop.parquet"
    unpaired = pd.read_parquet(path)
    unpaired["x"] += 1.5
    unpaired.to_parquet(path, index=False)
    config = estimation_config(
        "method=control_variates", "metric_key=score", "control_variate_keys=[x]",
        f"method.optimize_weights={optimize_weights}", f"dataset_dir={tmp_path / 'target'}",
        f"output_dir={tmp_path / 'results'}",
    )
    report = run_estimation(config)
    # Equal paired and unused sample sizes give a factor of 1/2 in the fitted weight.
    beta = original.score.cov(original.x) / (2 * original.x.var()) if optimize_weights else 1.0
    control = beta * original.x
    expected_mean = original.score.mean() + 0.1 + 1.5 * beta
    expected_variance = ((original.score - control).var() + control.var()) / count
    assert report["control_variates"]["mean"] == pytest.approx(expected_mean)
    assert report["control_variates"]["mean_variance"] == pytest.approx(expected_variance)
    half_width = norm.ppf((1 + config["confidence_level"]) / 2) * np.sqrt(expected_variance)
    np.testing.assert_allclose(
        report["control_variates"]["confidence_interval"],
        [expected_mean - half_width, expected_mean + half_width],
    )
    assert report["method"] == "control_variates"
    assert "x4val" not in report
    assert report["feature_dim"] == 0
    assert config.feature_keys == [] and "learning_algorithm" not in config.method
    assert "mc_scenes_for_control_variates_precision" in report["precision"]
    assert json.loads((tmp_path / "results/results.json").read_text()) == report


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"auxiliary_dataset_dirs": ["unused"]}, "cannot train on auxiliary policy datasets"),
        ({"control_variate_keys": ["embedding"]}, "must be scalar"),
    ],
)
def test_invalid_control_variates_settings(tmp_path, overrides, message):
    """Reject unsupported modes and inputs instead of silently changing the estimator."""
    make_tables(tmp_path / "target")
    config = estimation_config(
        "method=control_variates", "metric_key=score", "control_variate_keys=[x]",
        f"dataset_dir={tmp_path / 'target'}", f"output_dir={tmp_path / 'results'}",
    )
    config.update(overrides)
    with pytest.raises(ValueError, match=message):
        run_estimation(config)


def test_unknown_method_rejected_during_composition():
    with pytest.raises(MissingConfigException, match="method/unknown"):
        estimation_config("method=unknown")


def test_cross_fitting_matches_public_estimator_with_auxiliary_policy(tmp_path):
    """Use public estimator numerics while keeping predictions held out by clip."""
    for name in ["target", "older"]:
        make_tables(tmp_path / name, prefix=name, count=25)
    pairs, scenarios, _ = load_evaluation_tables(tmp_path / "target", "score", ["x"])
    older, _, _ = load_evaluation_tables(tmp_path / "older", "score", ["x"])
    cfg = estimation_config("metric_key=score", "feature_keys=[x]", "random_seed=17")
    reference = X4Val(LinearLearner(), num_folds=4)
    reference.kfolds.random_state = 17
    expected = reference.estimate_mean(pairs, [older], scenarios, cfg)
    estimate = CrossFittedX4Val(LinearLearner(), num_folds=4).estimate_mean(pairs, [older], scenarios, cfg)
    assert estimate.mean == pytest.approx(expected.mean)
    assert estimate.mean_var == pytest.approx(expected.mean_var)


def test_target_named_like_upstream_prediction_column(tmp_path):
    make_tables(tmp_path / "target")
    pairs, scenarios, _ = load_evaluation_tables(tmp_path / "target", "score", ["x"])

    cfg = estimation_config("metric_key=metric_prediction", "feature_keys=[x]")
    with pytest.raises(ValueError, match="reserves metric_prediction"):
        CrossFittedX4Val(LinearLearner(), num_folds=4).estimate_mean(
            pairs.rename(columns={"score": "metric_prediction"}), [], scenarios, cfg
        )


def test_auxiliary_training_includes_overlapping_clips(tmp_path):
    """All historical-policy labels are available in each training fold."""
    make_tables(tmp_path / "target")
    pairs, scenarios, _ = load_evaluation_tables(tmp_path / "target", "score", ["x"])
    older = pd.concat([pairs, scenarios.assign(score=2 + 3 * scenarios.x)])
    learner = LinearLearner()
    cfg = estimation_config("metric_key=score", "feature_keys=[x]")
    estimate = CrossFittedX4Val(learner, num_folds=4).estimate_mean(pairs, [older], scenarios, cfg)
    assert np.isfinite(estimate.mean_var)
    assert learner.auxiliary_training_clips == [set(older.clip_id)]


@pytest.mark.parametrize("auxiliary", [False, True])
def test_real_neural_workflow_writes_full_dataset_comparison(tmp_path, auxiliary):
    """Fit the released neural learner and publish reproducible JSON with both intervals."""
    original = make_tables(tmp_path / "target")
    make_tables(tmp_path / "older", prefix="older")
    (tmp_path / "older/unpaired_open_loop.parquet").unlink()
    config = estimation_config(
        f"dataset_dir={tmp_path / 'target'}", f"output_dir={tmp_path / 'results'}",
        "metric_key=score", "feature_keys=[x,embedding]", "method.num_folds=2",
        "method.learning_algorithm.train_epochs=1", "method.learning_algorithm.pretrain_epochs=1",
        "method.learning_algorithm.model_constructor.hidden_dim=8",
        "method.learning_algorithm.model_constructor.num_layers=1",
        "method.learning_algorithm.initialization_seeds=[42]",
    )
    if auxiliary:
        config.auxiliary_dataset_dirs = [str(tmp_path / "older")]
    report = run_estimation(config)
    stored = json.loads((tmp_path / "results/results.json").read_text())
    assert stored == report
    assert stored["counts"]["paired_scenes"] == 24
    assert stored["counts"]["paired_rollouts"] == 48
    assert stored["feature_dim"] == 3
    assert stored["simple_mc"]["mean"] == pytest.approx(original.score.mean() + 0.2 / 2)
    assert stored["simple_mc"]["mean_variance"] == pytest.approx(
        original.score.var() / len(original)
    )
    for method in ["x4val", "simple_mc"]:
        half_width = norm.ppf((1 + config["confidence_level"]) / 2) * np.sqrt(
            stored[method]["mean_variance"]
        )
        np.testing.assert_allclose(
            stored[method]["confidence_interval"],
            [
                stored[method]["mean"] - half_width,
                stored[method]["mean"] + half_width,
            ],
        )
    variance_ratio = (
        stored["simple_mc"]["mean_variance"] / stored["x4val"]["mean_variance"]
    )
    assert stored["precision"]["variance_reduction_factor"] == pytest.approx(
        variance_ratio
    )
    with pytest.raises(FileExistsError):
        run_estimation(config)


@pytest.mark.parametrize("population", ["paired", "scenarios"])
def test_insufficient_estimation_population_fails(tmp_path, population):
    """Reject undefined variance estimates instead of publishing NaN bounds."""
    make_tables(tmp_path / "target")
    pairs, scenarios, _ = load_evaluation_tables(tmp_path / "target", "score", ["x"])
    if population == "paired":
        pairs = pairs.iloc[:3]
    else:
        scenarios = scenarios.iloc[:1]
    cfg = estimation_config("metric_key=score", "feature_keys=[x]")
    with pytest.raises(ValueError, match="at least two"):
        CrossFittedX4Val(LinearLearner(), num_folds=4).estimate_mean(pairs, [], scenarios, cfg)


@pytest.mark.parametrize(
    "mc_var,x4_var,total,additional",
    [
        (4.0, 1.0, 40, 30),
        (1.0, 4.0, 3, 0),
        (0.0, 0.0, 0, 0),
        (1.0, 0.0, None, None),
    ],
)
def test_precision_comparison_handles_gains_losses_and_zero_variance(
    mc_var, x4_var, total, additional
):
    """Extrapolate MC sample counts and represent unbounded precision without JSON infinity."""
    result = compare_precision(mc_var, x4_var, 10)
    assert result["mc_scenes_for_x4val_precision"] == total
    assert result["additional_mc_scenes"] == additional
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "problem", ["nan", "repeat_features", "multiple_windows", "width"]
)
def test_unusable_or_dependent_rows_fail_before_training(tmp_path, problem):
    """Reject missing targets, inconsistent repeat inputs and multiple windows per clip."""
    make_tables(tmp_path / "target")
    path = tmp_path / "target/pairs.parquet"
    frame = pd.read_parquet(path)
    if problem == "nan":
        frame.loc[0, "score"] = np.nan
    elif problem == "repeat_features":
        frame.loc[0, "x"] += 1
    elif problem == "multiple_windows":
        frame.loc[0, "scene_window_id"] += "-other"
    else:
        frame["embedding"] = [
            np.array([1.0]) if i == 0 else v for i, v in enumerate(frame.embedding)
        ]
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError):
        load_evaluation_tables(tmp_path / "target", "score", ["x", "embedding"])
