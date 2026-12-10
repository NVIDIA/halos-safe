# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materialize recorded scenario features and consume their scalar Parquet contract."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hydra.errors import InstantiationException
from omegaconf import OmegaConf

from halos_safe.data_science.datasets.features import augment_dataset
from halos_safe.data_science.features import extract_egomotion
from halos_safe.schema.data_science import (
    DatasetMetadata,
    MetricDefinitions,
    read_dataset,
    write_dataset,
)


def make_inputs(root: Path) -> dict:
    """Create raw measurements, a session embedding shard, and real PAI motion archives."""
    pairs = []
    for index, clip in enumerate(["a", "a", "b"]):
        pairs.append(
            {
                "pair_id": str(index),
                "scene_window_id": clip,
                "clip_id": clip,
                "scenario_asset_id": "asset-" + clip,
                "start_us": 0,
                "end_us": 3_000_000,
                "source_run_uuid": "run",
                "scene_key": "scene-" + clip,
                "rollout_id": str(index),
                "scored_start_us": 1_000_000,
                "scored_end_us": 2_000_000,
                "metric_timestamps_us": [1_000_000, 2_000_000] if clip == "a" else [3_000_000],
                "metric_values": [[2.0, np.nan, 2.0], [4.0, np.inf, np.inf]]
                if clip == "a"
                else [[6.0, np.nan, -2.0]],
                "summary_values": [
                    10.0 + index,
                    float(index == 1),
                    np.nan if index == 2 else np.inf,
                    [np.inf, 3.0, -2.0][index],
                ],
                "open_loop_records": "[]",
                "closed_loop_record": "{}",
            }
        )
    unpaired = pd.DataFrame(
        [
            {
                "scene_window_id": None,
                "clip_id": clip,
                "scenario_asset_id": None,
                "start_us": None,
                "end_us": None,
                "metric_timestamps_us": times,
                "metric_values": values,
                "open_loop_records": "[]",
            }
            for clip, times, values in [
                ("a", [4_000_000], [[8.0, np.nan, np.inf]]),
                ("u", [2_000_000, 3_000_000], [[3.0, np.nan, 4.0], [5.0, np.inf, 20.0]]),
            ]
        ]
    )
    metadata = DatasetMetadata(
        checkpoint_id="policy",
        checkpoint_path="/weights/policy",
        metric_names=["ade", "unused", "hindsight_ttc/ttc"],
        summary_names=["progress", "collision", "unused", "constant_velocity_ttc/min_ttc_s"],
        metric_definitions=MetricDefinitions(open_loop={"ade": {}}, closed_loop={"progress": {}}),
        sources=[],
    )
    write_dataset(root / "raw", pd.DataFrame(pairs), metadata, {}, unpaired)

    store = root / "embeddings"
    store.mkdir()
    origin = 100_000_000
    ends = np.array([1_500_000, 2_500_000, 3_500_000, 4_500_000], dtype=np.int64)
    pq.write_table(
        pa.table(
            {
                "start_timestamp": np.tile(origin + ends - 2_000_000, 3),
                "end_timestamp": np.tile(origin + ends, 3),
                "embedding": pa.array(
                    [[float(clip), float(sample)] for clip in range(3) for sample in range(4)],
                    type=pa.list_(pa.float32(), 2),
                ),
            }
        ),
        store / "shard.parquet",
        row_group_size=2,
    )
    pd.DataFrame(
        [
            {
                "clip_id": clip,
                "start_timestamp": origin,
                "end_timestamp": origin + 5_000_000,
                "has_embeddings": True,
                "row_start": 4 * index,
                "row_end": 4 * (index + 1),
                "shard_path": "shard.parquet",
            }
            for index, clip in enumerate(["a", "b", "u"])
        ]
    ).to_parquet(store / "clip_index.parquet", index=False)

    dataset = root / "physical_ai"
    (dataset / "metadata").mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "feature": "egomotion",
                "directory": "labels",
                "chunk_path": "motion_{chunk_id}.zip",
                "clip_files_in_zip": json.dumps({"egomotion": "{clip_id}.parquet"}),
            }
        ]
    ).set_index("feature").to_csv(dataset / "features.csv")
    pd.DataFrame({"clip_id": ["a", "b", "u"], "chunk": [0, 0, 0]}).to_parquet(
        dataset / "clip_index.parquet", index=False
    )
    pd.DataFrame({"clip_id": ["a", "b", "u"], "egomotion": [True, True, True]}).to_parquet(
        dataset / "metadata/feature_presence.parquet", index=False
    )
    times = np.arange(0, 5_000_001, 1_000_000)
    motion = pd.DataFrame(
        {
            "timestamp": times,
            "x": 2 * times / 1_000_000,
            "y": 0.0,
            "z": 0.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": np.sin(np.pi / 4),
            "qw": np.cos(np.pi / 4),
            "vx": 2.0,
            "vy": 0.0,
            "vz": 0.0,
            "ax": 3.0,
            "ay": 4.0,
            "az": 0.0,
            "curvature": 0.0,
        }
    )
    buffer = io.BytesIO()
    motion.to_parquet(buffer, index=False)
    with zipfile.ZipFile(dataset / "motion_0.zip", "w") as archive:
        for clip in ["a", "b", "u"]:
            archive.writestr(clip + ".parquet", buffer.getvalue())

    return {
        "dataset_dir": str(root / "raw"),
        "output_dir": str(root / "enriched"),
        "metrics": {
            "closed_loop_progress": {"summary": "progress", "clip": None},
            "closed_loop_collision": {"summary": "collision", "clip": None},
            "closed_loop_optional": {"summary": "unused", "clip": None},
            "closed_loop_ttc": {"summary": "constant_velocity_ttc/min_ttc_s", "clip": [0.0, 10.0]},
        },
        "control_variates": {
            "open_loop_ade": {
                "metric": "ade",
                "reductions": ["mean", "min", "max", "last"],
                "clip": None,
            },
            "open_loop_optional": {
                "metric": "unused",
                "reductions": ["mean", "last"],
                "clip": None,
            },
            "open_loop_ttc": {
                "metric": "hindsight_ttc/ttc",
                "reductions": ["mean", "min", "max", "last"],
                "clip": [0.0, 10.0],
            },
        },
        "feature_extractors": {
            "scenario_embedding": {
                "_target_": "halos_safe.data_science.features.extract_scenario_embeddings",
                "store_dir": str(store),
                "max_offset_us": 1_000_000,
            },
            "egomotion": {
                "_target_": "halos_safe.data_science.features.extract_egomotion",
                "dataset_dir": str(dataset),
            },
        },
    }


def test_reusable_parquets_offer_multiple_metrics_and_reductions(tmp_path):
    """One extraction supplies distinct x4val runs while retaining raw and missing values."""
    config = make_inputs(tmp_path)
    augment_dataset(config)
    pairs = pd.read_parquet(Path(config["output_dir"]) / "pairs.parquet")
    unpaired = pd.read_parquet(Path(config["output_dir"]) / "unpaired_open_loop.parquet")
    assert pairs.pair_id.tolist() == ["0", "1", "2"]
    assert unpaired.clip_id.tolist() == ["a", "u"]
    np.testing.assert_allclose(pairs.closed_loop_progress, [10, 11, 12])
    np.testing.assert_allclose(pairs.closed_loop_collision, [0, 1, 0])
    reductions = ["open_loop_ade_" + name for name in ["mean", "min", "max", "last"]]
    np.testing.assert_allclose(pairs[reductions], [[3, 2, 4, 4], [3, 2, 4, 4], [6, 6, 6, 6]])
    np.testing.assert_allclose(unpaired[reductions], [[8, 8, 8, 8], [4, 3, 5, 5]])
    assert set(config["metrics"]).isdisjoint(unpaired.columns)
    assert "summary_values" not in unpaired
    np.testing.assert_array_equal(pairs.timestamp_us, [2_000_000, 2_000_000, 3_000_000])
    np.testing.assert_array_equal(np.stack(pairs.scenario_embedding), [[0, 0], [0, 0], [1, 1]])
    np.testing.assert_array_equal(np.stack(unpaired.scenario_embedding), [[0, 2], [2, 1]])
    assert (pairs.scenario_embedding_end_us <= pairs.timestamp_us).all()
    for frame in [pairs, unpaired]:
        np.testing.assert_allclose(np.stack(frame.egomotion), np.tile([2, 4, -3], (len(frame), 1)))
        np.testing.assert_array_equal(frame.egomotion_start_us, frame.timestamp_us)
        np.testing.assert_array_equal(frame.egomotion_end_us, frame.timestamp_us)
    assert np.isinf(np.stack(pairs.iloc[0].metric_values)[1, 1])
    assert np.isnan(np.stack(pairs.iloc[0].metric_values)[0, 1])
    assert np.isinf(pairs.iloc[0].summary_values[2])
    np.testing.assert_array_equal(pairs.closed_loop_optional, [np.inf, np.inf, np.nan])
    assert pairs.open_loop_optional_mean.isna().all()
    np.testing.assert_array_equal(pairs.open_loop_optional_last, [np.inf, np.inf, np.nan])
    assert unpaired.open_loop_optional_mean.isna().all()
    np.testing.assert_array_equal(unpaired.open_loop_optional_last, [np.nan, np.inf])
    for metric, controls in [
        ("closed_loop_progress", ["open_loop_ade_mean"]),
        ("closed_loop_collision", ["open_loop_ade_min", "open_loop_ade_max"]),
    ]:
        assert np.isfinite(pairs[[metric, *controls]].to_numpy()).all()
        assert np.isfinite(unpaired[controls].to_numpy()).all()
        assert pairs[metric].dtype.kind == "f"
    for frame in [pairs, unpaired]:
        vectors = np.stack(
            [
                np.concatenate([row.scenario_embedding, row.egomotion])
                for row in frame.itertuples()
            ]
        )
        assert vectors.shape == (len(frame), 5)
        assert np.isfinite(vectors).all()


def test_embedding_uses_first_observation_while_egomotion_uses_last(tmp_path):
    config = make_inputs(tmp_path)
    defaults = OmegaConf.load(
        Path(__file__).resolve().parents[2] / "configs/data_science/extract_features.yaml"
    )
    config["feature_extractors"]["scenario_embedding"]["reference_observation"] = (
        defaults.feature_extractors.scenario_embedding.reference_observation
    )
    # Offer a historical candidate at both observations so a last-time lookup would succeed.
    path = tmp_path / "embeddings/shard.parquet"
    shard = pd.read_parquet(path)
    shard[["start_timestamp", "end_timestamp"]] -= 1_000_000
    shard.to_parquet(path, index=False)
    augment_dataset(config)
    pairs = pd.read_parquet(tmp_path / "enriched/pairs.parquet")
    unpaired = pd.read_parquet(tmp_path / "enriched/unpaired_open_loop.parquet")
    np.testing.assert_array_equal(np.stack(pairs.scenario_embedding), [[0, 0], [0, 0], [1, 2]])
    np.testing.assert_array_equal(np.stack(unpaired.scenario_embedding), [[0, 3], [2, 1]])
    for frame in [pairs, unpaired]:
        first = frame.metric_timestamps_us.map(lambda times: times[0])
        last = frame.metric_timestamps_us.map(lambda times: times[-1])
        np.testing.assert_array_equal(frame.scenario_embedding_end_us, first - 500_000)
        np.testing.assert_array_equal(frame.timestamp_us, last)
        np.testing.assert_array_equal(frame.egomotion_end_us, last)


@pytest.mark.parametrize(
    "problem",
    [
        "missing_clip",
        "stale",
        "duplicate_clip",
        "nan_vector",
        "wrong_width",
        "column_collision",
        "duplicate_reduction",
    ],
)
def test_invalid_features_or_colliding_names_fail_before_writing(tmp_path, problem):
    """Reject unusable feature vectors and ambiguous output names without dropping rows."""
    config = make_inputs(tmp_path)
    store = tmp_path / "embeddings"
    if problem in ["missing_clip", "duplicate_clip"]:
        index = pd.read_parquet(store / "clip_index.parquet")
        index = (
            index[index.clip_id != "u"]
            if problem == "missing_clip"
            else pd.concat([index, index.iloc[[0]]])
        )
        index.to_parquet(store / "clip_index.parquet", index=False)
    elif problem == "stale":
        config["feature_extractors"]["scenario_embedding"]["max_offset_us"] = 10
    elif problem in ["nan_vector", "wrong_width"]:
        shard = pd.read_parquet(store / "shard.parquet")
        shard.at[0, "embedding"] = [np.nan, 0.0] if problem == "nan_vector" else [1.0]
        shard.to_parquet(store / "shard.parquet", index=False)
    elif problem == "column_collision":
        config["metrics"]["pair_id"] = config["metrics"].pop("closed_loop_progress")
    elif problem == "duplicate_reduction":
        config["control_variates"]["open_loop_ade"]["reductions"].append("mean")
    expected = {
        "missing_clip": "No historical embedding for u",
        "stale": "No historical embedding for a",
        "duplicate_clip": "duplicate identities",
        "nan_vector": "Feature vectors must be finite",
        "wrong_width": "consistent width",
        "column_collision": "not overwrite raw data",
        "duplicate_reduction": "not overwrite raw data",
    }[problem]
    with pytest.raises((ValueError, KeyError, InstantiationException), match=expected):
        augment_dataset(config)
    assert not Path(config["output_dir"]).exists()


@pytest.mark.parametrize("empty", ["pairs", "unpaired"])
def test_empty_population_keeps_multiple_scalar_columns(tmp_path, empty):
    """Scalar dtypes and feature columns remain usable with one empty population."""
    config = make_inputs(tmp_path)
    pairs, unpaired, metadata = read_dataset(config["dataset_dir"])
    if empty == "pairs":
        pairs = pairs.iloc[:0]
        metadata.summary_names.clear()
    else:
        unpaired = unpaired.iloc[:0]
    source = tmp_path / "selected-raw"
    write_dataset(source, pairs, metadata, {}, unpaired)
    config["dataset_dir"] = str(source)
    augment_dataset(config)
    labeled = pd.read_parquet(Path(config["output_dir"]) / "pairs.parquet")
    auxiliary = pd.read_parquet(Path(config["output_dir"]) / "unpaired_open_loop.parquet")
    assert (len(labeled), len(auxiliary)) == (len(pairs), len(unpaired))
    assert all(labeled[key].dtype.kind == "f" for key in config["metrics"])
    assert set(config["metrics"]).isdisjoint(auxiliary.columns)
    assert auxiliary.open_loop_ade_mean.dtype.kind == "f"
    assert auxiliary.open_loop_ade_min.dtype.kind == "f"
    if len(auxiliary):
        assert np.stack(auxiliary.egomotion).shape == (len(auxiliary), 3)


def rewrite_motion(dataset_dir, update):
    """Update one clip's raw motion while preserving the rest of its feature archive."""
    archive_path = Path(dataset_dir) / "motion_0.zip"
    with zipfile.ZipFile(archive_path) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    motion = pd.read_parquet(io.BytesIO(contents["a.parquet"]))
    update(motion)
    buffer = io.BytesIO()
    motion.to_parquet(buffer, index=False)
    contents["a.parquet"] = buffer.getvalue()
    with zipfile.ZipFile(archive_path, "w") as archive:
        for name, content in contents.items():
            archive.writestr(name, content)


@pytest.mark.parametrize(
    "yaw,velocity,expected",
    [
        (0, [3, 4, 12], [13, 6, -2]),
        (np.pi / 2, [3, 4, 0], [5, -2, -6]),
        (-np.pi / 2, [0, 0, 0], [0, 2, 6]),
    ],
)
def test_current_kinematics_and_rig_acceleration_axes(tmp_path, yaw, velocity, expected):
    """Use current recorded kinematics, rotating world acceleration into the rig frame."""
    config = make_inputs(tmp_path)
    dataset_dir = config["feature_extractors"]["egomotion"]["dataset_dir"]

    def update(motion):
        current = motion.timestamp == 2_000_000
        motion.loc[current, ["vx", "vy", "vz"]] = velocity
        motion.loc[current, ["ax", "ay", "az"]] = [6, -2, 9]
        motion.loc[current, ["qx", "qy", "qz", "qw"]] = [0, 0, np.sin(yaw / 2), np.cos(yaw / 2)]

    rewrite_motion(dataset_dir, update)
    references = pd.DataFrame({"clip_id": ["a"], "timestamp_us": [2_000_000]})
    features = extract_egomotion(references, dataset_dir)
    np.testing.assert_allclose(features.iloc[0]["values"], expected, atol=1e-6)


@pytest.mark.parametrize("timestamp_us", [2_000_000, 2_500_000])
def test_future_recorded_motion_does_not_affect_current_features(tmp_path, timestamp_us):
    """Changing future poses and kinematics cannot change current features."""
    config = make_inputs(tmp_path)
    dataset_dir = config["feature_extractors"]["egomotion"]["dataset_dir"]
    references = pd.DataFrame({"clip_id": ["a"], "timestamp_us": [timestamp_us]})
    baseline = extract_egomotion(references, dataset_dir)

    def update(motion):
        motion.loc[motion.timestamp > 2_000_000, ["x", "y", "vx", "vy", "ax", "ay"]] += 100

    rewrite_motion(dataset_dir, update)
    changed = extract_egomotion(references, dataset_dir)
    np.testing.assert_allclose(changed.iloc[0]["values"], baseline.iloc[0]["values"], atol=1e-6)


@pytest.mark.parametrize("timestamp_us", [-1, 6_000_000])
def test_current_motion_requires_a_recorded_sample(tmp_path, timestamp_us):
    """References outside recorded coverage fail instead of extrapolating."""
    config = make_inputs(tmp_path)
    dataset_dir = config["feature_extractors"]["egomotion"]["dataset_dir"]
    references = pd.DataFrame({"clip_id": ["a"], "timestamp_us": [timestamp_us]})
    with pytest.raises(ValueError, match="No current egomotion sample"):
        extract_egomotion(references, dataset_dir)


def test_current_motion_uses_latest_past_sample_between_timestamps(tmp_path):
    """Align mismatched observation clocks without selecting the nearest future sample."""
    config = make_inputs(tmp_path)
    dataset_dir = config["feature_extractors"]["egomotion"]["dataset_dir"]

    def update(motion):
        motion.loc[motion.timestamp == 2_000_000, "vx"] = 7
        motion.loc[motion.timestamp == 3_000_000, "vx"] = 99

    rewrite_motion(dataset_dir, update)
    references = pd.DataFrame({"clip_id": ["a"], "timestamp_us": [2_900_000]})
    features = extract_egomotion(references, dataset_dir)
    np.testing.assert_allclose(features.iloc[0]["values"], [7, 4, -3])
    assert features.iloc[0].start_us == features.iloc[0].end_us == 2_000_000


def test_current_motion_needs_no_history_and_preserves_reference_order(tmp_path):
    """The clip's first sample is usable, with float32 vectors aligned to reference rows."""
    config = make_inputs(tmp_path)
    dataset_dir = config["feature_extractors"]["egomotion"]["dataset_dir"]
    references = pd.DataFrame(
        {"clip_id": ["b", "a"], "timestamp_us": [3_000_000, 0]}, index=[7, 2]
    )
    features = extract_egomotion(references, dataset_dir)
    assert features.index.equals(references.index)
    assert all(value.dtype == np.float32 for value in features["values"])
    np.testing.assert_allclose(np.stack(features["values"]), [[2, 4, -3], [2, 4, -3]])
    np.testing.assert_array_equal(features.start_us, references.timestamp_us)
    np.testing.assert_array_equal(features.end_us, references.timestamp_us)


def test_ttc_clipping_happens_before_reduction_and_preserves_raw_values(tmp_path):
    """Cap infinite TTCs per output, including before averaging mixed finite/INF observations."""
    config = make_inputs(tmp_path)
    config["metrics"]["closed_loop_ttc_5s"] = {
        "summary": "constant_velocity_ttc/min_ttc_s",
        "clip": [0.0, 5.0],
    }
    config["control_variates"]["open_loop_ttc_5s"] = {
        "metric": "hindsight_ttc/ttc",
        "reductions": ["mean", "min", "max", "last"],
        "clip": [0.0, 5.0],
    }
    augment_dataset(config)
    pairs = pd.read_parquet(Path(config["output_dir"]) / "pairs.parquet")
    auxiliary = pd.read_parquet(Path(config["output_dir"]) / "unpaired_open_loop.parquet")
    np.testing.assert_allclose(pairs.closed_loop_ttc, [10.0, 3.0, 0.0])
    np.testing.assert_allclose(pairs.closed_loop_ttc_5s, [5.0, 3.0, 0.0])
    np.testing.assert_allclose(
        pairs[["open_loop_ttc_" + name for name in ["mean", "min", "max", "last"]]],
        [[6, 2, 10, 10], [6, 2, 10, 10], [0, 0, 0, 0]],
    )
    np.testing.assert_allclose(
        auxiliary[["open_loop_ttc_" + name for name in ["mean", "min", "max", "last"]]],
        [[10, 10, 10, 10], [7, 4, 10, 10]],
    )
    np.testing.assert_allclose(pairs.open_loop_ttc_5s_mean, [3.5, 3.5, 0])
    np.testing.assert_allclose(auxiliary.open_loop_ttc_5s_mean, [5, 4.5])
    assert np.isinf(pairs.iloc[0].summary_values[3])
    assert np.isinf(np.stack(pairs.iloc[0].metric_values)[1, 2])
    assert pairs.iloc[2].summary_values[3] == -2
    assert "closed_loop_ttc" not in auxiliary and "closed_loop_ttc_5s" not in auxiliary


def test_clipping_preserves_missing_scalars(tmp_path):
    """Bounding a partially missing metric does not turn its NaNs into observed outcomes."""
    config = make_inputs(tmp_path)
    config["metrics"]["closed_loop_optional"]["clip"] = [0.0, 5.0]
    config["control_variates"]["open_loop_optional"]["clip"] = [0.0, 5.0]
    augment_dataset(config)
    pairs = pd.read_parquet(Path(config["output_dir"]) / "pairs.parquet")
    auxiliary = pd.read_parquet(Path(config["output_dir"]) / "unpaired_open_loop.parquet")
    np.testing.assert_array_equal(pairs.closed_loop_optional, [5.0, 5.0, np.nan])
    assert pairs.open_loop_optional_mean.isna().all()
    np.testing.assert_array_equal(pairs.open_loop_optional_last, [5.0, 5.0, np.nan])
    np.testing.assert_array_equal(auxiliary.open_loop_optional_last, [np.nan, 5.0])


@pytest.mark.parametrize(
    "kind,bounds",
    [("metric", [10, 0]), ("control", [0, np.inf]), ("metric", [np.nan, 10]), ("control", [0])],
)
def test_invalid_clip_bounds_fail_before_writing(tmp_path, kind, bounds):
    """Reject unusable caps instead of silently exporting invalid or constant TTC values."""
    config = make_inputs(tmp_path)
    spec = (
        config["metrics"]["closed_loop_ttc"]
        if kind == "metric"
        else config["control_variates"]["open_loop_ttc"]
    )
    spec["clip"] = bounds
    with pytest.raises(ValueError, match="finite ordered pair"):
        augment_dataset(config)
    assert not Path(config["output_dir"]).exists()
