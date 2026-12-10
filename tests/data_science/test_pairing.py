# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pair real metric artifacts once per policy while preserving raw measurements."""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from halos_safe.data_science.datasets.pairing import build_dataset
from halos_safe.runtime.sharded_artifacts import (
    ShardedArtifactReader,
    ShardedArtifactWriter,
    merge_sharded_result_indices,
)
from halos_safe.schema.closed_loop_eval import (
    CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA,
    ClosedLoopMetricRecord,
)
from halos_safe.schema.data_science import (
    DatasetMetadata,
    read_dataset,
    validate_dataset,
    write_dataset,
)
from halos_safe.schema.open_loop_eval import (
    OPEN_LOOP_METRIC_ARTIFACT_SCHEMA,
    OpenLoopMetricRecord,
)


def make_sources(root, unpaired=False):
    """Persist three repeats with finite, infinite, missing, and signed scalar summaries."""
    ol, cl = root / "ol", root / "cl"
    run = root / "run"
    (run / "alpasim/aggregate").mkdir(parents=True)
    config_path = run / "halos.yaml"
    config_path.write_text(json.dumps({"checkpoint_path": "/ckpt", "run_name": "run"}))
    alpasim_config_path = run / "alpasim.yaml"
    alpasim_config_path.write_text(
        json.dumps(
            {
                "simulation_timeout_s": 5400,
                "runtime": {"simulation_config": {"force_gt_duration_us": 100, "n_sim_steps": 2}},
            }
        )
    )
    (run / "alpasim/aggregate/results-summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "rollouts": [
                    {
                        "run_uuid": "run",
                        "scene_key": "scene",
                        "rollout_id": str(i),
                        "metrics": {
                            "rollout_id": str(i),
                            "run_name": "AlpaSim-evaluation",
                            "run_uuid": "run",
                            "scene_key": "scene",
                            "collision_at_fault": i == 1,
                            "progress": 10.0 + i,
                            "optional": None,
                            "ttc": float("inf"),
                            **({"some_rollouts": 7.0} if i == 1 else {}),
                        },
                    }
                    for i in reversed(range(3))
                ],
            }
        )
    )
    records = []
    for i, (values, valid, minimum, quality) in enumerate(
        [
            ([2.0, 4.0], [True, True], 2.0, 1.0),
            ([float("inf")], [True], float("inf"), 1.0),
            ([float("nan"), float("nan")], [False, False], float("nan"), 0.0),
        ]
    ):
        records.append(
            ClosedLoopMetricRecord(
                source_run_uuid="run",
                scene_key="scene",
                rollout_id=str(i),
                clip_id="clip",
                usdz_uuid="original",
                recording_start_timestamp_us=1000,
                recording_end_timestamp_us=1200,
                takeover_timestamp_us=1000,
                timestamps_us=torch.tensor([1100, 1200][: len(values)]),
                metrics={"constant_velocity_ttc/ttc_s": torch.tensor(values)},
                valid={"constant_velocity_ttc/ttc_s": torch.tensor(valid)},
                summaries={
                    "constant_velocity_ttc/min_ttc_s": minimum,
                    "constant_velocity_ttc/valid_fraction": quality,
                    "progress/delta": -4.0 + i,
                },
                summary_valid={
                    "constant_velocity_ttc/min_ttc_s": not np.isnan(minimum),
                    "constant_velocity_ttc/valid_fraction": True,
                    "progress/delta": True,
                },
            )
        )
    for directory, schema, items in [
        (
            ol,
            OPEN_LOOP_METRIC_ARTIFACT_SCHEMA,
            [
                OpenLoopMetricRecord("clip", 100, {"ade": 2.0, "extra": 5.0}),
                OpenLoopMetricRecord("clip", 200, {"ade": 3.0, "extra": float("nan")}),
                *(
                    [OpenLoopMetricRecord("unmatched", 80, {"ade": 4.0, "extra": 1.0})]
                    if unpaired
                    else []
                ),
            ],
        ),
        (cl, CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA, records),
    ]:
        writer = ShardedArtifactWriter(
            directory, rank=0, world_size=1, records_per_shard=100, resume=False, schema=schema
        )
        for record in items:
            writer.append(record)
        writer.flush()
        writer.write_index()
        merge_sharded_result_indices(directory, schema, world_size=1)
    (ol / "evaluation_metadata.json").write_text(
        json.dumps(
            {
                "source_evaluation": {"driver": {"model": {"checkpoint_path": "/ckpt"}}},
                "metrics": {"ade": {}, "extra": {}},
            }
        )
    )
    (cl / "evaluation_metadata.json").write_text(
        json.dumps(
            {
                "source_runs": [
                    {
                        "run_uuid": "run",
                        "run_dir": str(run),
                        "checkpoint_path": "/ckpt",
                        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                        "native_config_sha256": hashlib.sha256(
                            alpasim_config_path.read_bytes()
                        ).hexdigest(),
                        "summary_sha256": hashlib.sha256(
                            (run / "alpasim/aggregate/results-summary.json").read_bytes()
                        ).hexdigest(),
                        "completed_rollouts": 3,
                        "failed_scenes": [],
                    }
                ],
                "metrics": {"constant_velocity_ttc": {"horizon_s": 10.0}, "progress": {}},
            }
        )
    )
    return {
        "checkpoint_id": "weights-sha",
        "include_alpasim_metrics": True,
        "open_loop_dirs": [str(ol)],
        "closed_loop_dirs": [str(cl)],
        "output_dir": str(root / "paired"),
    }


def test_policy_export_preserves_rollouts_and_all_named_measurements(tmp_path):
    """No selection, clipping, averaging, or label construction occurs during pairing."""
    config = make_sources(tmp_path)
    build_dataset(config)
    pairs, unpaired, metadata = read_dataset(config["output_dir"])
    assert len(pairs) == 3
    assert metadata.checkpoint_id == "weights-sha"
    values = np.stack(pairs.summary_values)
    minimum = metadata.summary_names.index("constant_velocity_ttc/min_ttc_s")
    progress = metadata.summary_names.index("progress/delta")
    np.testing.assert_allclose(values[:, minimum], [2.0, np.inf, np.nan], equal_nan=True)
    np.testing.assert_allclose(values[:, progress], [-4.0, -3.0, -2.0])
    assert metadata.metric_names == ["ade", "extra"]
    assert pairs.scored_end_us.tolist() == [200, 100, 200]
    assert pairs.start_us.tolist() == [0, 0, 0]
    assert pairs.end_us.tolist() == [200, 200, 200]
    assert pairs.scenario_asset_id.tolist() == ["original"] * 3
    assert [list(times) for times in pairs.metric_timestamps_us] == [[100, 200]] * 3
    assert pairs.scene_window_id.nunique() == 1
    assert metadata.sources[1].evaluation_metadata["source_runs"][0]["run_uuid"] == "run"


@pytest.mark.parametrize(
    "failure",
    [
        "checkpoint",
        "mixed_policy",
        "duplicate_dirs",
        "duplicate_rollouts",
        "duplicate_observations",
    ],
)
def test_pairing_rejects_invalid_or_mixed_policy_sources(tmp_path, failure):
    """Mismatched policy sources and duplicate evaluations fail before publication."""
    config = make_sources(tmp_path)
    if failure in {"checkpoint", "mixed_policy"}:
        path = tmp_path / "cl" / "evaluation_metadata.json"
        metadata = json.loads(path.read_text())
        if failure == "checkpoint":
            metadata["source_runs"][0]["checkpoint_path"] = "/other"
        else:
            metadata["source_runs"].append(
                {"run_uuid": "other", "checkpoint_path": "/other", "failed_scenes": []}
            )
        path.write_text(json.dumps(metadata))
    elif failure == "duplicate_dirs":
        config["open_loop_dirs"] *= 2
    else:
        kind = "closed_loop" if failure == "duplicate_rollouts" else "open_loop"
        duplicate = tmp_path / "duplicate"
        shutil.copytree(config[kind + "_dirs"][0], duplicate)
        config[kind + "_dirs"].append(str(duplicate))
    with pytest.raises(ValueError):
        build_dataset(config)
    assert not (tmp_path / "paired").exists()


@pytest.mark.parametrize("asset", ["original", "different"])
def test_multiple_campaigns_preserve_rollouts_and_asset_identity(tmp_path, asset):
    """Campaigns share recorded inputs while distinct pinned assets remain separate windows."""
    config = make_sources(tmp_path)
    destination = tmp_path / "second-cl"
    reader = ShardedArtifactReader(
        config["closed_loop_dirs"][0], CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA
    )
    writer = ShardedArtifactWriter(
        destination,
        rank=0,
        world_size=1,
        records_per_shard=100,
        resume=False,
        schema=CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA,
    )
    for _, record in reader.iter_records():
        writer.append(replace(record, source_run_uuid="second-run", usdz_uuid=asset))
    writer.flush()
    writer.write_index()
    merge_sharded_result_indices(destination, CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA, world_size=1)
    metadata = json.loads((tmp_path / "cl" / "evaluation_metadata.json").read_text())
    metadata["source_runs"][0]["run_uuid"] = "second-run"
    config["closed_loop_dirs"].append(str(destination))
    second_run = tmp_path / "second-run"
    shutil.copytree(tmp_path / "run", second_run)
    alpasim_summary_path = second_run / "alpasim/aggregate/results-summary.json"
    alpasim_summary = json.loads(alpasim_summary_path.read_text())
    for rollout in alpasim_summary["rollouts"]:
        rollout["metrics"]["progress"] += 100
        rollout["run_uuid"] = "second-run"
    alpasim_summary_path.write_text(json.dumps(alpasim_summary))
    metadata["source_runs"][0]["run_dir"] = str(second_run)
    config_path = second_run / "halos.yaml"
    run_config = json.loads(config_path.read_text())
    run_config["run_name"] = "second-run"
    config_path.write_text(json.dumps(run_config))
    metadata["source_runs"][0]["config_sha256"] = hashlib.sha256(
        config_path.read_bytes()
    ).hexdigest()
    metadata["source_runs"][0]["summary_sha256"] = hashlib.sha256(
        alpasim_summary_path.read_bytes()
    ).hexdigest()
    (destination / "evaluation_metadata.json").write_text(json.dumps(metadata))
    build_dataset(config)
    pairs, _, paired_metadata = read_dataset(config["output_dir"])
    assert len(pairs) == 6
    assert pairs.scene_window_id.nunique() == (1 if asset == "original" else 2)
    progress = paired_metadata.summary_names.index("alpasim/progress")
    for run_uuid, expected in [("run", [10, 11, 12]), ("second-run", [110, 111, 112])]:
        rows = pairs[pairs.source_run_uuid == run_uuid].sort_values("rollout_id")
        np.testing.assert_allclose(np.stack(rows.summary_values)[:, progress], expected)


def test_snapshot_fingerprint_includes_measurement_names(tmp_path):
    """Changing the meaning of summary columns invalidates the snapshot fingerprint."""
    config = make_sources(tmp_path)
    build_dataset(config)
    path = tmp_path / "paired" / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["summary_names"][0] = "other"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="snapshot fingerprint"):
        read_dataset(config["output_dir"])


def test_schema_accepts_arbitrary_raw_summary_values(tmp_path):
    """Signed, infinite, and missing summaries can be exported independently of any objective."""
    config = make_sources(tmp_path)
    build_dataset(config)
    pairs, unpaired, metadata = read_dataset(config["output_dir"])
    metadata.summary_names = ["a", "b", "c", "d"]
    for index in pairs.index:
        pairs.at[index, "summary_values"] = [-20.0, 0.5, np.inf, np.nan]
    write_dataset(tmp_path / "general", pairs, metadata, {}, unpaired_open_loop=unpaired)
    restored, _, _ = read_dataset(tmp_path / "general")
    np.testing.assert_allclose(
        restored.iloc[0].summary_values, [-20, 0.5, np.inf, np.nan], equal_nan=True
    )
    pairs.at[0, "summary_values"] = [1.0]
    with pytest.raises(ValueError, match="Summary values"):
        validate_dataset(pairs, unpaired, metadata)


def test_alpasim_metrics_match_rollout_identity_and_preserve_scalar_values(tmp_path):
    """Shuffled AlpaSim rows enrich the correct rollouts without averaging or coercing nulls."""
    config = make_sources(tmp_path)
    build_dataset(config)
    pairs, unpaired, metadata = read_dataset(config["output_dir"])
    assert not any(
        name in metadata.summary_names
        for name in [
            "alpasim/rollout_id",
            "alpasim/run_name",
            "alpasim/run_uuid",
            "alpasim/scene_key",
        ]
    )
    for name, expected in {
        "collision_at_fault": [0, 1, 0],
        "progress": [10, 11, 12],
        "optional": [np.nan] * 3,
        "ttc": [np.inf] * 3,
        "some_rollouts": [np.nan, 7.0, np.nan],
    }.items():
        column = metadata.summary_names.index(f"alpasim/{name}")
        np.testing.assert_allclose(
            np.stack(pairs.sort_values("rollout_id").summary_values)[:, column],
            expected,
            equal_nan=True,
        )


@pytest.mark.parametrize("failure", ["duplicate", "missing", "wrong_scene", "structured"])
def test_alpasim_metrics_reject_invalid_rollouts_and_values(tmp_path, failure):
    """Incomplete or ambiguous AlpaSim results cannot silently become training labels."""
    config = make_sources(tmp_path)
    path = tmp_path / "run/alpasim/aggregate/results-summary.json"
    summary = json.loads(path.read_text())
    if failure == "duplicate":
        summary["rollouts"].append(summary["rollouts"][0])
    elif failure == "missing":
        summary["rollouts"].pop()
    elif failure == "wrong_scene":
        summary["rollouts"][0]["scene_key"] = "other"
    else:
        summary["rollouts"][0]["metrics"]["progress"] = [1, 2]
    path.write_text(json.dumps(summary))
    metadata_path = tmp_path / "cl/evaluation_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["source_runs"][0]["summary_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        build_dataset(config)
    assert not Path(config["output_dir"]).exists()


def test_alpasim_metrics_can_be_disabled_without_reading_source_runs(tmp_path):
    """Project-only datasets do not require the original AlpaSim outputs."""
    config = make_sources(tmp_path)
    config["include_alpasim_metrics"] = False
    shutil.rmtree(tmp_path / "run")
    build_dataset(config)
    _, _, metadata = read_dataset(config["output_dir"])
    assert not any(name.startswith("alpasim/") for name in metadata.summary_names)


@pytest.mark.parametrize("only_unmatched", [False, True])
def test_unmatched_open_loop_sequences_are_saved_without_targets(tmp_path, only_unmatched):
    """Retain sorted, ordered inputs for unmatched clips and out-of-window observations."""
    config = make_sources(tmp_path)
    directory = tmp_path / "unmatched-ol"
    writer = ShardedArtifactWriter(
        directory,
        rank=0,
        world_size=1,
        records_per_shard=100,
        resume=False,
        schema=OPEN_LOOP_METRIC_ARTIFACT_SCHEMA,
    )
    for record in [
        OpenLoopMetricRecord("other", 75, {"extra": float("inf")}),
        OpenLoopMetricRecord("clip", 300, {"ade": 9.0}),
        OpenLoopMetricRecord("other", 50, {"ade": -2.0, "extra": float("nan")}),
        OpenLoopMetricRecord("singleton", 0, {"ade": 0.0}),
    ]:
        writer.append(record)
    writer.flush()
    writer.write_index()
    merge_sharded_result_indices(directory, OPEN_LOOP_METRIC_ARTIFACT_SCHEMA, world_size=1)
    shutil.copyfile(
        tmp_path / "ol/evaluation_metadata.json", directory / "evaluation_metadata.json"
    )
    config["open_loop_dirs"] = (
        [str(directory)] if only_unmatched else [*config["open_loop_dirs"], str(directory)]
    )
    build_dataset(config)
    pairs, unpaired, metadata = read_dataset(config["output_dir"])
    assert len(pairs) == (0 if only_unmatched else 3)
    unpaired = pd.read_parquet(tmp_path / "paired/unpaired_open_loop.parquet")
    assert unpaired.clip_id.tolist() == ["clip", "other", "singleton"]
    assert not set(unpaired.columns) & {
        "summary_values",
        "targets",
        "source_run_uuid",
        "scene_key",
        "rollout_id",
        "scored_start_us",
        "scored_end_us",
        "closed_loop_record",
    }
    other = unpaired[unpaired.clip_id == "other"].iloc[0]
    assert list(other.metric_timestamps_us) == [50, 75]
    assert metadata.metric_names == ["ade", "extra"]
    np.testing.assert_allclose(
        np.stack(other.metric_values), [[-2, np.nan], [np.nan, np.inf]], equal_nan=True
    )
    assert unpaired.scenario_asset_id.isna().all()
    assert unpaired.start_us.isna().all() and unpaired.end_us.isna().all()
    references = json.loads(other.open_loop_records)
    assert all(reference["directory"] == str(directory) for reference in references)
    assert len(references) == 2
    assert unpaired[unpaired.clip_id == "clip"].iloc[0].metric_timestamps_us.tolist() == [300]
    report = json.loads((tmp_path / "paired/pairing_report.json").read_text())
    assert report["unused_open_loop_records"] == 4
    assert report["partially_paired_clips"] == (0 if only_unmatched else 1)
    assert report["unpaired_only_clips"] == (3 if only_unmatched else 2)


def test_fully_paired_export_has_an_empty_unpaired_parquet(tmp_path):
    """Consumers can read the companion file even when every observation was paired."""
    config = make_sources(tmp_path)
    build_dataset(config)
    unpaired = pd.read_parquet(tmp_path / "paired/unpaired_open_loop.parquet")
    assert unpaired.empty
    assert {"clip_id", "metric_timestamps_us", "metric_values"} <= set(unpaired.columns)


@pytest.mark.parametrize("failure", ["source_kind", "definition", "duplicate_name", "missing_hash"])
def test_metadata_rejects_malformed_published_payloads(tmp_path, failure):
    """A valid fingerprint cannot make malformed metadata a valid published dataset."""
    config = make_sources(tmp_path)
    build_dataset(config)
    payload = json.loads((tmp_path / "paired/metadata.json").read_text())
    if failure == "source_kind":
        payload["sources"][0]["kind"] = "training"
    elif failure == "definition":
        payload["metric_definitions"]["open_loop"]["ade"] = []
    elif failure == "duplicate_name":
        payload["metric_names"].append(payload["metric_names"][0])
    else:
        del payload["pairs_sha256"]
    identity = {key: value for key, value in payload.items() if key != "dataset_sha256"}
    payload["dataset_sha256"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    with pytest.raises((ValueError, TypeError, KeyError)):
        DatasetMetadata.from_dict(payload)


@pytest.mark.parametrize("change", ["modify", "delete"])
def test_unpaired_snapshot_rejects_changed_population(tmp_path, change):
    """A published snapshot cannot silently load a different or missing OL population."""
    config = make_sources(tmp_path, unpaired=True)
    build_dataset(config)
    path = tmp_path / "paired/unpaired_open_loop.parquet"
    if change == "delete":
        path.unlink()
    else:
        unpaired = pd.read_parquet(path)
        unpaired.at[0, "metric_values"] = [[100.0, 1.0]]
        unpaired.to_parquet(path, index=False)
    with pytest.raises((ValueError, FileNotFoundError)):
        read_dataset(config["output_dir"])


@pytest.mark.parametrize(
    "invalid",
    [
        "timestamps",
        "width",
        "identity",
        "overlap",
        "duplicate_clip",
        "context",
        "negative",
        "strings",
    ],
)
def test_unpaired_validation_prevents_invalid_publication(tmp_path, invalid):
    """Reject malformed sequences and reused paired observations before creating an output."""
    config = make_sources(tmp_path, unpaired=True)
    build_dataset(config)
    pairs, unpaired, metadata = read_dataset(config["output_dir"])
    unpaired = pd.read_parquet(tmp_path / "paired/unpaired_open_loop.parquet")
    if invalid == "timestamps":
        unpaired.at[0, "metric_timestamps_us"] = [80, 80]
        unpaired.at[0, "metric_values"] = [[1.0, 2.0], [3.0, 4.0]]
    elif invalid == "width":
        unpaired.at[0, "metric_values"] = [[1.0]]
    elif invalid == "identity":
        unpaired.at[0, "clip_id"] = ""
    elif invalid == "overlap":
        unpaired.at[0, "clip_id"] = "clip"
        unpaired.at[0, "metric_timestamps_us"] = [100]
    elif invalid == "duplicate_clip":
        unpaired = pd.concat([unpaired, unpaired], ignore_index=True)
    elif invalid == "context":
        unpaired.at[0, "scene_window_id"] = "invented-window"
    elif invalid == "strings":
        unpaired.at[0, "metric_values"] = [["4.0", "1.0"]]
    else:
        unpaired.at[0, "metric_timestamps_us"] = [-1]
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="[Uu]npaired"):
        write_dataset(output, pairs, metadata, {}, unpaired_open_loop=unpaired)
    assert not output.exists()


def test_alpasim_config_change_rejects_stale_metric_metadata(tmp_path):
    """AlpaSim settings must still match the source config bound by the TTC evaluation."""
    config = make_sources(tmp_path)
    path = tmp_path / "run/alpasim.yaml"
    settings = json.loads(path.read_text())
    settings["runtime"]["simulation_config"]["n_sim_steps"] = 100
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="config.*metadata"):
        build_dataset(config)
    assert not Path(config["output_dir"]).exists()


def test_alpasim_summary_identity_includes_scoring_provenance(tmp_path):
    """Equal numeric targets from different AlpaSim summaries retain different provenance."""
    config = make_sources(tmp_path)
    build_dataset(config)
    pairs, unpaired, metadata = read_dataset(config["output_dir"])
    summary_path = tmp_path / "run/alpasim/aggregate/results-summary.json"
    summary = json.loads(summary_path.read_text())
    summary["scorer_version"] = "alternate"
    summary_path.write_text(json.dumps(summary))
    metric_path = tmp_path / "cl/evaluation_metadata.json"
    provenance = json.loads(metric_path.read_text())
    provenance["source_runs"][0]["summary_sha256"] = hashlib.sha256(
        summary_path.read_bytes()
    ).hexdigest()
    metric_path.write_text(json.dumps(provenance))
    config["output_dir"] = str(tmp_path / "alternate")
    build_dataset(config)
    alternate_pairs, _, alternate_metadata = read_dataset(config["output_dir"])
    np.testing.assert_allclose(
        np.stack(pairs.summary_values), np.stack(alternate_pairs.summary_values), equal_nan=True
    )
    assert metadata.dataset_sha256 != alternate_metadata.dataset_sha256


def test_unmatched_empty_scored_rollout_is_counted(tmp_path):
    """An upstream-valid empty rollout without OL inputs cannot discard useful pairs."""
    config = make_sources(tmp_path)
    config["include_alpasim_metrics"] = False
    reader = ShardedArtifactReader(tmp_path / "cl", CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA)
    _, record = next(reader.iter_records())
    empty = replace(
        record,
        scene_key="unmatched-scene",
        clip_id="unmatched-clip",
        usdz_uuid="unmatched-asset",
        timestamps_us=torch.empty(0, dtype=torch.int64),
        metrics={name: values[:0] for name, values in record.metrics.items()},
        valid={name: mask[:0] for name, mask in record.valid.items()},
        summaries={"constant_velocity_ttc/min_ttc_s": float("nan")},
        summary_valid={"constant_velocity_ttc/min_ttc_s": False},
    )
    empty.validate()
    directory = tmp_path / "empty-cl"
    writer = ShardedArtifactWriter(
        directory,
        rank=0,
        world_size=1,
        records_per_shard=100,
        resume=False,
        schema=CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA,
    )
    writer.append(empty)
    writer.flush()
    writer.write_index()
    merge_sharded_result_indices(directory, CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA, world_size=1)
    shutil.copyfile(
        tmp_path / "cl/evaluation_metadata.json", directory / "evaluation_metadata.json"
    )
    config["closed_loop_dirs"].append(str(directory))
    build_dataset(config)
    pairs, _, _ = read_dataset(config["output_dir"])
    assert len(pairs) == 3
    report = json.loads((tmp_path / "paired/pairing_report.json").read_text())
    assert report["closed_loop_rollouts"] == 4 and report["unpaired_rollouts"] == 1


@pytest.mark.parametrize("identity", ["scene_window_id", "clip_id", "pair_id"])
def test_snapshot_requires_required_paired_identity(tmp_path, identity):
    """Reject anonymous paired rows even when there is no repeated-context comparison."""
    config = make_sources(tmp_path)
    build_dataset(config)
    pairs, unpaired, metadata = read_dataset(config["output_dir"])
    pairs = pairs.iloc[:1].copy()
    pairs.at[0, identity] = None
    output = tmp_path / "anonymous"
    with pytest.raises(ValueError, match="identity"):
        write_dataset(output, pairs, metadata, {}, unpaired_open_loop=unpaired)
    assert not output.exists()


@pytest.mark.parametrize("column", ["metric_values", "summary_values"])
def test_snapshot_requires_numeric_measurements(tmp_path, column):
    """A checked snapshot must support numeric operations without string conversion."""
    config = make_sources(tmp_path)
    build_dataset(config)
    pairs, unpaired, metadata = read_dataset(config["output_dir"])
    pairs = pairs.iloc[:1].copy()
    values = np.stack(pairs.iloc[0][column]).astype(str).tolist()
    pairs.at[0, column] = values
    output = tmp_path / "strings"
    with pytest.raises(ValueError, match="numeric"):
        write_dataset(output, pairs, metadata, {}, unpaired_open_loop=unpaired)
    assert not output.exists()


def test_invalid_closed_loop_summaries_remain_missing_targets(tmp_path):
    """A finite scalar with false validity cannot become a supervised target."""
    config = make_sources(tmp_path)
    shard = next((tmp_path / "cl").glob("rank=*/metrics-*.pt"))
    loaded = CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA.load_shard(shard)
    record = loaded.records[0]
    loaded.records[0] = replace(
        record,
        summaries={**record.summaries, "progress/delta": -99.0},
        summary_valid={**record.summary_valid, "progress/delta": False},
    )
    CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA.save_shard(
        shard, rank=loaded.rank, shard_id=loaded.shard_id, records=loaded.records
    )
    build_dataset(config)
    pairs, _, metadata = read_dataset(config["output_dir"])
    progress = np.stack(pairs.summary_values)[:, metadata.summary_names.index("progress/delta")]
    assert np.isnan(progress[0])
    np.testing.assert_allclose(progress[1:], [-3.0, -2.0])
    original = CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA.load_shard(shard).records[0]
    assert original.summaries["progress/delta"] == -99.0
    assert original.summary_valid["progress/delta"] is False
