# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real protobuf-file loading, sharded metric execution, and resume regressions."""

import asyncio
import hashlib
import json
import struct
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from alpasim_grpc.v0.logging_pb2 import LogEntry
from omegaconf import OmegaConf

from halos_safe.evaluators.closed_loop.asl import load_asl
from halos_safe.evaluators.closed_loop.metrics.constant_velocity_ttc import (
    ConstantVelocityTTC,
)
from halos_safe.evaluators.closed_loop.runner import (
    build_metric_record,
    discover_rollouts,
    run_closed_loop_metrics,
)
from halos_safe.runtime.sharded_artifacts import (
    ShardedArtifactReader,
    merge_sharded_result_indices,
)
from halos_safe.schema.closed_loop_eval import CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA


@pytest.fixture
def usdz_dir(tmp_path):
    """Pin an original recording whose origin differs from the ASL context start."""
    directory = tmp_path / "usdz"
    directory.mkdir()
    _write_usdz(directory)
    return directory


def _write_usdz(directory, uuid="artifact", clip_id="test", start=100000, end=2000000):
    """Write the real archive members used to establish clip identity and its clock."""
    clip = pd.DataFrame(
        [{"key": {"clip_id": clip_id, "time_range": {"start_micros": start, "end_micros": end}}}]
    )
    with zipfile.ZipFile(directory / "artifact.usdz", "w") as archive:
        archive.writestr("metadata.yaml", json.dumps({"uuid": uuid}))
        archive.writestr("clipgt/clip.parquet", clip.to_parquet(index=False))


def _write_asl(path, session="session", extra_entries=()):
    """Write genuine framed protobufs for a translating ego and stationary vehicle."""
    metadata = LogEntry()
    rollout = metadata.rollout_metadata
    rollout.session_metadata.session_uuid = session
    rollout.session_metadata.start_timestamp_us = 500000
    rollout.session_metadata.render_start_timestamp_us = 1000000
    rollout.session_metadata.control_timestep_us = 100000
    rollout.session_metadata.scene.source.clip.clip_id = "clipgt-test"
    rollout.session_metadata.scene.source.clip.usdz_uuid = "artifact"
    rollout.force_gt_duration = 100000
    rollout.transform_ego_coords_rig_to_aabb.vec.x = 1.7
    rollout.transform_ego_coords_rig_to_aabb.quat.w = 1
    for actor_id in ["EGO", "other"]:
        actor = rollout.actor_definitions.actor_aabb.add(actor_id=actor_id)
        actor.aabb.size_x, actor.aabb.size_y, actor.aabb.size_z = 4, 2, 2
    entries = [metadata]
    for delta in [0, 100000, 200000, 300000]:
        timestamp = 1000000 + delta
        entry = LogEntry()
        entry.actor_poses.timestamp_us = timestamp
        for actor_id in ["EGO", "other"]:
            actor = entry.actor_poses.actor_poses.add(actor_id=actor_id)
            actor.actor_pose.vec.x = delta * 5e-6 if actor_id == "EGO" else 20
            actor.actor_pose.quat.w = 1
        entries.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        for entry in [*entries, *extra_entries]:
            payload = entry.SerializeToString()
            file.write(struct.pack(">I", len(payload)))
            file.write(payload)
    return entries


def _write_source(root, run_uuid, count=1):
    """Create a completed AlpaSim campaign with genuine ASLs and aggregate identities."""
    root.mkdir(parents=True)
    OmegaConf.save(
        OmegaConf.create(
            {
                "run_name": "source",
                "checkpoint_path": "/checkpoints/test",
            }
        ),
        root / "halos.yaml",
    )
    OmegaConf.save(
        OmegaConf.create({"driver": {"model": {"checkpoint_path": "/checkpoints/test"}}}),
        root / "alpasim.yaml",
    )
    task = root / "alpasim/task-0"
    task.mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"run_uuid": f"task-{run_uuid}"}), task / "run_metadata.yaml")
    OmegaConf.save(
        OmegaConf.create(
            {"scene_materialization": {"rejected_count": 1, "rejections": [{"reason": "no nav"}]}}
        ),
        task / "scene-manifest.yaml",
    )
    results = {"schema_version": 1, "rollouts": []}
    for number in range(count):
        session = f"session-{number}"
        path = task / f"rollouts/clipgt-test@t0=AUTO/{session}/rollout.asl"
        _write_asl(path, session)
        (path.parent / "_complete").touch()
        results["rollouts"].append(
            {
                "run_uuid": run_uuid,
                "scene_key": "clipgt-test@t0=AUTO",
                "rollout_id": session,
                "metrics": {},
            }
        )
    results["rollouts"].append(
        {
            "run_uuid": f"task-{run_uuid}",
            "scene_key": "skipped",
            "rollout_id": "failed",
            "metrics": {"error": "no nav"},
        }
    )
    target = root / "alpasim/aggregate/results-summary.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(results))


def _config(sources, output):
    """Configure real CPU TTC computation with one record per shard."""
    return OmegaConf.create(
        {
            "source_run_dirs": [str(path) for path in sources],
            "usdz_dir": str(output.parent / "usdz"),
            "output_dir": str(output),
            "artifacts": {"records_per_shard": 1, "flush_interval_s": 1800},
            "runtime": {
                "resume": False,
                "cpu_threads": 1,
                "cpu_interop_threads": 1,
                "progress_interval_s": 60,
            },
            "metrics": {
                "constant_velocity_ttc": {
                    "_target_": (
                        "halos_safe.evaluators.closed_loop.metrics."
                        "constant_velocity_ttc.ConstantVelocityTTC"
                    ),
                    "horizon_s": 10,
                    "max_history_gap_s": 0.5,
                }
            },
        }
    )


def test_discover_local_docker_layout(tmp_path):
    """Completed local Docker runs have metadata and rollouts directly under alpasim/."""
    source = tmp_path / "source"
    _write_source(source, "local-run")
    task = source / "alpasim/task-0"
    for path in task.iterdir():
        path.rename(task.parent / path.name)
    task.rmdir()
    index, sources = discover_rollouts([str(source)])
    assert len(index) == 1
    assert Path(index.iloc[0].asl_path).is_file()
    assert sources[0]["tasks"][0]["task_dir"] == str(source / "alpasim")
    assert sources[0]["completed_rollouts"] == 1


def test_discover_split_parent_preserves_overlapping_rollout_ids(tmp_path):
    parent = tmp_path / "transfer"
    parts = ["part-00", "part-01"]
    for part in parts:
        _write_source(parent / part, f"aggregate-{part}")
    (parent / "campaigns.json").write_text(json.dumps({"parts": parts}))
    index, sources = discover_rollouts([str(parent)])
    explicit, explicit_sources = discover_rollouts([str(parent / part) for part in parts])
    pd.testing.assert_frame_equal(index, explicit)
    assert sources == explicit_sources
    assert index.source_run_uuid.nunique() == 2
    assert len(index[["scene_key", "rollout_id"]].drop_duplicates()) == 1
    with pytest.raises(ValueError, match="Repeated source run UUID"):
        discover_rollouts([str(parent), str(parent / parts[0])])
    (parent / parts[1] / "alpasim/aggregate/results-summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="part-01"):
        discover_rollouts([str(parent)])


def test_loader_uses_recording_origin_and_preserves_world_boxes(tmp_path, usdz_dir):
    """The recording origin and policy handover are independent of the context start."""
    path = tmp_path / "rollout.asl"
    entries = _write_asl(path)
    # Repeated identical state is harmless; images/other protobuf payloads are unused.
    _write_asl(path, extra_entries=[entries[-1], LogEntry()])
    log = asyncio.run(load_asl(path, usdz_dir))
    assert log.takeover_timestamp_us == 1100000
    assert log.clip_id == "test"
    assert log.usdz_uuid == "artifact"
    assert log.recording_start_timestamp_us == 100000
    assert log.recording_end_timestamp_us == 2000000
    assert log.scene_key == "clipgt-test@t0=AUTO"
    np.testing.assert_allclose(log.positions_m[:, 0, 0], [0, 0.5, 1, 1.5])
    np.testing.assert_allclose(log.positions_m[:, 1, 0], 20)
    np.testing.assert_allclose(log.dimensions_m, [[4, 2, 2], [4, 2, 2]])


@pytest.mark.parametrize("failure", ["asset", "clip", "bounds"])
def test_loader_rejects_inconsistent_recording_identity(tmp_path, usdz_dir, failure):
    """A pinned archive must identify the logged asset and clip with valid recording bounds."""
    path = tmp_path / "rollout.asl"
    _write_asl(path)
    if failure == "asset":
        _write_usdz(usdz_dir, uuid="different")
    elif failure == "clip":
        _write_usdz(usdz_dir, clip_id="different")
    else:
        _write_usdz(usdz_dir, end=100000)
    with pytest.raises(ValueError, match="USDZ"):
        asyncio.run(load_asl(path, usdz_dir))


def test_loader_requires_pinned_recording_table(tmp_path, usdz_dir):
    """Neither context start nor archive metadata can substitute for the recording clock."""
    path = tmp_path / "rollout.asl"
    _write_asl(path)
    with zipfile.ZipFile(usdz_dir / "artifact.usdz", "w") as archive:
        archive.writestr("metadata.yaml", '{"uuid": "artifact"}')
    with pytest.raises(KeyError, match="clipgt/clip.parquet"):
        asyncio.run(load_asl(path, usdz_dir))


def test_loader_rejects_truncation_and_conflicting_duplicate_poses(tmp_path, usdz_dir):
    """Partial/corrupt logs cannot silently become completed metric records."""
    path = tmp_path / "rollout.asl"
    entries = _write_asl(path)
    with path.open("ab") as file:
        file.write(struct.pack(">I", 20) + b"partial")
    with pytest.raises(OSError, match="Malformed"):
        asyncio.run(load_asl(path, usdz_dir))
    entries[-1].actor_poses.actor_poses[0].actor_pose.vec.x = 999
    _write_asl(path, extra_entries=[entries[-1]])
    with pytest.raises(ValueError, match="Conflicting"):
        asyncio.run(load_asl(path, usdz_dir))


def test_two_rank_resume_keeps_same_clip_across_source_runs(tmp_path, monkeypatch, usdz_dir):
    """Whole-log sharding preserves source identities and resumes without extra shards."""
    first, second, output = tmp_path / "first", tmp_path / "second", tmp_path / "metrics"
    _write_source(first, "run-a", count=2)
    _write_source(second, "run-b")
    config = _config([first, second], output)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    for rank in [0, 1]:
        monkeypatch.setenv("RANK", str(rank))
        run_closed_loop_metrics(config)
    merge_sharded_result_indices(output, CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA, world_size=2)
    reader = ShardedArtifactReader(output, CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA)
    records = [record for _, record in reader.iter_records()]
    assert len(records) == 3
    assert {record.source_run_uuid for record in records} == {"run-a", "run-b"}
    for record in records:
        assert record.usdz_uuid == "artifact"
        assert record.recording_start_timestamp_us == 100000
        assert record.recording_end_timestamp_us == 2000000
        assert record.timestamps_us.tolist() == [1200000, 1300000]
        assert record.summaries["constant_velocity_ttc/min_ttc_s"] == pytest.approx(2.9)
        assert record.valid["constant_velocity_ttc/ttc_s"].all()
        assert record.extras["constant_velocity_ttc"]["actor_ids"] == ["other", "other"]
    source_index = pd.read_parquet(output / "source_index.parquet")
    assert len(source_index) == 3
    provenance = json.loads((output / "evaluation_metadata.json").read_text())
    assert {source["run_uuid"] for source in provenance["source_runs"]} == {"run-a", "run-b"}
    for source in provenance["source_runs"]:
        assert source["checkpoint_path"] == "/checkpoints/test"
        assert source["failed_scenes"][0]["metrics"]["error"] == "no nav"
        assert source["tasks"][0]["run_uuid"] == f"task-{source['run_uuid']}"
        config_path = (first if source["run_uuid"] == "run-a" else second) / "halos.yaml"
        assert source["config_sha256"] == hashlib.sha256(config_path.read_bytes()).hexdigest()
    before = sorted(output.glob("rank=*/metrics-*.pt"))
    config.runtime.resume = True
    for rank in [0, 1]:
        monkeypatch.setenv("RANK", str(rank))
        run_closed_loop_metrics(config)
    assert sorted(output.glob("rank=*/metrics-*.pt")) == before
    with pytest.raises(ValueError, match="recording bounds"):
        replace(records[0], recording_end_timestamp_us=1250000).validate()
    config.usdz_dir = str(tmp_path / "different-assets")
    with pytest.raises(ValueError, match="evaluation metadata"):
        run_closed_loop_metrics(config)
    config.usdz_dir = str(usdz_dir)
    config.metrics.constant_velocity_ttc.horizon_s = 5
    with pytest.raises(ValueError, match="evaluation metadata"):
        run_closed_loop_metrics(config)


def test_changed_source_or_missing_completion_is_rejected(tmp_path, monkeypatch, usdz_dir):
    """Resume refuses changed input logs and successful results without completion markers."""
    source, output = tmp_path / "source", tmp_path / "metrics"
    _write_source(source, "run-a")
    for name in ["RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID"]:
        monkeypatch.delenv(name, raising=False)
    config = _config([source], output)
    run_closed_loop_metrics(config)
    path = next(source.glob("alpasim/task-*/rollouts/*/*/*.asl"))
    with path.open("ab") as file:
        file.write(b"broken")
    config.runtime.resume = True
    with pytest.raises(ValueError, match="evaluation metadata"):
        run_closed_loop_metrics(config)
    (path.parent / "_complete").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        discover_rollouts([str(source)])


def test_later_corrupt_log_preserves_finished_rollouts(tmp_path, monkeypatch, usdz_dir):
    """A file failure flushes earlier pending results even below the shard-size limit."""
    source, output = tmp_path / "source", tmp_path / "metrics"
    _write_source(source, "run-a", count=2)
    paths = sorted(source.glob("alpasim/task-*/rollouts/*/*/*.asl"))
    with paths[-1].open("ab") as file:
        file.write(struct.pack(">I", 10) + b"bad")
    for name in ["RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID"]:
        monkeypatch.delenv(name, raising=False)
    config = _config([source], output)
    config.artifacts.records_per_shard = 128
    with pytest.raises(OSError, match="Malformed"):
        run_closed_loop_metrics(config)
    index = pd.read_parquet(output / "rank=00000/result_index.parquet")
    assert index.rollout_id.tolist() == ["session-0"]
    shard = CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA.load_shard(output / index.shard_path.iloc[0])
    assert shard.records[0].summaries["constant_velocity_ttc/min_ttc_s"] == pytest.approx(2.9)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"usdz_uuid": ""}, "identity"),
        ({"recording_start_timestamp_us": 1200000}, "recording bounds"),
        ({"recording_end_timestamp_us": 1100000}, "recording bounds"),
        ({"recording_end_timestamp_us": 100000}, "recording bounds"),
        ({"timestamps_us": torch.tensor([1100000, 1200000])}, "after policy handover"),
        ({"timestamps_us": torch.tensor([1200000, 1200000])}, "increase strictly"),
        ({"timestamps_us": torch.tensor([1200000, 2000001])}, "recording bounds"),
    ],
)
def test_metric_record_rejects_invalid_identity_and_clocks(tmp_path, usdz_dir, changes, message):
    """Persisted records require asset identity and bounded, strictly controlled timestamps."""
    path = tmp_path / "rollout.asl"
    _write_asl(path)
    log = asyncio.run(load_asl(path, usdz_dir))
    record = build_metric_record("run", log, {"ttc": ConstantVelocityTTC()})
    with pytest.raises(ValueError, match=message):
        replace(record, **changes).to_dict()


@pytest.mark.parametrize("schema_version", [1, 2])
def test_metric_reader_rejects_older_shards(tmp_path, usdz_dir, schema_version):
    """Older artifacts cannot silently omit required recording identity or summary validity."""
    path = tmp_path / "rollout.asl"
    _write_asl(path)
    log = asyncio.run(load_asl(path, usdz_dir))
    record = build_metric_record("run", log, {"ttc": ConstantVelocityTTC()})
    shard = tmp_path / "metrics.pt"
    CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA.save_shard(shard, rank=0, shard_id=0, records=[record])
    payload = torch.load(shard, weights_only=True)
    payload["schema_version"] = schema_version
    torch.save(payload, shard)
    with pytest.raises(ValueError, match="schema_version"):
        CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA.load_shard(shard)


@pytest.mark.parametrize("failure", ["duplicate", "mixed_uuid", "missing_asl"])
def test_alpasim_aggregate_rollout_identity_is_unambiguous(tmp_path, failure):
    """Task UUIDs cannot replace the aggregate identity or hide ambiguous coverage."""
    source = tmp_path / "source"
    _write_source(source, "aggregate-id", count=2)
    path = source / "alpasim/aggregate/results-summary.json"
    summary = json.loads(path.read_text())
    if failure == "duplicate":
        summary["rollouts"].insert(0, summary["rollouts"][0].copy())
    elif failure == "mixed_uuid":
        summary["rollouts"][1]["run_uuid"] = "different"
    else:
        summary["rollouts"][0]["rollout_id"] = "missing"
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="Duplicate|aggregate run UUID|Missing ASL"):
        discover_rollouts([str(source)])


@pytest.mark.parametrize(
    "relative",
    [
        "halos.yaml",
        "alpasim.yaml",
        "alpasim/task-0/scene-manifest.yaml",
        "alpasim/aggregate/results-summary.json",
    ],
)
def test_resume_binds_alpasim_campaign_provenance(tmp_path, monkeypatch, usdz_dir, relative):
    """Changed AlpaSim configuration, materialization, or summary invalidates resume."""
    source, output = tmp_path / "source", tmp_path / "metrics"
    _write_source(source, "aggregate-id")
    for name in ["RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID"]:
        monkeypatch.delenv(name, raising=False)
    config = _config([source], output)
    run_closed_loop_metrics(config)
    path = source / relative
    path.write_text(path.read_text() + "\n")
    config.runtime.resume = True
    with pytest.raises(ValueError, match="evaluation metadata"):
        run_closed_loop_metrics(config)
