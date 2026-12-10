# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for open-loop output schema and artifact writing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from halos_safe.runtime.sharded_artifacts import (
    ShardedArtifactWriter,
    merge_sharded_result_indices,
)
from halos_safe.schema.open_loop import (
    OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
    OpenLoopTrajectoryRecord,
)


def _record(clip_id: str, timestamp_us: int) -> OpenLoopTrajectoryRecord:
    """Create a valid trajectory record for tests."""
    return OpenLoopTrajectoryRecord(
        clip_id=clip_id,
        eval_timestamp_us=timestamp_us,
        trajectory_frame_timestamp_us=timestamp_us,
        timestamps_us=torch.tensor([timestamp_us, timestamp_us + 100_000], dtype=torch.int64),
        plan_xyz_rig_m=torch.zeros((2, 3), dtype=torch.float32),
        plan_quat_rig_wxyz=torch.ones((2, 4), dtype=torch.float32),
        extras={"selected_index": 1},
    )


def test_schema_round_trip(tmp_path) -> None:
    """A saved shard loads back through the versioned schema."""
    path = tmp_path / "trajectories.pt"

    OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA.save_shard(
        path,
        rank=0,
        shard_id=0,
        records=[_record("clip_a", 10)],
    )
    loaded = OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA.load_shard(path)

    assert loaded.records[0].clip_id == "clip_a"
    torch.testing.assert_close(
        loaded.records[0].plan_xyz_rig_m,
        torch.zeros((2, 3), dtype=torch.float32),
    )
    assert loaded.records[0].extras["selected_index"] == 1


def test_schema_round_trip_normalizes_numpy_extras(tmp_path) -> None:
    """Debug extras are written in a form accepted by the safe torch loader."""
    path = tmp_path / "trajectories.pt"
    record = _record("clip_a", 10)
    record = OpenLoopTrajectoryRecord(
        clip_id=record.clip_id,
        eval_timestamp_us=record.eval_timestamp_us,
        trajectory_frame_timestamp_us=record.eval_timestamp_us,
        timestamps_us=record.timestamps_us,
        plan_xyz_rig_m=record.plan_xyz_rig_m,
        plan_quat_rig_wxyz=record.plan_quat_rig_wxyz,
        extras={
            "candidate_positions": np.zeros((1, 2, 3), dtype=np.float32),
            "selected_index": np.int64(1),
        },
    )

    OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA.save_shard(
        path,
        rank=0,
        shard_id=0,
        records=[record],
    )
    loaded = OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA.load_shard(path)

    torch.testing.assert_close(
        loaded.records[0].extras["candidate_positions"],
        torch.zeros((1, 2, 3), dtype=torch.float32),
    )
    assert loaded.records[0].extras["selected_index"] == 1


def test_schema_rejects_unsupported_extras(tmp_path) -> None:
    """Unsupported debug objects fail before writing an unsafe shard."""
    path = tmp_path / "trajectories.pt"
    record = _record("clip_a", 10)
    record = OpenLoopTrajectoryRecord(
        clip_id=record.clip_id,
        eval_timestamp_us=record.eval_timestamp_us,
        trajectory_frame_timestamp_us=record.eval_timestamp_us,
        timestamps_us=record.timestamps_us,
        plan_xyz_rig_m=record.plan_xyz_rig_m,
        plan_quat_rig_wxyz=record.plan_quat_rig_wxyz,
        extras={"debug_object": object()},
    )

    with pytest.raises(TypeError, match="Unsupported artifact payload type"):
        OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA.save_shard(
            path,
            rank=0,
            shard_id=0,
            records=[record],
        )


def test_schema_rejects_shape_mismatch() -> None:
    """The core plan tensors must share the same horizon."""
    record = OpenLoopTrajectoryRecord(
        clip_id="clip_a",
        eval_timestamp_us=10,
        trajectory_frame_timestamp_us=10,
        timestamps_us=torch.tensor([10], dtype=torch.int64),
        plan_xyz_rig_m=torch.zeros((1, 3), dtype=torch.float32),
        plan_quat_rig_wxyz=torch.zeros((2, 4), dtype=torch.float32),
    )

    with pytest.raises(ValueError, match="matching"):
        record.validate()


def test_trajectory_shard_writer_batches_records(tmp_path) -> None:
    """Writer stores many eval rows in shard files and writes an index parquet."""
    writer = ShardedArtifactWriter(
        tmp_path,
        rank=0,
        world_size=1,
        records_per_shard=2,
        resume=False,
        schema=OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
    )

    writer.append(_record("clip_a", 10))
    writer.append(_record("clip_b", 20))
    writer.append(_record("clip_c", 30))
    writer.flush()
    writer.write_index()

    index_path = tmp_path / "rank=00000" / "result_index.parquet"
    index = pd.read_parquet(index_path)
    assert list(index["record_index"]) == [0, 1, 0]
    assert sorted(path.name for path in (tmp_path / "rank=00000").glob("*.pt")) == [
        f"{OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA.shard_prefix}-000000.pt",
        f"{OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA.shard_prefix}-000001.pt",
    ]

    first_shard = OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA.load_shard(
        tmp_path / index.iloc[0]["shard_path"]
    )
    assert [record.clip_id for record in first_shard.records] == ["clip_a", "clip_b"]

    merged_path = merge_sharded_result_indices(
        tmp_path,
        OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
        world_size=1,
    )
    merged = pd.read_parquet(merged_path)
    assert list(merged["clip_id"]) == ["clip_a", "clip_b", "clip_c"]


def test_trajectory_shard_writer_requires_resume_for_existing_shards(tmp_path) -> None:
    """Existing rank-local shards are not overwritten unless resume is explicit."""
    writer = ShardedArtifactWriter(
        tmp_path,
        rank=0,
        world_size=1,
        records_per_shard=2,
        resume=False,
        schema=OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
    )
    writer.append(_record("clip_a", 10))
    writer.flush()

    with pytest.raises(FileExistsError, match="runtime.resume=true"):
        ShardedArtifactWriter(
            tmp_path,
            rank=0,
            world_size=1,
            records_per_shard=2,
            resume=False,
            schema=OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
        )


def test_trajectory_shard_writer_resumes_from_existing_shards(tmp_path) -> None:
    """Resume scans existing shards and continues at the next shard id."""
    writer = ShardedArtifactWriter(
        tmp_path,
        rank=0,
        world_size=1,
        records_per_shard=2,
        resume=False,
        schema=OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
    )
    writer.append(_record("clip_a", 10))
    writer.append(_record("clip_b", 20))
    writer.flush()

    resumed = ShardedArtifactWriter(
        tmp_path,
        rank=0,
        world_size=1,
        records_per_shard=2,
        resume=True,
        schema=OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
    )
    assert resumed.completed_keys == {("clip_a", 10), ("clip_b", 20)}

    resumed.append(_record("clip_c", 30))
    resumed.flush()
    resumed.write_index()

    assert sorted(path.name for path in (tmp_path / "rank=00000").glob("*.pt")) == [
        f"{OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA.shard_prefix}-000000.pt",
        f"{OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA.shard_prefix}-000001.pt",
    ]
    index = pd.read_parquet(tmp_path / "rank=00000" / "result_index.parquet")
    assert list(index["clip_id"]) == ["clip_a", "clip_b", "clip_c"]
