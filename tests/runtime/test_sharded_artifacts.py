# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for generic sharded artifact IO."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from halos_safe.runtime import sharded_artifacts
from halos_safe.runtime.sharded_artifacts import (
    IDENTITY_FIELD,
    ShardedArtifactReader,
    ShardedArtifactSchema,
    ShardedArtifactWriter,
    merge_sharded_result_indices,
)


@dataclass(frozen=True)
class ToyRecord:
    """Minimal record type for generic sharded IO tests."""

    key: str = field(metadata=IDENTITY_FIELD)
    value: int

    def to_dict(self) -> dict[str, Any]:
        """Return a persisted payload for the toy record."""
        return {"key": self.key, "value": self.value}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ToyRecord:
        """Build a toy record from a persisted payload."""
        return cls(key=str(payload["key"]), value=int(payload["value"]))


TOY_ARTIFACT_SCHEMA = ShardedArtifactSchema(
    record_type=ToyRecord,
    schema_name="halos_safe.test.toy_shard",
    schema_version=1,
    shard_prefix="toy",
)


def _create_toy_writer(
    output_dir: Path,
    rank: int = 0,
    world_size: int = 1,
    records_per_shard: int = 2,
    resume: bool = False,
) -> ShardedArtifactWriter[ToyRecord]:
    """Create a generic writer for the toy schema."""
    return ShardedArtifactWriter(
        output_dir,
        rank=rank,
        world_size=world_size,
        records_per_shard=records_per_shard,
        resume=resume,
        schema=TOY_ARTIFACT_SCHEMA,
    )


def test_time_flushed_records_can_resume_without_a_rank_index(tmp_path, monkeypatch) -> None:
    """A time-triggered checkpoint survives interruption before the index is written."""
    now = 0.0
    monkeypatch.setattr(sharded_artifacts, "monotonic", lambda: now)
    writer = ShardedArtifactWriter(
        tmp_path,
        rank=0,
        world_size=1,
        records_per_shard=100,
        resume=False,
        schema=TOY_ARTIFACT_SCHEMA,
        flush_interval_s=1800,
    )
    writer.append(ToyRecord(key="a", value=1))
    now = 1799.0
    writer.append(ToyRecord(key="b", value=2))
    assert not list(tmp_path.glob("rank=*/toy-*.pt"))
    now = 1800.0
    writer.append(ToyRecord(key="c", value=3))
    assert not (tmp_path / "rank=00000/result_index.parquet").exists()

    resumed = _create_toy_writer(tmp_path, resume=True)
    assert resumed.completed_keys == {("a",), ("b",), ("c",)}
    resumed.append(ToyRecord(key="d", value=4))
    resumed.flush()
    resumed.write_index()
    merge_sharded_result_indices(tmp_path, TOY_ARTIFACT_SCHEMA, world_size=1)
    reader = ShardedArtifactReader(tmp_path, schema=TOY_ARTIFACT_SCHEMA)
    assert [record.value for _, record in reader.iter_records()] == [1, 2, 3, 4]


def test_sharded_writer_reader_round_trip(tmp_path) -> None:
    """Generic writer stores records in shards and reader loads them by index."""
    writer = _create_toy_writer(tmp_path, records_per_shard=2)

    writer.append(ToyRecord(key="a", value=1))
    writer.append(ToyRecord(key="b", value=2))
    writer.append(ToyRecord(key="c", value=3))
    writer.flush()
    writer.write_index()

    rank_index = pd.read_parquet(tmp_path / "rank=00000" / "result_index.parquet")
    assert list(rank_index["record_index"]) == [0, 1, 0]
    assert sorted(path.name for path in (tmp_path / "rank=00000").glob("*.pt")) == [
        "toy-000000.pt",
        "toy-000001.pt",
    ]

    merge_sharded_result_indices(tmp_path, TOY_ARTIFACT_SCHEMA, world_size=1)
    reader = ShardedArtifactReader(
        tmp_path,
        schema=TOY_ARTIFACT_SCHEMA,
    )

    assert [(row["key"], record.value) for row, record in reader.iter_records()] == [
        ("a", 1),
        ("b", 2),
        ("c", 3),
    ]


def test_sharded_writer_resumes_from_existing_shards(tmp_path) -> None:
    """Resume rebuilds completed keys and continues at the next shard id."""
    writer = _create_toy_writer(tmp_path, records_per_shard=2)
    writer.append(ToyRecord(key="a", value=1))
    writer.append(ToyRecord(key="b", value=2))
    writer.flush()

    resumed = _create_toy_writer(tmp_path, records_per_shard=2, resume=True)
    assert resumed.completed_keys == {("a",), ("b",)}

    resumed.append(ToyRecord(key="c", value=3))
    resumed.flush()
    resumed.write_index()

    index = pd.read_parquet(tmp_path / "rank=00000" / "result_index.parquet")
    assert list(index["key"]) == ["a", "b", "c"]
    assert list(index["shard_id"]) == [0, 0, 1]


def test_sharded_writer_writes_empty_index_with_identity_columns(tmp_path) -> None:
    """Empty rank-local indices still include identity and shard bookkeeping columns."""
    writer = _create_toy_writer(tmp_path)

    writer.write_index()

    index = pd.read_parquet(tmp_path / "rank=00000" / "result_index.parquet")
    assert list(index.columns) == ["key", "rank", "shard_id", "shard_path", "record_index"]
    assert index.empty


def test_sharded_writer_rejects_resume_with_different_world_size(tmp_path) -> None:
    """Resume fails if the output directory was initialized with another rank count."""
    writer = _create_toy_writer(tmp_path, world_size=2)
    writer.append(ToyRecord(key="a", value=1))
    writer.flush()

    with pytest.raises(ValueError, match="world_size=2.*world_size=1"):
        _create_toy_writer(tmp_path, world_size=1, resume=True)


def test_sharded_writer_rejects_non_empty_output_dir_without_metadata(tmp_path) -> None:
    """Non-empty output directories are not backfilled with run metadata."""
    (tmp_path / "rank=00000").mkdir()

    with pytest.raises(FileExistsError, match="non-empty output_dir"):
        _create_toy_writer(tmp_path, resume=True)


@pytest.mark.parametrize("other_world_size", [4, 3])
def test_run_metadata_created_during_directory_scan(tmp_path, monkeypatch, other_world_size):
    """Accept a concurrent initialization only when its persisted rank count agrees."""
    original_iterdir = Path.iterdir
    initialized = False

    def initialize_other_rank(path):
        """Publish another rank's metadata between the existence check and scan."""
        nonlocal initialized
        if path == tmp_path and not initialized:
            initialized = True
            sharded_artifacts._ensure_run_metadata(tmp_path, other_world_size, rank=0)
            (tmp_path / "rank=00000").mkdir()
        return original_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", initialize_other_rank)
    if other_world_size == 4:
        sharded_artifacts._ensure_run_metadata(tmp_path, world_size=4, rank=3)
    else:
        with pytest.raises(ValueError, match="world_size=3.*world_size=4"):
            sharded_artifacts._ensure_run_metadata(tmp_path, world_size=4, rank=3)


def test_merge_rejects_extra_rank_index(tmp_path) -> None:
    """Merge rejects rank-local indices outside the configured rank count."""
    writer = _create_toy_writer(tmp_path)
    writer.write_index()

    stale_rank_dir = tmp_path / "rank=00001"
    stale_rank_dir.mkdir()
    pd.DataFrame(
        [
            {
                "key": "b",
                "rank": 1,
                "shard_id": 0,
                "shard_path": "rank=00001/toy-000000.pt",
                "record_index": 0,
            }
        ]
    ).to_parquet(stale_rank_dir / "result_index.parquet", index=False)

    with pytest.raises(ValueError, match="outside expected world_size=1"):
        merge_sharded_result_indices(tmp_path, TOY_ARTIFACT_SCHEMA, world_size=1)


def test_merge_rejects_missing_rank_index(tmp_path) -> None:
    """Merge requires an index from every configured rank."""
    writer = _create_toy_writer(tmp_path, world_size=2)
    writer.write_index()

    with pytest.raises(FileNotFoundError, match=r"expected ranks: \[1\]"):
        merge_sharded_result_indices(tmp_path, TOY_ARTIFACT_SCHEMA, world_size=2)


def test_merge_rejects_duplicate_record_identities(tmp_path) -> None:
    """Merge rejects records with the same identity across ranks."""
    for rank in range(2):
        writer = _create_toy_writer(tmp_path, rank=rank, world_size=2)
        writer.append(ToyRecord(key="a", value=rank))
        writer.flush()
        writer.write_index()

    with pytest.raises(ValueError, match="duplicate artifact records"):
        merge_sharded_result_indices(tmp_path, TOY_ARTIFACT_SCHEMA, world_size=2)


def test_sharded_reader_requires_schema_index_columns(tmp_path) -> None:
    """Reader validates result-index shape against the artifact schema."""
    pd.DataFrame(
        [
            {
                "key": "a",
                "rank": 0,
                "shard_id": 0,
                "shard_path": "rank=00000/toy-000000.pt",
            }
        ]
    ).to_parquet(tmp_path / "result_index.parquet", index=False)

    with pytest.raises(ValueError, match="missing columns"):
        ShardedArtifactReader(tmp_path, schema=TOY_ARTIFACT_SCHEMA)
