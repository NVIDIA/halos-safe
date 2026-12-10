# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic helpers for rank-local sharded artifacts."""

from __future__ import annotations

import json
import logging
from collections.abc import Hashable, Iterator
from dataclasses import dataclass, field, fields
from pathlib import Path
from time import monotonic
from typing import Any, Generic, Protocol, Self, TypeVar

import pandas as pd
import torch

IDENTITY_FIELD = {"is_identity": 1}
SHARD_INDEX_COLUMNS = ["rank", "shard_id", "shard_path", "record_index"]
RUN_METADATA_FILENAME = "run_metadata.json"

logger = logging.getLogger(__name__)


class ShardedArtifactRecord(Protocol):
    """Record contract required by sharded artifact schemas."""

    def to_dict(self) -> dict[str, Any]:
        """Return a persisted representation of this record."""
        ...

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Self:
        """Build a record from its persisted representation."""
        ...


RecordT = TypeVar("RecordT", bound=ShardedArtifactRecord)


@dataclass(frozen=True)
class LoadedShard(Generic[RecordT]):
    """Records and identity loaded from one shard file."""

    rank: int
    shard_id: int
    records: list[RecordT]


@dataclass(frozen=True)
class ShardedArtifactSchema(Generic[RecordT]):
    """Record type and file layout for one sharded artifact family."""

    record_type: type[RecordT]
    schema_name: str
    schema_version: int
    shard_prefix: str
    shard_suffix: str = ".pt"
    index_filename: str = "result_index.parquet"
    identity_columns: tuple[str, ...] = field(init=False)
    index_columns: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        """Validate and cache record-derived schema fields."""
        identity_columns = tuple(
            record_field.name
            for record_field in fields(self.record_type)
            if record_field.metadata.get("is_identity") == IDENTITY_FIELD["is_identity"]
        )
        if not identity_columns:
            raise ValueError(f"{self.record_type.__name__} has no identity fields.")
        object.__setattr__(self, "identity_columns", identity_columns)
        object.__setattr__(self, "index_columns", (*identity_columns, *SHARD_INDEX_COLUMNS))

    def rank_dir(self, output_dir: str | Path, rank: int) -> Path:
        """Return the rank-local output directory."""
        return Path(output_dir) / f"rank={rank:05d}"

    def shard_path(self, output_dir: str | Path, rank: int, shard_id: int) -> Path:
        """Return one rank-local shard path."""
        return self.rank_dir(output_dir, rank) / (
            f"{self.shard_prefix}-{shard_id:06d}{self.shard_suffix}"
        )

    def shard_glob(self) -> str:
        """Return the glob pattern for shard files."""
        return f"{self.shard_prefix}-*{self.shard_suffix}"

    def shard_id_from_path(self, path: Path) -> int:
        """Parse the rank-local shard id from a shard path."""
        stem = path.name.removesuffix(self.shard_suffix)
        return int(stem.removeprefix(f"{self.shard_prefix}-"))

    def save_shard(
        self,
        path: str | Path,
        rank: int,
        shard_id: int,
        records: list[RecordT],
    ) -> None:
        """Write one sharded artifact file."""
        torch.save(
            {
                "schema_name": self.schema_name,
                "schema_version": self.schema_version,
                "rank": rank,
                "shard_id": shard_id,
                "records": [record.to_dict() for record in records],
            },
            Path(path),
        )

    def load_shard(self, path: str | Path) -> LoadedShard[RecordT]:
        """Read one sharded artifact file."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload["schema_name"] != self.schema_name:
            raise ValueError(f"Unexpected schema_name: {payload['schema_name']!r}.")
        if int(payload["schema_version"]) != self.schema_version:
            raise ValueError(f"Unexpected schema_version: {payload['schema_version']!r}.")
        return LoadedShard(
            rank=int(payload["rank"]),
            shard_id=int(payload["shard_id"]),
            records=[
                self.record_type.from_dict(record_payload) for record_payload in payload["records"]
            ],
        )


class ShardedArtifactWriter(Generic[RecordT]):
    """Write records into rank-local immutable shard files."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        rank: int,
        world_size: int,
        records_per_shard: int,
        resume: bool,
        schema: ShardedArtifactSchema[RecordT],
        flush_interval_s: float | None = None,
    ) -> None:
        """Create a writer for one rank-local artifact family.

        Args:
            output_dir: Root output directory for the artifact run.
            rank: Distributed rank writing this set of outputs.
            world_size: Number of distributed ranks expected for this run.
            records_per_shard: Maximum records stored in each shard.
            resume: Whether to continue from existing rank-local shards.
            schema: Record schema and artifact file layout.
            flush_interval_s: Flush after this interval, checked when a record is appended.
        """
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}.")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}.")
        if records_per_shard <= 0:
            raise ValueError(f"records_per_shard must be positive, got {records_per_shard}.")
        if flush_interval_s is not None and flush_interval_s <= 0:
            raise ValueError("flush_interval_s must be positive when set.")
        self.flush_interval_s = flush_interval_s
        self._last_flush_time = monotonic()
        self.output_dir = Path(output_dir)
        self.rank = rank
        self.world_size = world_size
        self.records_per_shard = records_per_shard
        self.schema = schema
        self.identity_columns = self.schema.identity_columns
        self.index_columns = self.schema.index_columns
        self.rank_dir = self.schema.rank_dir(self.output_dir, rank)
        self.completed_keys: set[tuple] = set()
        self._pending: list[RecordT] = []
        self._index_rows: list[dict[str, object]] = []

        self.output_dir.mkdir(parents=True, exist_ok=True)
        _ensure_run_metadata(self.output_dir, world_size=self.world_size, rank=self.rank)

        existing_shards = []
        if self.rank_dir.exists():
            existing_shards = sorted(self.rank_dir.glob(self.schema.shard_glob()))
        if existing_shards and not resume:
            raise FileExistsError(
                f"Found existing {self.schema.shard_prefix!r} shards under {self.rank_dir}; "
                "use a new output_dir or set runtime.resume=true."
            )

        self.rank_dir.mkdir(parents=True, exist_ok=True)
        self._shard_id = _next_shard_id(existing_shards, self.schema)
        if resume:
            self._load_existing_shards(existing_shards)

    def append(self, record: RecordT) -> None:
        """Append one record and flush when the size or elapsed-time limit is reached."""
        self._pending.append(record)
        if len(self._pending) >= self.records_per_shard or (
            self.flush_interval_s is not None
            and monotonic() - self._last_flush_time >= self.flush_interval_s
        ):
            self.flush()

    def flush(self) -> None:
        """Write pending records to a new shard file."""
        if not self._pending:
            return

        pending_keys: set[tuple] = set()
        for record in self._pending:
            key = self._record_key(record)
            if key in self.completed_keys or key in pending_keys:
                raise ValueError(f"Duplicate artifact record in pending shard: {key}.")
            pending_keys.add(key)

        shard_path = self.schema.shard_path(self.output_dir, self.rank, self._shard_id)
        tmp_path = shard_path.with_name(f"{shard_path.name}.tmp")
        self.schema.save_shard(tmp_path, self.rank, self._shard_id, list(self._pending))
        tmp_path.replace(shard_path)
        logger.info(
            "Wrote sharded artifact: path=%s records=%d rank=%d shard_id=%d",
            shard_path,
            len(self._pending),
            self.rank,
            self._shard_id,
        )

        relative_shard_path = shard_path.relative_to(self.output_dir).as_posix()
        for record_index, record in enumerate(self._pending):
            self._append_index_row(record, self._shard_id, relative_shard_path, record_index)
            self.completed_keys.add(self._record_key(record))
        self._pending.clear()
        self._shard_id += 1
        self._last_flush_time = monotonic()

    def write_index(self) -> None:
        """Write the rank-local result index parquet file."""
        index_path = self.rank_dir / self.schema.index_filename
        tmp_path = index_path.with_name(f"{index_path.name}.tmp")
        df = pd.DataFrame(self._index_rows, columns=self.index_columns)
        df.to_parquet(tmp_path, index=False)
        tmp_path.replace(index_path)

    def _load_existing_shards(self, shard_paths: list[Path]) -> None:
        """Rebuild completed keys and index rows from existing shard files."""
        for shard_path in shard_paths:
            loaded = self.schema.load_shard(shard_path)
            shard_id = self.schema.shard_id_from_path(shard_path)
            if loaded.rank != self.rank:
                raise ValueError(
                    f"Shard {shard_path} belongs to rank {loaded.rank}, not rank {self.rank}."
                )
            if loaded.shard_id != shard_id:
                raise ValueError(
                    f"Shard {shard_path} has shard_id={loaded.shard_id}, expected {shard_id}."
                )

            relative_shard_path = shard_path.relative_to(self.output_dir).as_posix()
            for record_index, record in enumerate(loaded.records):
                key = self._record_key(record)
                if key in self.completed_keys:
                    raise ValueError(
                        f"Duplicate completed artifact record in {self.rank_dir}: {key}."
                    )
                self.completed_keys.add(key)
                self._append_index_row(record, shard_id, relative_shard_path, record_index)

    def _append_index_row(
        self,
        record: RecordT,
        shard_id: int,
        relative_shard_path: str,
        record_index: int,
    ) -> None:
        """Append one index row with identity fields and shard bookkeeping."""
        self._index_rows.append(
            {
                **_record_identity(record, self.identity_columns),
                "rank": self.rank,
                "shard_id": shard_id,
                "shard_path": relative_shard_path,
                "record_index": record_index,
            }
        )

    def _record_key(self, record: RecordT) -> tuple:
        """Return the hashable identity key for one artifact record."""
        identity = _record_identity(record, self.identity_columns)
        return tuple(identity[column] for column in self.identity_columns)


class ShardedArtifactReader(Generic[RecordT]):
    """Read records from a sharded artifact index."""

    def __init__(
        self,
        output_dir: str | Path,
        schema: ShardedArtifactSchema[RecordT],
    ) -> None:
        """Create an indexed reader for a sharded artifact family."""
        self.output_dir = Path(output_dir)
        self.schema = schema
        self.index = _read_result_index(self.output_dir, self.schema)
        self._cache: dict[str, LoadedShard[RecordT]] = {}

    def get(self, row: pd.Series) -> RecordT:
        """Load one indexed record."""
        shard_path = str(row["shard_path"])
        if shard_path not in self._cache:
            self._cache[shard_path] = self.schema.load_shard(self.output_dir / shard_path)
        return self._cache[shard_path].records[int(row["record_index"])]

    def iter_records(self) -> Iterator[tuple[pd.Series, RecordT]]:
        """Yield index rows and records in index order."""
        for _, row in self.index.iterrows():
            yield row, self.get(row)


def merge_sharded_result_indices(
    output_dir: str | Path,
    schema: ShardedArtifactSchema,
    world_size: int,
) -> Path:
    """Merge a complete set of rank-local indices into a top-level index.

    Args:
        output_dir: Root output directory for the artifact run.
        schema: Record schema and artifact file layout.
        world_size: Expected number of distributed ranks.

    Returns:
        Path to the merged index file.
    """
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    output_path = Path(output_dir)
    _validate_run_metadata(output_path, world_size=world_size)
    rank_indices = sorted(output_path.glob(f"rank=*/{schema.index_filename}"))
    if not rank_indices:
        raise FileNotFoundError(f"No rank-local result indices found under {output_path}.")

    rank_ids = [int(path.parent.name.removeprefix("rank=")) for path in rank_indices]
    expected_ranks = set(range(world_size))
    extra_ranks = sorted(set(rank_ids) - expected_ranks)
    if extra_ranks:
        raise ValueError(
            f"Found rank-local result indices outside expected world_size={world_size}: "
            f"{extra_ranks}."
        )
    missing_ranks = sorted(expected_ranks - set(rank_ids))
    if missing_ranks:
        raise FileNotFoundError(
            f"Missing rank-local result indices for expected ranks: {missing_ranks}."
        )

    merged = pd.concat([pd.read_parquet(path) for path in rank_indices], ignore_index=True)
    sort_columns = list(schema.identity_columns)
    missing_columns = set(sort_columns) - set(merged.columns)
    if missing_columns:
        raise ValueError(f"Result index is missing identity columns: {sorted(missing_columns)}.")
    duplicates = merged.duplicated(sort_columns, keep=False)
    if duplicates.any():
        duplicate_rows = merged.loc[duplicates, [*sort_columns, "rank"]]
        raise ValueError(
            "Merged result index contains duplicate artifact records: "
            f"{duplicate_rows.head(10).to_dict(orient='records')}."
        )
    merged = merged.sort_values(sort_columns).reset_index(drop=True)
    index_path = output_path / schema.index_filename
    tmp_path = index_path.with_name(f"{index_path.name}.tmp")
    merged.to_parquet(tmp_path, index=False)
    tmp_path.replace(index_path)
    return index_path


def _read_result_index(output_dir: Path, schema: ShardedArtifactSchema) -> pd.DataFrame:
    """Read a schema-backed result index."""
    index = pd.read_parquet(output_dir / schema.index_filename)
    missing_columns = set(schema.index_columns) - set(index.columns)
    if missing_columns:
        raise ValueError(f"Result index is missing columns: {sorted(missing_columns)}.")
    return index


def _next_shard_id(shard_paths: list[Path], schema: ShardedArtifactSchema) -> int:
    """Return the next rank-local shard id after existing shard paths."""
    if not shard_paths:
        return 0
    return max(schema.shard_id_from_path(path) for path in shard_paths) + 1


def _ensure_run_metadata(output_dir: Path, world_size: int, rank: int) -> None:
    """Persist or validate the rank count for an artifact run."""
    metadata_path = output_dir / RUN_METADATA_FILENAME
    if metadata_path.exists():
        _validate_run_metadata(output_dir, world_size=world_size)
        return

    metadata_tmp_prefix = f".{RUN_METADATA_FILENAME}.rank="
    existing_paths = [
        path for path in output_dir.iterdir() if not path.name.startswith(metadata_tmp_prefix)
    ]
    if existing_paths:
        if metadata_path.exists():
            _validate_run_metadata(output_dir, world_size=world_size)
            return
        raise FileExistsError(
            f"Missing {metadata_path}; refusing to initialize non-empty output_dir. "
            "Use a fresh output_dir for this run."
        )

    payload = {"world_size": world_size}
    tmp_path = output_dir / f".{RUN_METADATA_FILENAME}.rank={rank:05d}.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if metadata_path.exists():
        tmp_path.unlink(missing_ok=True)
    else:
        tmp_path.replace(metadata_path)
    _validate_run_metadata(output_dir, world_size=world_size)


def _validate_run_metadata(output_dir: Path, world_size: int) -> None:
    """Raise if persisted run metadata is missing or uses another rank count."""
    metadata_path = output_dir / RUN_METADATA_FILENAME
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing {metadata_path}; cannot safely validate merge world_size."
        )
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    stored_world_size = int(payload["world_size"])
    if stored_world_size <= 0:
        raise ValueError(f"Invalid world_size in {metadata_path}: {stored_world_size}.")
    if stored_world_size != world_size:
        raise ValueError(
            f"Artifact output at {metadata_path.parent} was initialized with "
            f"world_size={stored_world_size}, but the current run has world_size={world_size}. "
            "Resume with the same number of ranks or use a new output_dir."
        )


def _record_identity(
    record: ShardedArtifactRecord,
    identity_columns: tuple[str, ...],
) -> dict[str, Hashable]:
    """Return identity fields and validate that their values are hashable."""
    identity = {}
    for column in identity_columns:
        value = getattr(record, column)
        if not isinstance(value, Hashable):
            raise TypeError(f"Identity field {column!r} must be hashable.")
        identity[column] = value
    return identity
