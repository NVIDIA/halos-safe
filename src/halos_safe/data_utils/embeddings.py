# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Random access helpers for session-backed clip embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass(frozen=True)
class ClipEmbedding:
    """Embedding vector and its clip-relative context interval."""

    clip_id: str
    embedding: np.ndarray
    start_timestamp: int
    end_timestamp: int


class Embeddings:
    """Read clip embeddings from a session-sharded store."""

    def __init__(self, root_dir: str | Path) -> None:
        """Load the clip lookup index and prepare per-shard metadata caches.

        Args:
            root_dir: Embedding store containing ``clip_index.parquet`` and
                ``embedding_shards/``.
        """
        self.root_dir = Path(root_dir)
        self.clip_index = pd.read_parquet(self.root_dir / "clip_index.parquet").set_index("clip_id")
        self._parquet_files: dict[Path, pq.ParquetFile] = {}
        self._row_group_bounds: dict[Path, list[tuple[int, int]]] = {}

    def get_embedding(
        self,
        clip_id: str,
        timestamp_us: int,
        max_offset_us: int | None = None,
        strategy: Literal["nearest", "nearest_historical"] = "nearest",
    ) -> ClipEmbedding | None:
        """Return the closest embedding for a clip-relative timestamp.

        Args:
            clip_id: Clip id from the store's authoritative interval mapping.
            timestamp_us: Requested timestamp in microseconds relative to clip start.
            max_offset_us: Maximum allowed absolute difference between ``timestamp_us`` and
                the matched embedding end timestamp. ``None`` allows any offset.
            strategy: ``nearest`` considers all embeddings. ``nearest_historical`` only
                considers embeddings whose context ends at or before ``timestamp_us``.

        Returns:
            The matched embedding and its clip-relative context interval, or ``None`` when the
            clip has no embeddings or the closest match exceeds ``max_offset_us``.
        """
        if clip_id not in self.clip_index.index:
            return None

        clip_row = self.clip_index.loc[clip_id]
        if not bool(clip_row["has_embeddings"]):
            return None

        table = self._read_clip_table(clip_row)
        clip_start_timestamp = int(clip_row["start_timestamp"])
        target_timestamp = clip_start_timestamp + int(timestamp_us)
        end_timestamps = np.asarray(table["end_timestamp"].to_pylist(), dtype=np.int64)
        if strategy == "nearest":
            embedding_index = int(np.argmin(np.abs(end_timestamps - target_timestamp)))
        elif strategy == "nearest_historical":
            candidate_indexes = np.flatnonzero(end_timestamps <= target_timestamp)
            if len(candidate_indexes) == 0:
                return None
            embedding_index = int(candidate_indexes[-1])
        else:
            raise ValueError(f"Unknown embedding lookup strategy: {strategy}.")

        offset_us = abs(int(end_timestamps[embedding_index]) - target_timestamp)
        if max_offset_us is not None and offset_us > max_offset_us:
            return None

        return ClipEmbedding(
            clip_id=clip_id,
            embedding=np.asarray(table["embedding"][embedding_index].as_py(), dtype=np.float32),
            start_timestamp=(
                int(table["start_timestamp"][embedding_index].as_py()) - clip_start_timestamp
            ),
            end_timestamp=int(end_timestamps[embedding_index]) - clip_start_timestamp,
        )

    def close(self) -> None:
        """Close cached Parquet handles and release their row-group metadata."""
        for file in self._parquet_files.values():
            file.close()
        self._parquet_files.clear()
        self._row_group_bounds.clear()

    def _read_clip_table(self, clip_row: pd.Series) -> pa.Table:
        """Read the row range for one clip from its session shard."""
        shard_path = self.root_dir / str(clip_row["shard_path"])
        parquet_file, row_group_bounds = self._shard_metadata(shard_path)
        row_start = int(clip_row["row_start"])
        row_end = int(clip_row["row_end"])
        row_groups = [
            row_group
            for row_group, (group_start, group_end) in enumerate(row_group_bounds)
            if group_start < row_end and group_end > row_start
        ]
        table = parquet_file.read_row_groups(
            row_groups,
            columns=["start_timestamp", "end_timestamp", "embedding"],
        )
        return table.slice(row_start - row_group_bounds[row_groups[0]][0], row_end - row_start)

    def _shard_metadata(self, shard_path: Path) -> tuple[pq.ParquetFile, list[tuple[int, int]]]:
        """Return the opened parquet shard and cached row-group row ranges."""
        if shard_path not in self._parquet_files:
            parquet_file = pq.ParquetFile(shard_path)
            row_group_bounds = []
            row_start = 0
            for row_group in range(parquet_file.num_row_groups):
                row_end = row_start + parquet_file.metadata.row_group(row_group).num_rows
                row_group_bounds.append((row_start, row_end))
                row_start = row_end
            self._parquet_files[shard_path] = parquet_file
            self._row_group_bounds[shard_path] = row_group_bounds

        return self._parquet_files[shard_path], self._row_group_bounds[shard_path]
