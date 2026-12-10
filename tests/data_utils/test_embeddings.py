# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for session-backed embedding lookup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halos_safe.data_utils.embeddings import Embeddings


@pytest.fixture
def embedding_store(tmp_path: Path) -> Embeddings:
    """Write clip mappings and a shard split across row groups."""
    root_dir = tmp_path / "embedding_store"
    shards_dir = root_dir / "embedding_shards"
    shards_dir.mkdir(parents=True)

    pq.write_table(
        pa.table(
            {
                "session_id": ["session-a", "session-a"],
                "start_timestamp": [105, 115],
                "end_timestamp": [110, 120],
                "embedding": [[1.0, 2.0], [3.0, 4.0]],
            },
            schema=pa.schema(
                [
                    ("session_id", pa.large_string()),
                    ("start_timestamp", pa.int64()),
                    ("end_timestamp", pa.int64()),
                    ("embedding", pa.list_(pa.float32(), 2)),
                ]
            ),
        ),
        shards_dir / "session_shard=se.parquet",
        row_group_size=1,
    )
    pd.DataFrame(
        [
            {
                "clip_id": "clip-a",
                "session_id": "session-a",
                "start_timestamp": 100,
                "end_timestamp": 130,
                "shard_path": "embedding_shards/session_shard=se.parquet",
                "row_start": 0,
                "row_end": 2,
                "num_embeddings": 2,
                "has_embeddings": True,
            },
            {
                "clip_id": "clip-alias",
                "session_id": "session-a",
                "start_timestamp": 100,
                "end_timestamp": 130,
                "shard_path": "embedding_shards/session_shard=se.parquet",
                "row_start": 0,
                "row_end": 2,
                "num_embeddings": 2,
                "has_embeddings": True,
            },
            {
                "clip_id": "clip-empty",
                "session_id": "session-empty",
                "start_timestamp": 100,
                "end_timestamp": 130,
                "shard_path": "embedding_shards/session_shard=se.parquet",
                "row_start": None,
                "row_end": None,
                "num_embeddings": 0,
                "has_embeddings": False,
            },
        ]
    ).to_parquet(root_dir / "clip_index.parquet", index=False)

    return Embeddings(root_dir)


def test_embeddings_lookup_returns_clip_relative_context(embedding_store: Embeddings) -> None:
    """Embedding lookup returns nearest and historical matches with context timestamps."""
    embeddings = embedding_store

    nearest = embeddings.get_embedding("clip-a", 16)
    assert nearest is not None
    assert nearest.clip_id == "clip-a"
    np.testing.assert_array_equal(nearest.embedding, np.array([3.0, 4.0], dtype=np.float32))
    assert nearest.start_timestamp == 15
    assert nearest.end_timestamp == 20

    historical = embeddings.get_embedding("clip-a", 16, strategy="nearest_historical")
    assert historical is not None
    assert historical.clip_id == "clip-a"
    np.testing.assert_array_equal(historical.embedding, np.array([1.0, 2.0], dtype=np.float32))
    assert historical.start_timestamp == 5
    assert historical.end_timestamp == 10

    alias = embeddings.get_embedding("clip-alias", 16)
    assert alias is not None
    np.testing.assert_array_equal(alias.embedding, nearest.embedding)

    assert (
        embeddings.get_embedding("clip-a", 16, max_offset_us=5, strategy="nearest_historical")
        is None
    )
    assert embeddings.get_embedding("clip-a", 4, strategy="nearest_historical") is None
    assert embeddings.get_embedding("clip-empty", 10) is None
    assert embeddings.get_embedding("missing-clip", 10) is None


@pytest.mark.parametrize("strategy", ["nearest", "nearest_historical"])
def test_lookup_accepts_exact_match_and_inclusive_offset(
    embedding_store: Embeddings, strategy: str
) -> None:
    """Exact matches and matches at the maximum allowed offset are included."""
    exact = embedding_store.get_embedding("clip-a", 20, max_offset_us=0, strategy=strategy)
    assert exact is not None
    assert exact.end_timestamp == 20
    offset = embedding_store.get_embedding("clip-a", 22, max_offset_us=2, strategy=strategy)
    assert offset is not None
    assert offset.end_timestamp == 20
    assert embedding_store.get_embedding("clip-a", 22, max_offset_us=1, strategy=strategy) is None


def test_lookup_rejects_invalid_strategy(embedding_store: Embeddings) -> None:
    """An unsupported lookup strategy raises instead of selecting an embedding."""
    with pytest.raises(ValueError, match="Unknown embedding lookup strategy"):
        embedding_store.get_embedding("clip-a", 16, strategy="invalid")


def test_lookup_fails_when_shard_is_missing(embedding_store: Embeddings) -> None:
    """A broken store raises instead of treating its missing shard as an empty clip."""
    (embedding_store.root_dir / "embedding_shards/session_shard=se.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        embedding_store.get_embedding("clip-a", 16)


def test_close_releases_shards_and_allows_reopening(embedding_store: Embeddings) -> None:
    """Closing releases opened files while subsequent lookup can reopen the store."""
    before = embedding_store.get_embedding("clip-a", 20)
    handles = list(embedding_store._parquet_files.values())
    assert handles and all(not handle.closed for handle in handles)
    embedding_store.close()
    assert all(handle.closed for handle in handles)
    embedding_store.close()
    after = embedding_store.get_embedding("clip-a", 20)
    assert after is not None and before is not None
    np.testing.assert_array_equal(after.embedding, before.embedding)
    embedding_store.close()
