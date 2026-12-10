# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for open-loop manifest handling."""

from __future__ import annotations

import pandas as pd
import pytest

from halos_safe.runners.open_loop.manifest import read_manifest, shard_manifest_by_clip


def test_read_manifest_sorts_rows(tmp_path) -> None:
    """Manifest rows are normalized and sorted by clip then timestamp."""
    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame(
        {
            "clip_id": ["clip_b", "clip_a", "clip_a"],
            "eval_timestamp_us": [30, 20, 10],
        }
    ).to_csv(manifest_path, index=False)

    df = read_manifest(manifest_path)

    assert list(df[["clip_id", "eval_timestamp_us"]].itertuples(index=False, name=None)) == [
        ("clip_a", 10),
        ("clip_a", 20),
        ("clip_b", 30),
    ]


def test_read_manifest_rejects_duplicate_eval_rows(tmp_path) -> None:
    """Duplicate ``clip_id`` / ``eval_timestamp_us`` rows fail fast."""
    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame(
        {
            "clip_id": ["clip_a", "clip_a"],
            "eval_timestamp_us": [10, 10],
        }
    ).to_csv(manifest_path, index=False)

    with pytest.raises(ValueError, match="duplicate eval rows"):
        read_manifest(manifest_path)


def test_read_manifest_rejects_empty_clip_ids(tmp_path) -> None:
    """Empty clip ids fail before work is assigned to ranks."""
    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame(
        {
            "clip_id": [""],
            "eval_timestamp_us": [10],
        }
    ).to_csv(manifest_path, index=False)

    with pytest.raises(ValueError, match="null clip_id"):
        read_manifest(manifest_path)


def test_shard_manifest_by_clip_keeps_clip_rows_together() -> None:
    """Clip-group sharding never splits one clip across ranks."""
    df = pd.DataFrame(
        {
            "clip_id": ["big", "big", "big", "small_a", "small_b", "small_c"],
            "eval_timestamp_us": [1, 2, 3, 4, 5, 6],
        }
    )

    shards = [shard_manifest_by_clip(df, rank=rank, world_size=2) for rank in range(2)]

    seen = {}
    for rank, shard in enumerate(shards):
        for clip_id in shard["clip_id"].unique():
            seen[clip_id] = rank
    for clip_id in df["clip_id"].unique():
        ranks_with_clip = [
            rank for rank, shard in enumerate(shards) if clip_id in set(shard["clip_id"])
        ]
        assert ranks_with_clip == [seen[clip_id]]
    assert sum(len(shard) for shard in shards) == len(df)
