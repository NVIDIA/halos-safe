# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read open-loop manifests and shard rows by clip."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


def read_manifest(path: str | Path) -> pd.DataFrame:
    """Read and validate an open-loop manifest CSV.

    Args:
        path: CSV with ``clip_id`` and ``eval_timestamp_us`` columns.

    Returns:
        A dataframe sorted by ``clip_id`` then ``eval_timestamp_us``.
    """
    df = pd.read_csv(path, dtype={"clip_id": str})
    missing = {"clip_id", "eval_timestamp_us"} - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}.")
    if df["clip_id"].isna().any():
        raise ValueError("Manifest contains null clip_id values.")
    if df["eval_timestamp_us"].isna().any():
        raise ValueError("Manifest contains null eval_timestamp_us values.")

    df = df.copy()
    df["clip_id"] = df["clip_id"].astype(str)
    df["eval_timestamp_us"] = df["eval_timestamp_us"].astype("int64")
    if (df["clip_id"].str.len() == 0).any():
        raise ValueError("Manifest contains empty clip_id values.")
    duplicates = df.duplicated(["clip_id", "eval_timestamp_us"], keep=False)
    if duplicates.any():
        duplicated_rows = df.loc[duplicates, ["clip_id", "eval_timestamp_us"]]
        raise ValueError(
            "Manifest contains duplicate eval rows: "
            f"{duplicated_rows.head(10).to_dict(orient='records')}."
        )
    return df.sort_values(["clip_id", "eval_timestamp_us"]).reset_index(drop=True)


def shard_manifest_by_clip(df: pd.DataFrame, rank: int, world_size: int) -> pd.DataFrame:
    """Assign whole clips to one rank using deterministic greedy balancing.

    Groups are sorted by descending number of rows and then by a stable hash of
    ``clip_id``. Each group is assigned to the least-loaded rank at that point.
    """
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}.")
    if df.empty:
        return df.copy()

    groups = []
    for clip_id, clip_df in df.groupby("clip_id", sort=False):
        hash_int = int(hashlib.sha256(str(clip_id).encode("utf-8")).hexdigest(), 16)
        groups.append((str(clip_id), len(clip_df), hash_int))
    groups.sort(key=lambda item: (-item[1], item[2]))

    rank_loads = [0 for _ in range(world_size)]
    rank_clips: list[list[str]] = [[] for _ in range(world_size)]
    for clip_id, cost, _hash_int in groups:
        target_rank = min(range(world_size), key=lambda idx: (rank_loads[idx], idx))
        rank_clips[target_rank].append(clip_id)
        rank_loads[target_rank] += cost

    assigned = set(rank_clips[rank])
    return df[df["clip_id"].isin(assigned)].reset_index(drop=True)
