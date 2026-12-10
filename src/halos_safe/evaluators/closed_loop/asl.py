# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load logged actor box poses without retaining camera or model payloads."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class ClosedLoopLog:
    """One rollout's box-center states in the simulator world frame.

    Arrays use timestamps ``[T]``, positions ``[T, N, 3]``, yaw ``[T, N]``,
    box dimensions ``[N, 3]`` (length, width, height), and presence ``[T, N]``.
    Missing states are NaN. Warmup states remain available for causal velocity estimates.
    """

    scene_key: str
    clip_id: str
    usdz_uuid: str
    recording_start_timestamp_us: int
    recording_end_timestamp_us: int
    rollout_id: str
    takeover_timestamp_us: int
    control_timestep_us: int
    timestamps_us: np.ndarray
    actor_ids: tuple[str, ...]
    positions_m: np.ndarray
    yaw_rad: np.ndarray
    dimensions_m: np.ndarray
    present: np.ndarray


def recording_bounds(usdz_path: Path, clip_id: str) -> tuple[int, int]:
    """Read original recording bounds from the ASL-pinned USDZ and verify its identity.

    Args:
        usdz_path: Asset named after the UUID recorded in the ASL.
        clip_id: Original recording clip ID, without the ``clipgt-`` prefix.

    Returns:
        Recording start and end in absolute microseconds.
    """
    with zipfile.ZipFile(usdz_path) as archive:
        asset_metadata = yaml.safe_load(archive.read("metadata.yaml"))
        clip = pd.read_parquet(io.BytesIO(archive.read("clipgt/clip.parquet")))
    if asset_metadata["uuid"] != usdz_path.stem:
        raise ValueError(f"USDZ UUID disagrees with ASL source: {usdz_path}")
    if len(clip) != 1 or clip["key"].iloc[0]["clip_id"] != clip_id:
        raise ValueError(f"USDZ recording clip disagrees with ASL source: {usdz_path}")
    time_range = clip["key"].iloc[0]["time_range"]
    recording_start = int(time_range["start_micros"])
    recording_end = int(time_range["end_micros"])
    if recording_end <= recording_start:
        raise ValueError(f"USDZ recording bounds must be non-empty: {usdz_path}")
    return recording_start, recording_end


async def load_asl(path: str | Path, usdz_dir: str | Path) -> ClosedLoopLog:
    """Read a complete ASL stream, rejecting malformed or conflicting actor states.

    Args:
        path: Length-delimited AlpaSim protobuf log. No images are decoded.
        usdz_dir: Directory containing the ASL-pinned ``<usdz_uuid>.usdz`` assets.

    Returns:
        Box-center poses, asset identity, original recording bounds, and handover clock.
    """
    from alpasim_utils.logs import async_read_pb_log
    from alpasim_utils.types import scene_from_proto

    metadata = None
    frames: dict[int, dict[str, np.ndarray]] = {}
    async for message in async_read_pb_log(str(path), raise_on_malformed=True):
        kind = message.WhichOneof("log_entry")
        if kind == "rollout_metadata":
            if metadata is not None:
                raise ValueError(f"Repeated rollout metadata in {path}")
            metadata = message.rollout_metadata
        elif kind == "actor_poses":
            frame = frames.setdefault(int(message.actor_poses.timestamp_us), {})
            for actor in message.actor_poses.actor_poses:
                p, q = actor.actor_pose.vec, actor.actor_pose.quat
                quat = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
                norm = np.linalg.norm(quat)
                if not np.isfinite(norm) or norm == 0:
                    raise ValueError(f"Invalid actor quaternion in {path}")
                x, y, z, w = quat / norm
                yaw = np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
                state = np.array([p.x, p.y, p.z, yaw], dtype=np.float64)
                if not np.isfinite(state).all():
                    raise ValueError(f"Non-finite actor pose in {path}")
                if actor.actor_id in frame and not np.array_equal(frame[actor.actor_id], state):
                    raise ValueError(f"Conflicting actor poses at one timestamp in {path}")
                frame[actor.actor_id] = state

    if metadata is None or not frames:
        raise ValueError(f"Missing rollout metadata or actor poses in {path}")
    session = metadata.session_metadata
    if not session.session_uuid or session.control_timestep_us <= 0:
        raise ValueError(f"Missing session identity or control timestep in {path}")
    if session.render_start_timestamp_us < session.start_timestamp_us:
        raise ValueError(f"Render anchor precedes context origin in {path}")
    scene = scene_from_proto(session.scene)
    source = session.scene.source.clip
    clip_id = scene.source.source_id.removeprefix("clipgt-")
    recording_start, recording_end = recording_bounds(
        Path(usdz_dir) / f"{source.usdz_uuid}.usdz", clip_id
    )
    dimensions = {}
    for actor in metadata.actor_definitions.actor_aabb:
        box = actor.aabb
        size = np.array([box.size_x, box.size_y, box.size_z], dtype=np.float64)
        if not np.isfinite(size).all() or np.any(size <= 0) or actor.actor_id in dimensions:
            raise ValueError(f"Invalid or repeated actor dimensions in {path}")
        dimensions[actor.actor_id] = size
    if "EGO" not in dimensions:
        raise ValueError(f"Missing EGO bounding box in {path}")
    actor_ids = ("EGO", *sorted(set(dimensions) - {"EGO"}))
    actor_indices = {name: index for index, name in enumerate(actor_ids)}
    timestamps = np.array(sorted(frames), dtype=np.int64)
    positions = np.full((len(timestamps), len(actor_ids), 3), np.nan)
    yaws = np.full((len(timestamps), len(actor_ids)), np.nan)
    present = np.zeros((len(timestamps), len(actor_ids)), dtype=bool)
    for timestep, timestamp in enumerate(timestamps):
        for actor_id, state in frames[int(timestamp)].items():
            if actor_id not in actor_indices:
                raise ValueError(f"Actor {actor_id} has no bounding box in {path}")
            index = actor_indices[actor_id]
            positions[timestep, index] = state[:3]
            yaws[timestep, index] = state[3]
            present[timestep, index] = True
    return ClosedLoopLog(
        scene_key=scene.scene_key,
        clip_id=clip_id,
        usdz_uuid=source.usdz_uuid,
        recording_start_timestamp_us=recording_start,
        recording_end_timestamp_us=recording_end,
        rollout_id=session.session_uuid,
        takeover_timestamp_us=int(session.render_start_timestamp_us + metadata.force_gt_duration),
        control_timestep_us=int(session.control_timestep_us),
        timestamps_us=timestamps,
        actor_ids=actor_ids,
        positions_m=positions,
        yaw_rad=yaws,
        dimensions_m=np.stack([dimensions[name] for name in actor_ids]),
        present=present,
    )
