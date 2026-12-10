# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hindsight collision time for open-loop trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from halos_safe.evaluators.open_loop.ground_truth import (
    GroundTruthFeatureUnavailableError,
    GroundTruthHorizonError,
    ObstacleFutureTrack,
    OpenLoopGroundTruth,
)
from halos_safe.evaluators.open_loop.metrics.box_geometry import (
    oriented_boxes_overlap_xy,
    predicted_ego_boxes,
    yaw_from_rotation,
)
from halos_safe.schema.open_loop import OpenLoopTrajectoryRecord


@dataclass(frozen=True)
class HindsightTTC:
    """Earliest future plan time where predicted ego overlaps a labeled obstacle.

    Obstacles positions are based on their recorded trajectories, hence the term
    hindsight -- we do not make causal predictions on obstacle behavior.
    """

    def compute(
        self,
        trajectory_record: OpenLoopTrajectoryRecord,
        ground_truth: OpenLoopGroundTruth,
    ) -> dict[str, float]:
        """Return TTC and collision kinetic-energy proxy."""
        try:
            obstacle_future_tracks = ground_truth.obstacle_future_tracks(trajectory_record)
            return compute_hindsight_ttc_metrics(
                trajectory_record=trajectory_record,
                obstacle_future_tracks=obstacle_future_tracks,
                vehicle_dimensions=ground_truth.vehicle_dimensions(trajectory_record),
            )
        except (GroundTruthFeatureUnavailableError, GroundTruthHorizonError):
            return {"ttc": float("nan"), "kinetic_energy": float("nan")}


def compute_hindsight_ttc_metrics(
    trajectory_record: OpenLoopTrajectoryRecord,
    obstacle_future_tracks: list[ObstacleFutureTrack],
    vehicle_dimensions: pd.Series,
) -> dict[str, float]:
    """Return hindsight TTC and collision kinetic-energy proxy."""
    trajectory_record.validate()
    future_timestamps_us = (
        trajectory_record.timestamps_us.detach()
        .cpu()
        .numpy()
        .astype(
            np.int64,
            copy=False,
        )
    )
    if not obstacle_future_tracks:
        return {"ttc": float(np.inf), "kinetic_energy": 0.0}

    ego_center_xy_m, ego_yaw_rad, ego_length_width_m = predicted_ego_boxes(
        trajectory_record,
        vehicle_dimensions,
    )
    future_ttc_s = (future_timestamps_us - trajectory_record.trajectory_frame_timestamp_us) * 1e-6
    ego_speed_mps = _speed_mps(ego_center_xy_m, future_timestamps_us)
    ego_volume_m3 = float(
        vehicle_dimensions["length"] * vehicle_dimensions["width"] * vehicle_dimensions["height"]
    )

    hindsight_ttc_s = float(np.inf)
    kinetic_energy = 0.0
    for obstacle_future_track in obstacle_future_tracks:
        track_ttc_s, track_kinetic_energy = _track_hindsight_ttc_metrics(
            obstacle_future_track=obstacle_future_track,
            future_ttc_s=future_ttc_s,
            ego_center_xy_m=ego_center_xy_m,
            ego_yaw_rad=ego_yaw_rad,
            ego_length_width_m=ego_length_width_m,
            ego_speed_mps=ego_speed_mps,
            ego_volume_m3=ego_volume_m3,
        )
        if track_ttc_s < hindsight_ttc_s:
            hindsight_ttc_s = track_ttc_s
            kinetic_energy = track_kinetic_energy
        elif track_ttc_s == hindsight_ttc_s:
            kinetic_energy = max(kinetic_energy, track_kinetic_energy)
    return {"ttc": hindsight_ttc_s, "kinetic_energy": kinetic_energy}


def _track_hindsight_ttc_metrics(
    *,
    obstacle_future_track: ObstacleFutureTrack,
    future_ttc_s: npt.NDArray[np.float64],
    ego_center_xy_m: npt.NDArray[np.float32],
    ego_yaw_rad: npt.NDArray[np.float32],
    ego_length_width_m: npt.NDArray[np.float32],
    ego_speed_mps: npt.NDArray[np.float32],
    ego_volume_m3: float,
) -> tuple[float, float]:
    """Return earliest collision time and kinetic-energy proxy for one obstacle track."""
    obstacle_center_xy_m = obstacle_future_track.tf_rig_obstacle.translation[:, :2].astype(
        np.float32
    )
    obstacle_yaw_rad = yaw_from_rotation(obstacle_future_track.tf_rig_obstacle.rotation).astype(
        np.float32
    )
    obstacle_length_width_m = obstacle_future_track.size_lwh_m[:, :2].astype(np.float32)
    future_indices = obstacle_future_track.future_indices
    collisions = oriented_boxes_overlap_xy(
        ego_center_xy_m=ego_center_xy_m[future_indices],
        ego_yaw_rad=ego_yaw_rad[future_indices],
        ego_length_width_m=ego_length_width_m,
        obstacle_center_xy_m=obstacle_center_xy_m,
        obstacle_yaw_rad=obstacle_yaw_rad,
        obstacle_length_width_m=obstacle_length_width_m,
    )
    if not collisions.any():
        return float(np.inf), 0.0

    collision_index = int(np.flatnonzero(collisions)[0])
    full_collision_index = int(future_indices[collision_index])
    obstacle_speed_mps = _speed_mps(
        obstacle_center_xy_m,
        obstacle_future_track.timestamps_us,
    )
    obstacle_volume_m3 = float(np.prod(obstacle_future_track.size_lwh_m[collision_index]))
    kinetic_energy = (
        ego_volume_m3 * float(ego_speed_mps[full_collision_index]) ** 2
        + obstacle_volume_m3 * float(obstacle_speed_mps[collision_index]) ** 2
    )
    return float(future_ttc_s[full_collision_index]), kinetic_energy


def _speed_mps(
    xy_m: npt.NDArray[np.float32],
    timestamps_us: npt.NDArray[np.int64],
) -> npt.NDArray[np.float32]:
    """Return BEV speed from center positions and timestamps."""
    if xy_m.shape[0] < 2:
        return np.zeros((xy_m.shape[0],), dtype=np.float32)

    timestamps_s = timestamps_us.astype(np.float64) * 1e-6
    velocity_mps = np.empty_like(xy_m, dtype=np.float64)
    velocity_mps[0] = (xy_m[1] - xy_m[0]) / (timestamps_s[1] - timestamps_s[0])
    velocity_mps[-1] = (xy_m[-1] - xy_m[-2]) / (timestamps_s[-1] - timestamps_s[-2])
    if xy_m.shape[0] > 2:
        velocity_mps[1:-1] = (xy_m[2:] - xy_m[:-2]) / (timestamps_s[2:] - timestamps_s[:-2])[
            :, None
        ]
    return np.linalg.norm(velocity_mps, axis=-1).astype(np.float32)
