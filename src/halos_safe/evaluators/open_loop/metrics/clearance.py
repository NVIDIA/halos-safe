# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimum obstacle clearance at multiple horizons of an open-loop plan."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from halos_safe.evaluators.open_loop.ground_truth import (
    GroundTruthFeatureUnavailableError,
    GroundTruthHorizonError,
    OpenLoopGroundTruth,
)
from halos_safe.evaluators.open_loop.metrics.box_geometry import (
    box_corners_distance_m,
    box_corners_xy,
    predicted_ego_boxes,
    yaw_from_rotation,
)
from halos_safe.schema.open_loop import OpenLoopTrajectoryRecord


@dataclass(frozen=True)
class MinimumClearance:
    """Minimum BEV footprint gaps in meters over the configured plan prefixes.

    Interpolate recorded obstacle motion once for the longest covered horizon, batch
    matching obstacle/waypoint pairs, and reduce cumulative minima for every horizon.
    Contact and overlap give zero; unavailable horizons give NaN; empty space gives inf.
    """

    horizons_s: list[float]

    def __post_init__(self) -> None:
        """Require distinct positive finite horizons with distinct output names."""
        if not self.horizons_s or any(
            not np.isfinite(horizon) or horizon <= 0 or round(horizon * 1e6) <= 0
            for horizon in self.horizons_s
        ):
            raise ValueError("Clearance horizons must be positive and finite")
        names = [f"{horizon:g}s".replace(".", "_") for horizon in self.horizons_s]
        if len(set(names)) != len(names):
            raise ValueError("Clearance horizons must have distinct output names")

    def compute(
        self,
        trajectory_record: OpenLoopTrajectoryRecord,
        ground_truth: OpenLoopGroundTruth,
    ) -> dict[str, float]:
        """Measure sampled footprint clearance over each configured plan prefix.

        Args:
            trajectory_record: Selected plan with absolute waypoint times and rig-frame poses.
            ground_truth: Recorded obstacle tracks and ego vehicle dimensions for the clip.

        Returns:
            Horizon names (for example, ``1s`` and ``6_4s``) mapped to minimum gaps in meters.
            Unavailable prefixes are NaN; covered prefixes without obstacles are positive infinity.
        """
        names = [f"{horizon:g}s".replace(".", "_") for horizon in self.horizons_s]
        values = dict.fromkeys(names, float("nan"))
        trajectory_record.validate()
        times = trajectory_record.timestamps_us.detach().cpu().numpy()
        if not len(times):
            return values
        if (
            np.any(times[1:] <= times[:-1])
            or times[0] < trajectory_record.trajectory_frame_timestamp_us
        ):
            raise ValueError("Plan waypoint timestamps must increase from the planning origin")

        # Missing long futures must preserve shorter horizons that can still be scored.
        for horizon in sorted(self.horizons_s, reverse=True):
            covered_end_us = trajectory_record.trajectory_frame_timestamp_us + round(horizon * 1e6)
            count = int(np.searchsorted(times, covered_end_us, side="right"))
            if not count or times[-1] < covered_end_us:
                continue
            prefix = replace(
                trajectory_record,
                timestamps_us=trajectory_record.timestamps_us[:count],
                plan_xyz_rig_m=trajectory_record.plan_xyz_rig_m[:count],
                plan_quat_rig_wxyz=trajectory_record.plan_quat_rig_wxyz[:count],
            )
            try:
                tracks = ground_truth.obstacle_future_tracks(prefix)
                if tracks:
                    centers, yaws, dimensions = predicted_ego_boxes(
                        prefix, ground_truth.vehicle_dimensions(prefix)
                    )
            except GroundTruthFeatureUnavailableError:
                return values
            except GroundTruthHorizonError:
                continue
            break
        else:
            return values

        per_time = torch.full((count,), float("inf"), dtype=torch.float32)
        if tracks:
            ego_corners = box_corners_xy(centers, yaws, dimensions)
            indices = torch.from_numpy(np.concatenate([track.future_indices for track in tracks]))
            obstacle_corners = box_corners_xy(
                np.concatenate(
                    [track.tf_rig_obstacle.translation[:, :2] for track in tracks]
                ).astype(np.float32),
                np.concatenate(
                    [yaw_from_rotation(track.tf_rig_obstacle.rotation) for track in tracks]
                ),
                np.concatenate([track.size_lwh_m[:, :2] for track in tracks]),
            )
            distances = box_corners_distance_m(ego_corners[indices], obstacle_corners)
            per_time.scatter_reduce_(0, indices, distances, reduce="amin", include_self=True)

        cumulative = torch.cummin(per_time, dim=0).values.numpy()
        for name, horizon in zip(names, self.horizons_s):
            end_us = trajectory_record.trajectory_frame_timestamp_us + round(horizon * 1e6)
            count = int(np.searchsorted(times[: len(cumulative)], end_us, side="right"))
            if count and end_us <= covered_end_us:
                values[name] = float(cumulative[count - 1])
        return values
