# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Causal constant-velocity TTC for fixed-heading actor boxes."""

from dataclasses import dataclass

import numpy as np

from halos_safe.evaluators.closed_loop.asl import ClosedLoopLog
from halos_safe.evaluators.closed_loop.metrics.base import ClosedLoopMetricResult


def swept_box_ttc(
    ego_xy: np.ndarray,
    ego_velocity: np.ndarray,
    ego_yaw: float,
    ego_size: np.ndarray,
    actor_xy: np.ndarray,
    actor_velocity: np.ndarray,
    actor_yaw: float,
    actor_size: np.ndarray,
    horizon_s: float,
) -> float:
    """Return earliest overlap of translating 2D oriented rectangles, including touching.

    Centers and sizes are meters, velocities m/s, and headings radians. Heading and size
    stay fixed. Intersect the four separating-axis time intervals with [0, horizon_s].
    Unknown velocities yield NaN unless the boxes already overlap.
    """
    headings = np.array([ego_yaw, ego_yaw + np.pi / 2, actor_yaw, actor_yaw + np.pi / 2])
    axes = np.column_stack([np.cos(headings), np.sin(headings)])
    radii = np.abs(axes @ axes[:2].T) @ (ego_size / 2)
    radii += np.abs(axes @ axes[2:].T) @ (actor_size / 2)
    # Roundoff in perpendicular axes must not turn grazing contact into a miss.
    radii += 1e-9
    distances = axes @ (actor_xy - ego_xy)
    if np.all(np.abs(distances) <= radii):
        return 0.0
    speeds = axes @ (actor_velocity - ego_velocity)
    if not np.isfinite(speeds).all():
        return float("nan")
    moving = np.abs(speeds) > 1e-12
    if np.any(~moving & (np.abs(distances) > radii)):
        return float("inf")
    first = (-radii[moving] - distances[moving]) / speeds[moving]
    last = (radii[moving] - distances[moving]) / speeds[moving]
    enter = max(0.0, float(np.minimum(first, last).max(initial=-np.inf)))
    leave = min(horizon_s, float(np.maximum(first, last).min(initial=np.inf)))
    return enter if enter <= leave else float("inf")


@dataclass(frozen=True)
class ConstantVelocityTTC:
    """Predict box contact using backward-difference velocities and constant XY motion.

    Score states strictly after logged GT warmup. Currently separated height intervals
    cannot collide; height and headings stay fixed. Missing or stale motion invalidates
    a minimum unless a current overlap proves TTC zero. Inf means no contact within horizon.
    """

    horizon_s: float = 10.0
    max_history_gap_s: float = 0.5

    def __post_init__(self) -> None:
        """Require finite, positive prediction and history horizons."""
        if not np.isfinite(self.horizon_s) or self.horizon_s <= 0:
            raise ValueError("horizon_s must be finite and positive")
        if not np.isfinite(self.max_history_gap_s) or self.max_history_gap_s <= 0:
            raise ValueError("max_history_gap_s must be finite and positive")

    def compute(self, log: ClosedLoopLog) -> ClosedLoopMetricResult:
        """Return minimum TTC per controlled state, responsible actors, and valid coverage."""
        velocities = np.full_like(log.positions_m[:, :, :2], np.nan, dtype=np.float64)
        dt_s = np.diff(log.timestamps_us) * 1e-6
        history_valid = (
            log.present[1:]
            & log.present[:-1]
            & ((dt_s > 0) & (dt_s <= self.max_history_gap_s))[:, None]
        )
        differences = np.diff(log.positions_m[:, :, :2], axis=0) / dt_s[:, None, None]
        velocities[1:] = np.where(history_valid[:, :, None], differences, np.nan)
        scored = np.flatnonzero(log.timestamps_us > log.takeover_timestamp_us)
        values = np.full(len(scored), np.nan)
        actor_ids = [""] * len(scored)
        ego = log.actor_ids.index("EGO")
        for output_index, timestep in enumerate(scored):
            if not log.present[timestep, ego]:
                continue
            minimum = float("inf")
            unknown = False
            for actor in np.flatnonzero(log.present[timestep]):
                if actor == ego:
                    continue
                if (
                    abs(log.positions_m[timestep, actor, 2] - log.positions_m[timestep, ego, 2])
                    > (log.dimensions_m[actor, 2] + log.dimensions_m[ego, 2]) / 2
                ):
                    continue
                ttc = swept_box_ttc(
                    log.positions_m[timestep, ego, :2],
                    velocities[timestep, ego],
                    log.yaw_rad[timestep, ego],
                    log.dimensions_m[ego, :2],
                    log.positions_m[timestep, actor, :2],
                    velocities[timestep, actor],
                    log.yaw_rad[timestep, actor],
                    log.dimensions_m[actor, :2],
                    self.horizon_s,
                )
                unknown |= np.isnan(ttc)
                if ttc < minimum:
                    minimum = ttc
                    actor_ids[output_index] = log.actor_ids[actor]
            if not unknown or minimum == 0:
                values[output_index] = minimum
            else:
                actor_ids[output_index] = ""
        valid = ~np.isnan(values)
        return ClosedLoopMetricResult(
            timestamps_us=log.timestamps_us[scored],
            values={"ttc_s": values},
            valid=valid,
            summaries={
                "min_ttc_s": float(values[valid].min()) if valid.any() else float("nan"),
                "valid_fraction": float(valid.mean()) if len(valid) else 0.0,
            },
            summary_valid={"min_ttc_s": bool(valid.any()), "valid_fraction": True},
            extras={"actor_ids": actor_ids},
        )
