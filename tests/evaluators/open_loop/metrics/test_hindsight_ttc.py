# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for open-loop hindsight TTC metric."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import scipy.spatial.transform as spt
import torch

from halos_safe.evaluators.open_loop.ground_truth import (
    GroundTruthFeatureUnavailableError,
    GroundTruthHorizonError,
    ObstacleFutureTrack,
)
from halos_safe.evaluators.open_loop.metrics.hindsight_ttc import (
    HindsightTTC,
    compute_hindsight_ttc_metrics,
)
from halos_safe.schema.open_loop import OpenLoopTrajectoryRecord


class _FakeGroundTruth:
    """Fake ground-truth accessor."""

    def __init__(
        self,
        obstacle_future_tracks: list[ObstacleFutureTrack] | None = None,
        error: Exception | None = None,
    ) -> None:
        """Store the fake obstacle result."""
        self._obstacle_future_tracks = obstacle_future_tracks or []
        self._error = error

    def obstacle_future_tracks(
        self,
        trajectory_record: OpenLoopTrajectoryRecord,
    ) -> list[ObstacleFutureTrack]:
        """Return deterministic obstacle tracks."""
        assert trajectory_record.clip_id == "clip_a"
        if self._error is not None:
            raise self._error
        return self._obstacle_future_tracks

    def vehicle_dimensions(self, trajectory_record: OpenLoopTrajectoryRecord) -> pd.Series:
        """Return deterministic ego dimensions."""
        assert trajectory_record.clip_id == "clip_a"
        return _vehicle_dimensions()


def _record() -> OpenLoopTrajectoryRecord:
    """Create a stationary two-step ego trajectory."""
    return OpenLoopTrajectoryRecord(
        clip_id="clip_a",
        eval_timestamp_us=0,
        trajectory_frame_timestamp_us=0,
        timestamps_us=torch.tensor([1_000_000, 2_000_000], dtype=torch.int64),
        plan_xyz_rig_m=torch.zeros((2, 3), dtype=torch.float32),
        plan_quat_rig_wxyz=torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        ),
    )


def _vehicle_dimensions() -> pd.Series:
    """Return ego dimensions with the plan origin at the box center."""
    return pd.Series(
        {
            "length": 4.0,
            "width": 2.0,
            "height": 1.5,
            "rear_axle_to_bbox_center": 0.0,
        }
    )


def _obstacle_future_track(center_x: list[float], track_id: str = "obstacle_a"):
    """Create one two-timestep obstacle future track."""
    return ObstacleFutureTrack(
        track_id=track_id,
        future_indices=np.arange(len(center_x), dtype=np.int64),
        timestamps_us=np.array([1_000_000, 2_000_000], dtype=np.int64),
        tf_rig_obstacle=spt.RigidTransform.from_components(
            rotation=spt.Rotation.identity(len(center_x)),
            translation=np.stack(
                [
                    np.array(center_x, dtype=np.float32),
                    np.zeros(len(center_x), dtype=np.float32),
                    np.zeros(len(center_x), dtype=np.float32),
                ],
                axis=-1,
            ),
        ),
        size_lwh_m=np.repeat(
            np.array([[4.0, 2.0, 1.5]], dtype=np.float32),
            len(center_x),
            axis=0,
        ),
    )


def test_hindsight_ttc_returns_first_collision_time() -> None:
    """TTC is the first future timestamp where ego and an obstacle overlap."""
    metrics = compute_hindsight_ttc_metrics(
        trajectory_record=_record(),
        obstacle_future_tracks=[_obstacle_future_track([8.0, 0.0])],
        vehicle_dimensions=_vehicle_dimensions(),
    )

    assert metrics == {"ttc": 2.0, "kinetic_energy": 768.0}


def test_hindsight_ttc_returns_inf_without_collision() -> None:
    """No collision is represented as positive infinity."""
    metrics = compute_hindsight_ttc_metrics(
        trajectory_record=_record(),
        obstacle_future_tracks=[_obstacle_future_track([8.0, 8.0])],
        vehicle_dimensions=_vehicle_dimensions(),
    )

    assert math.isinf(metrics["ttc"])
    assert metrics["kinetic_energy"] == 0.0


def test_hindsight_ttc_returns_earliest_collision_across_tracks() -> None:
    """TTC is independent of obstacle group iteration order."""
    metrics = compute_hindsight_ttc_metrics(
        trajectory_record=_record(),
        obstacle_future_tracks=[
            _obstacle_future_track([8.0, 0.0], track_id="a_late_collision"),
            _obstacle_future_track([0.0, 8.0], track_id="z_early_collision"),
        ],
        vehicle_dimensions=_vehicle_dimensions(),
    )

    assert metrics == {"ttc": 1.0, "kinetic_energy": 768.0}


def test_hindsight_ttc_compute_loads_ground_truth_features() -> None:
    """Metric compute uses cached GT access for obstacles and vehicle dimensions."""
    metric = HindsightTTC()

    assert metric.compute(
        _record(),
        _FakeGroundTruth([_obstacle_future_track([8.0, 0.0])]),
    ) == {
        "ttc": 2.0,
        "kinetic_energy": 768.0,
    }


def test_hindsight_ttc_compute_returns_nan_when_obstacles_are_missing() -> None:
    """Missing obstacle labels make hindsight TTC unknown."""
    metrics = HindsightTTC().compute(
        _record(),
        _FakeGroundTruth(error=GroundTruthFeatureUnavailableError("missing")),
    )
    assert math.isnan(metrics["ttc"])
    assert math.isnan(metrics["kinetic_energy"])


def test_hindsight_ttc_compute_returns_nan_when_egomotion_horizon_is_incomplete() -> None:
    """Rows outside egomotion coverage preserve metric output with NaN."""
    record = _record()
    record = OpenLoopTrajectoryRecord(
        clip_id=record.clip_id,
        eval_timestamp_us=record.eval_timestamp_us,
        trajectory_frame_timestamp_us=record.eval_timestamp_us,
        timestamps_us=torch.tensor([1_000_000, 3_000_000], dtype=torch.int64),
        plan_xyz_rig_m=record.plan_xyz_rig_m,
        plan_quat_rig_wxyz=record.plan_quat_rig_wxyz,
    )

    metrics = HindsightTTC().compute(
        record,
        _FakeGroundTruth(error=GroundTruthHorizonError("incomplete")),
    )
    assert math.isnan(metrics["ttc"])
    assert math.isnan(metrics["kinetic_energy"])


def test_hindsight_ttc_uses_planning_origin_when_manifest_time_differs():
    """Collision horizon is measured from the declared plan origin."""
    record = _record()
    obstacle_tracks = [_obstacle_future_track([0.0, 0.0])]
    original = compute_hindsight_ttc_metrics(record, obstacle_tracks, _vehicle_dimensions())
    delayed = compute_hindsight_ttc_metrics(
        replace(record, eval_timestamp_us=25000), obstacle_tracks, _vehicle_dimensions()
    )
    assert original == delayed
    assert delayed["ttc"] == 1.0
