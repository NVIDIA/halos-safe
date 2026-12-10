# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for open-loop ADE metric."""

from __future__ import annotations

import math

import pytest
import torch

from halos_safe.evaluators.open_loop.ground_truth import GroundTruthHorizonError
from halos_safe.evaluators.open_loop.metrics.ade import (
    AverageDisplacementError,
    compute_ade_m,
)
from halos_safe.schema.open_loop import OpenLoopTrajectoryRecord


def _record(plan_xyz_rig_m: torch.Tensor) -> OpenLoopTrajectoryRecord:
    """Create a trajectory record for ADE tests."""
    horizon = int(plan_xyz_rig_m.shape[0])
    return OpenLoopTrajectoryRecord(
        clip_id="clip_a",
        eval_timestamp_us=10,
        trajectory_frame_timestamp_us=10,
        timestamps_us=torch.arange(horizon, dtype=torch.int64),
        plan_xyz_rig_m=plan_xyz_rig_m,
        plan_quat_rig_wxyz=torch.ones((horizon, 4), dtype=torch.float32),
    )


def test_ade_uses_xy_displacement_by_default() -> None:
    """ADE defaults to BEV displacement."""
    metric = AverageDisplacementError()
    record = _record(
        torch.tensor(
            [
                [0.0, 0.0, 10.0],
                [3.0, 4.0, 20.0],
            ],
            dtype=torch.float32,
        )
    )
    gt_future_xyz_rig_m = torch.zeros((2, 3), dtype=torch.float32)

    assert compute_ade_m(record, gt_future_xyz_rig_m, use_xy=metric.use_xy) == 2.5


def test_ade_can_use_xyz_displacement() -> None:
    """ADE can include vertical displacement when configured."""
    metric = AverageDisplacementError(use_xy=False)
    record = _record(
        torch.tensor(
            [
                [0.0, 0.0, 4.0],
                [0.0, 3.0, 4.0],
            ],
            dtype=torch.float32,
        )
    )
    gt_future_xyz_rig_m = torch.zeros((2, 3), dtype=torch.float32)

    assert compute_ade_m(record, gt_future_xyz_rig_m, use_xy=metric.use_xy) == 4.5


def test_ade_requires_matching_ground_truth_horizon() -> None:
    """ADE fails when GT and prediction horizons differ."""
    metric = AverageDisplacementError()
    record = _record(torch.zeros((2, 3), dtype=torch.float32))

    with pytest.raises(ValueError, match="horizon must match"):
        compute_ade_m(
            record,
            torch.zeros((1, 3), dtype=torch.float32),
            use_xy=metric.use_xy,
        )


def test_ade_compute_loads_ground_truth() -> None:
    """Metric compute uses the shared ground-truth accessor."""
    metric = AverageDisplacementError()
    record = _record(
        torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [3.0, 4.0, 0.0],
            ],
            dtype=torch.float32,
        )
    )

    class FakeGroundTruth:
        """Fake ground-truth accessor."""

        def future_xyz_rig_m(self, trajectory_record):
            """Return deterministic GT and validate call arguments."""
            assert trajectory_record is record
            return torch.zeros((2, 3), dtype=torch.float32)

    assert metric.compute(record, FakeGroundTruth()) == 2.5


def test_ade_compute_returns_nan_when_ground_truth_horizon_is_incomplete() -> None:
    """ADE preserves metric rows by using NaN when full-horizon GT is unavailable."""
    metric = AverageDisplacementError()
    record = _record(torch.zeros((2, 3), dtype=torch.float32))

    class FakeGroundTruth:
        """Fake ground-truth accessor."""

        def future_xyz_rig_m(self, _trajectory_record):
            """Report that GT does not cover the prediction horizon."""
            raise GroundTruthHorizonError("incomplete horizon")

    assert math.isnan(metric.compute(record, FakeGroundTruth()))
