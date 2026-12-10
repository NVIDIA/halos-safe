# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Average displacement error for open-loop trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from halos_safe.evaluators.open_loop.ground_truth import (
    GroundTruthHorizonError,
    OpenLoopGroundTruth,
)
from halos_safe.schema.open_loop import OpenLoopTrajectoryRecord


@dataclass(frozen=True)
class AverageDisplacementError:
    """Mean Euclidean displacement between predicted and ground-truth positions."""

    use_xy: bool = True

    def compute(
        self,
        trajectory_record: OpenLoopTrajectoryRecord,
        ground_truth: OpenLoopGroundTruth,
    ) -> float:
        """Return ADE in meters for one open-loop trajectory."""
        try:
            gt_future_xyz_rig_m = ground_truth.future_xyz_rig_m(trajectory_record)
        except GroundTruthHorizonError:
            return float("nan")
        return compute_ade_m(
            trajectory_record,
            gt_future_xyz_rig_m=gt_future_xyz_rig_m,
            use_xy=self.use_xy,
        )


def compute_ade_m(
    trajectory_record: OpenLoopTrajectoryRecord,
    gt_future_xyz_rig_m: torch.Tensor,
    use_xy: bool,
) -> float:
    """Return ADE in meters from a predicted trajectory and GT future tensor."""
    predicted_xyz_rig_m = trajectory_record.plan_xyz_rig_m.to(
        device=gt_future_xyz_rig_m.device,
        dtype=gt_future_xyz_rig_m.dtype,
    )
    if predicted_xyz_rig_m.shape != gt_future_xyz_rig_m.shape:
        raise ValueError(
            "Prediction and ground-truth horizon must match, got "
            f"{tuple(predicted_xyz_rig_m.shape)} and {tuple(gt_future_xyz_rig_m.shape)}."
        )
    if use_xy:
        displacement = predicted_xyz_rig_m[:, :2] - gt_future_xyz_rig_m[:, :2]
    else:
        displacement = predicted_xyz_rig_m - gt_future_xyz_rig_m
    errors_m = torch.linalg.norm(displacement, dim=-1)
    return float(errors_m.mean().item())
