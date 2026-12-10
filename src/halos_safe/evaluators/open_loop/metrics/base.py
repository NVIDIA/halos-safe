# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Interfaces shared by open-loop metrics."""

from __future__ import annotations

from typing import Protocol

from halos_safe.evaluators.open_loop.ground_truth import OpenLoopGroundTruth
from halos_safe.schema.open_loop import OpenLoopTrajectoryRecord


class OpenLoopMetric(Protocol):
    """Metric computed from one predicted trajectory and ground-truth access."""

    def compute(
        self,
        trajectory_record: OpenLoopTrajectoryRecord,
        ground_truth: OpenLoopGroundTruth,
    ) -> float | dict[str, float]:
        """Return metric value(s) for one open-loop record."""
        ...
