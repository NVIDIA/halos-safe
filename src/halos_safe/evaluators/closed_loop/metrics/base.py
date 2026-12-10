# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time-series results and metric interface for parsed AlpaSim logs."""

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from halos_safe.evaluators.closed_loop.asl import ClosedLoopLog


@dataclass(frozen=True)
class ClosedLoopMetricResult:
    """Named series on one timestamp grid, a validity mask, summaries, and debug payloads."""

    timestamps_us: np.ndarray
    values: dict[str, np.ndarray]
    valid: np.ndarray
    summaries: dict[str, float]
    summary_valid: dict[str, bool]
    extras: dict[str, Any] = field(default_factory=dict)


class ClosedLoopMetric(Protocol):
    """Metric that consumes one parsed rollout and returns time-series quantities."""

    def compute(self, log: ClosedLoopLog) -> ClosedLoopMetricResult:
        """Evaluate the rollout without reading another data source."""
        ...
