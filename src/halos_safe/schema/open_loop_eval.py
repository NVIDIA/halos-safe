# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schema for persisted open-loop metric outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from halos_safe.runtime.sharded_artifacts import IDENTITY_FIELD, ShardedArtifactSchema
from halos_safe.schema.serialization import ensure_torch_weights_only_loadable

MetricValue = float

OPEN_LOOP_METRIC_SCHEMA_NAME = "halos_safe.open_loop.metric_shard"
OPEN_LOOP_METRIC_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class OpenLoopMetricRecord:
    """Metric results for one open-loop trajectory record.

    Attributes:
        clip_id: PAI-AV clip identifier.
        eval_timestamp_us: Evaluation timestamp in Unix microseconds.
        metrics: Flat mapping from metric name to scalar float value.
        extras: Optional evaluator-specific debug payloads or intermediate values.
    """

    clip_id: str = field(metadata=IDENTITY_FIELD)
    eval_timestamp_us: int = field(metadata=IDENTITY_FIELD)
    metrics: dict[str, MetricValue] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate the metric result contract shared by evaluators and readers."""
        if not isinstance(self.clip_id, str) or not self.clip_id:
            raise ValueError("clip_id must be non-empty.")
        for name, value in self.metrics.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Metric names must be non-empty strings, got {name!r}.")
            _normalize_metric_value(value)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain Python representation suitable for ``torch.save``."""
        self.validate()
        return {
            "clip_id": self.clip_id,
            "eval_timestamp_us": int(self.eval_timestamp_us),
            "metrics": {
                name: _normalize_metric_value(value) for name, value in self.metrics.items()
            },
            "extras": ensure_torch_weights_only_loadable(self.extras),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> OpenLoopMetricRecord:
        """Build and validate a metric record from a persisted payload."""
        record = cls(
            clip_id=payload["clip_id"],
            eval_timestamp_us=int(payload["eval_timestamp_us"]),
            metrics={
                name: _normalize_metric_value(value) for name, value in payload["metrics"].items()
            },
            extras=payload["extras"],
        )
        record.validate()
        return record


def _normalize_metric_value(value: Any) -> MetricValue:
    """Return a metric value represented as a Python float."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        raise TypeError(f"Unsupported open-loop metric value type: {type(value).__name__}.")
    if isinstance(value, int | float):
        return float(value)
    raise TypeError(f"Unsupported open-loop metric value type: {type(value).__name__}.")


OPEN_LOOP_METRIC_ARTIFACT_SCHEMA = ShardedArtifactSchema(
    record_type=OpenLoopMetricRecord,
    schema_name=OPEN_LOOP_METRIC_SCHEMA_NAME,
    schema_version=OPEN_LOOP_METRIC_SCHEMA_VERSION,
    shard_prefix="metrics",
)
