# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned rollout metrics with optional time series and scalar summaries."""

import math
from dataclasses import dataclass, field, fields
from typing import Any, Self

import torch

from halos_safe.runtime.sharded_artifacts import IDENTITY_FIELD, ShardedArtifactSchema
from halos_safe.schema.serialization import ensure_torch_weights_only_loadable


@dataclass(frozen=True)
class ClosedLoopMetricRecord:
    """Metric series in absolute simulation time, with source and rollout identity.

    ``metrics`` and ``valid`` map names to CPU tensors [T]. Summary-only records
    use empty timestamps and series, with explicit flags in ``summary_valid``.
    Extras contain namespaced actor/debug payloads. The handover
    timestamp defines elapsed policy-control time. Recording bounds use the same
    absolute clock; subtract the start to obtain clip-relative timestamps.
    """

    source_run_uuid: str = field(metadata=IDENTITY_FIELD)
    scene_key: str = field(metadata=IDENTITY_FIELD)
    rollout_id: str = field(metadata=IDENTITY_FIELD)
    clip_id: str
    usdz_uuid: str
    recording_start_timestamp_us: int
    recording_end_timestamp_us: int
    takeover_timestamp_us: int
    timestamps_us: torch.Tensor
    metrics: dict[str, torch.Tensor]
    valid: dict[str, torch.Tensor]
    summaries: dict[str, float]
    summary_valid: dict[str, bool]
    extras: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Require unique post-handover times and matching scalar-series validity masks."""
        if not all(
            (self.source_run_uuid, self.scene_key, self.rollout_id, self.clip_id, self.usdz_uuid)
        ):
            raise ValueError("Closed-loop metric identity fields must be non-empty")
        start, end = self.recording_start_timestamp_us, self.recording_end_timestamp_us
        if not start <= self.takeover_timestamp_us < end:
            raise ValueError("Policy handover must lie within non-empty recording bounds")
        timestamps = self.timestamps_us
        if timestamps.dtype != torch.int64 or timestamps.ndim != 1:
            raise ValueError("timestamps_us must be int64 [T]")
        if torch.any(timestamps <= self.takeover_timestamp_us) or torch.any(
            torch.diff(timestamps) <= 0
        ):
            raise ValueError("Metric timestamps must increase strictly after policy handover")
        if torch.any(timestamps > end):
            raise ValueError("Metric timestamps must lie within recording bounds")
        if not self.metrics and not self.summaries:
            raise ValueError("Require at least one series or summary")
        if not self.metrics and timestamps.numel():
            raise ValueError("Summary-only records require empty timestamps")
        if self.summaries.keys() != self.summary_valid.keys():
            raise ValueError("Every summary requires a summary validity flag")
        for name, value in self.summaries.items():
            if type(self.summary_valid[name]) is not bool:
                raise ValueError("Summary validity must be boolean")
            if self.summary_valid[name] and math.isnan(value):
                raise ValueError(f"Valid summary {name} cannot contain NaN")
        if self.metrics.keys() != self.valid.keys():
            raise ValueError("Every metric series must have a validity mask")
        for name, values in self.metrics.items():
            mask = self.valid[name]
            if values.shape != timestamps.shape or mask.shape != timestamps.shape:
                raise ValueError(f"Metric {name} does not match timestamps")
            if not values.is_floating_point() or mask.dtype != torch.bool:
                raise ValueError(f"Metric {name} requires floating values and a boolean mask")
            if torch.any(torch.isnan(values[mask])):
                raise ValueError(f"Valid metric {name} cannot contain NaN")

    def to_dict(self) -> dict[str, Any]:
        """Produce a CPU, weights-only-loadable artifact payload."""
        self.validate()
        return ensure_torch_weights_only_loadable(
            {f.name: getattr(self, f.name) for f in fields(self)}
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Self:
        """Restore and validate a rollout metric payload."""
        record = cls(**payload)
        record.validate()
        return record


CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA = ShardedArtifactSchema(
    record_type=ClosedLoopMetricRecord,
    schema_name="halos_safe.closed_loop.metric_shard",
    schema_version=3,
    shard_prefix="metrics",
)
