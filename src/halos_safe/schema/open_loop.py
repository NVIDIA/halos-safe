# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schema for persisted open-loop runner outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from halos_safe.runtime.sharded_artifacts import IDENTITY_FIELD, ShardedArtifactSchema
from halos_safe.schema.serialization import ensure_torch_weights_only_loadable

OPEN_LOOP_TRAJECTORY_SCHEMA_NAME = "halos_safe.open_loop.trajectory_shard"
OPEN_LOOP_TRAJECTORY_SCHEMA_VERSION = 3


@dataclass(frozen=True)
class OpenLoopTrajectoryRecord:
    """One selected open-loop model plan for one manifest row.

    Attributes:
        clip_id: PAI-AV clip identifier.
        eval_timestamp_us: Evaluation timestamp in microseconds relative to clip start.
        trajectory_frame_timestamp_us: Time defining the rig frame of all saved positions.
        timestamps_us: ``[T]`` absolute clip-relative waypoint timestamps.
        plan_xyz_rig_m: ``[T, 3]`` selected plan positions in rig frame.
        plan_quat_rig_wxyz: ``[T, 4]`` selected plan orientations in rig frame.
        extras: Model-specific outputs, debug payloads, or optional labels stored
            as tensors, primitives, and nested containers.
    """

    clip_id: str = field(metadata=IDENTITY_FIELD)
    eval_timestamp_us: int = field(metadata=IDENTITY_FIELD)
    trajectory_frame_timestamp_us: int
    timestamps_us: torch.Tensor
    plan_xyz_rig_m: torch.Tensor
    plan_quat_rig_wxyz: torch.Tensor
    extras: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate the small shape contract shared by runner and evaluators."""
        if self.trajectory_frame_timestamp_us > self.eval_timestamp_us:
            raise ValueError("Trajectory frame cannot be later than the requested observation")
        if self.timestamps_us.ndim != 1:
            raise ValueError(f"timestamps_us must be [T], got {tuple(self.timestamps_us.shape)}.")
        if self.plan_xyz_rig_m.ndim != 2 or self.plan_xyz_rig_m.shape[-1] != 3:
            raise ValueError(
                f"plan_xyz_rig_m must be [T, 3], got {tuple(self.plan_xyz_rig_m.shape)}."
            )
        if self.plan_quat_rig_wxyz.ndim != 2 or self.plan_quat_rig_wxyz.shape[-1] != 4:
            raise ValueError(
                f"plan_quat_rig_wxyz must be [T, 4], got {tuple(self.plan_quat_rig_wxyz.shape)}."
            )
        if self.plan_xyz_rig_m.shape[0] != self.plan_quat_rig_wxyz.shape[0]:
            raise ValueError("Plan xyz and quaternion tensors must have matching horizons.")
        if self.timestamps_us.shape[0] != self.plan_xyz_rig_m.shape[0]:
            raise ValueError("timestamps_us length must match the plan horizon.")

    def to_dict(self) -> dict[str, Any]:
        """Return a plain Python representation suitable for ``torch.save``."""
        self.validate()
        return {
            "clip_id": self.clip_id,
            "eval_timestamp_us": self.eval_timestamp_us,
            "trajectory_frame_timestamp_us": self.trajectory_frame_timestamp_us,
            "timestamps_us": self.timestamps_us.cpu(),
            "plan_xyz_rig_m": self.plan_xyz_rig_m.cpu(),
            "plan_quat_rig_wxyz": self.plan_quat_rig_wxyz.cpu(),
            "extras": ensure_torch_weights_only_loadable(self.extras),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> OpenLoopTrajectoryRecord:
        """Build and validate a record from a persisted payload."""
        record = cls(
            clip_id=payload["clip_id"],
            eval_timestamp_us=int(payload["eval_timestamp_us"]),
            trajectory_frame_timestamp_us=int(payload["trajectory_frame_timestamp_us"]),
            timestamps_us=payload["timestamps_us"],
            plan_xyz_rig_m=payload["plan_xyz_rig_m"],
            plan_quat_rig_wxyz=payload["plan_quat_rig_wxyz"],
            extras=payload["extras"],
        )
        record.validate()
        return record


OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA = ShardedArtifactSchema(
    record_type=OpenLoopTrajectoryRecord,
    schema_name=OPEN_LOOP_TRAJECTORY_SCHEMA_NAME,
    schema_version=OPEN_LOOP_TRAJECTORY_SCHEMA_VERSION,
    shard_prefix="trajectories",
)
