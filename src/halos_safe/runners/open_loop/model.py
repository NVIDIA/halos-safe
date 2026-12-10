# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load AlpaSim driver models and convert predictions into Halos records."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from alpasim_driver.models.base import BaseTrajectoryModel, ModelPrediction
from alpasim_driver.schema import DriverConfig
from alpasim_plugins.plugins import models as model_registry
from omegaconf import DictConfig, OmegaConf
from scipy.spatial.transform import Rotation

from halos_safe.schema.open_loop import OpenLoopTrajectoryRecord


def build_driver_config(raw_config: DictConfig) -> DriverConfig:
    """Build an AlpaSim driver config from the selected Halos policy preset."""
    schema = OmegaConf.structured(DriverConfig)
    driver_config: DriverConfig = OmegaConf.merge(schema, raw_config)
    return driver_config


def create_driver_model(
    driver_config: DriverConfig,
    device: torch.device,
) -> BaseTrajectoryModel:
    """Create the driver model declared by ``driver_config``."""
    model_cls = model_registry.get(driver_config.model.model_type)
    return model_cls.from_config(
        driver_config.model,
        device,
        camera_ids=list(driver_config.inference.use_cameras),
        context_length=driver_config.inference.context_length,
        output_frequency_hz=int(driver_config.inference.output_frequency_hz),
    )


def build_record_from_model_prediction(
    *,
    clip_id: str,
    eval_timestamp_us: int,
    prediction: ModelPrediction,
    output_frequency_hz: int,
    write_debug_payloads: bool,
) -> OpenLoopTrajectoryRecord:
    """Convert a public AlpaSim model prediction into the open-loop schema."""
    # The observation identity can differ from the frame the model planned in.
    frame_timestamp_us = (
        eval_timestamp_us if prediction.model_t0_us is None else int(prediction.model_t0_us)
    )
    if prediction.model_t0_us is not None and prediction.waypoint_timestamps_us is None:
        raise ValueError("A model declaring its planning origin must supply waypoint timestamps")
    plan_xyz_rig_m = _selected_positions(prediction.selected_positions)
    plan_quat_rig_wxyz = _selected_quaternions_wxyz(prediction.selected_rotations)
    timestamps_us = _waypoint_timestamps_us(
        prediction.waypoint_timestamps_us,
        eval_timestamp_us=eval_timestamp_us,
        output_frequency_hz=output_frequency_hz,
        horizon=plan_xyz_rig_m.shape[0],
    )

    if not torch.isfinite(plan_xyz_rig_m).all() or not torch.isfinite(plan_quat_rig_wxyz).all():
        raise ValueError("Model generated non-finite trajectory poses")
    if timestamps_us.ndim != 1 or torch.any(torch.diff(timestamps_us) <= 0):
        raise ValueError("Waypoint timestamps must increase strictly")
    extras: dict[str, Any] = {
        "selected_index": int(prediction.selected_index),
    }
    if prediction.reasoning_text is not None:
        extras["reasoning_text"] = str(prediction.reasoning_text)
    if prediction.model_t0_us is not None:
        extras["model_t0_us"] = int(prediction.model_t0_us)
    if write_debug_payloads:
        extras["candidate_positions"] = torch.as_tensor(
            np.asarray(prediction.candidate_positions, dtype=np.float32)
        ).cpu()
        extras["candidate_rotations"] = torch.as_tensor(
            np.asarray(prediction.candidate_rotations, dtype=np.float32)
        ).cpu()

    record = OpenLoopTrajectoryRecord(
        clip_id=clip_id,
        eval_timestamp_us=eval_timestamp_us,
        trajectory_frame_timestamp_us=frame_timestamp_us,
        timestamps_us=timestamps_us,
        plan_xyz_rig_m=plan_xyz_rig_m,
        plan_quat_rig_wxyz=plan_quat_rig_wxyz,
        extras=extras,
    )
    record.validate()
    return record


def _selected_positions(value: npt.ArrayLike) -> torch.Tensor:
    """Return selected positions as a CPU ``[T, 3]`` float tensor."""
    positions = np.asarray(value, dtype=np.float32)
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError(f"Expected selected positions shape [T, 3], got {positions.shape}.")
    return torch.from_numpy(positions.copy()).float()


def _selected_quaternions_wxyz(value: npt.ArrayLike) -> torch.Tensor:
    """Return selected rotation matrices as CPU ``[T, 4]`` wxyz quaternions."""
    rotations = np.asarray(value, dtype=np.float32)
    if rotations.ndim != 3 or rotations.shape[-2:] != (3, 3):
        raise ValueError(f"Expected selected rotations shape [T, 3, 3], got {rotations.shape}.")
    quat_xyzw = Rotation.from_matrix(rotations).as_quat().astype(np.float32)
    quat_wxyz = np.concatenate([quat_xyzw[:, 3:4], quat_xyzw[:, :3]], axis=1)
    return torch.from_numpy(quat_wxyz.copy()).float()


def _waypoint_timestamps_us(
    value: npt.ArrayLike | None,
    *,
    eval_timestamp_us: int,
    output_frequency_hz: int,
    horizon: int,
) -> torch.Tensor:
    """Return explicit or driver-style fallback waypoint timestamps."""
    if output_frequency_hz <= 0:
        raise ValueError(f"output_frequency_hz must be positive, got {output_frequency_hz}.")
    if value is None:
        step_us = int(1_000_000 / output_frequency_hz)
        timestamps = eval_timestamp_us + np.arange(1, horizon + 1, dtype=np.int64) * step_us
    else:
        timestamps = np.asarray(value, dtype=np.int64)
    return torch.from_numpy(timestamps.copy())
