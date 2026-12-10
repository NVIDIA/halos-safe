# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dummy AlpaSim trajectory model for smoke tests."""

from __future__ import annotations

import numpy as np
import torch
from alpasim_driver.models.base import (
    BaseTrajectoryModel,
    DriveCommand,
    ModelPrediction,
    PredictionInput,
)
from alpasim_driver.schema import ModelConfig


class DummyTrajectoryModel(BaseTrajectoryModel):
    """Generate a deterministic straight-line trajectory through the public driver API."""

    @classmethod
    def from_config(
        cls,
        model_cfg: ModelConfig,
        device: torch.device,
        camera_ids: list[str],
        context_length: int | None,
        output_frequency_hz: int,
    ) -> DummyTrajectoryModel:
        """Create the dummy model from an AlpaSim driver config."""
        del model_cfg, device
        return cls(
            camera_ids=camera_ids,
            context_length=1 if context_length is None else context_length,
            output_frequency_hz=output_frequency_hz,
        )

    def __init__(
        self,
        camera_ids: list[str],
        context_length: int,
        output_frequency_hz: int,
    ) -> None:
        """Initialize the dummy model.

        Args:
            camera_ids: Camera names expected in each prediction input.
            context_length: Number of frames expected per camera.
            output_frequency_hz: Number of trajectory waypoints per second.
        """
        if not camera_ids:
            raise ValueError("DummyTrajectoryModel requires at least one camera.")
        if context_length <= 0:
            raise ValueError(f"context_length must be positive, got {context_length}.")
        if output_frequency_hz <= 0:
            raise ValueError(f"output_frequency_hz must be positive, got {output_frequency_hz}.")
        self._camera_ids = camera_ids
        self._context_length = context_length
        self._output_frequency_hz = output_frequency_hz

    @property
    def camera_ids(self) -> list[str]:
        """Return the camera names expected by the dummy model."""
        return self._camera_ids

    @property
    def context_length(self) -> int:
        """Return the number of frames expected per camera."""
        return self._context_length

    @property
    def output_frequency_hz(self) -> int:
        """Return the trajectory waypoint frequency."""
        return self._output_frequency_hz

    def _encode_command(self, command: DriveCommand) -> int:
        """Return the integer command value for debug symmetry with real models."""
        return int(command)

    def predict(self, prediction_input: PredictionInput) -> ModelPrediction:
        """Predict a 4-second constant-velocity straight-line plan in the rig frame."""
        self._validate_cameras(prediction_input.camera_images)
        for camera_name, frames in prediction_input.camera_images.items():
            if len(frames) != self._context_length:
                raise ValueError(
                    f"Expected {self._context_length} frames for {camera_name}, got {len(frames)}."
                )

        horizon = int(4.0 * self._output_frequency_hz)
        dt_s = 1.0 / self._output_frequency_hz
        timestamps_s = np.arange(1, horizon + 1, dtype=np.float32) * dt_s
        trajectory_xy = np.column_stack(
            [
                prediction_input.speed * timestamps_s,
                np.zeros(horizon, dtype=np.float32),
            ]
        )
        headings = np.zeros(horizon, dtype=np.float32)
        prediction = ModelPrediction.from_planar(trajectory_xy, headings)
        prediction.model_t0_us = int(prediction_input.ego_pose_history[-1].timestamp_us)
        prediction.waypoint_timestamps_us = prediction.model_t0_us + np.arange(
            1, horizon + 1, dtype=np.int64
        ) * int(1_000_000 / self._output_frequency_hz)
        return prediction
