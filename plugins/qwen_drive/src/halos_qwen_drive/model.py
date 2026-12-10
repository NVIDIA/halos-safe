# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen-Drive's published RL planner through AlpaSim's model interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from alpasim_driver.models.alpamayo_base import build_ego_history
from alpasim_driver.models.base import (
    BaseTrajectoryModel,
    DriveCommand,
    ModelInputValidationError,
    ModelPrediction,
    PredictionInput,
)
from alpasim_driver.schema import ModelConfig
from PIL import Image

QWEN_CAMERAS = (
    "camera_front_wide_120fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
)
FRAME_OFFSETS_US = np.array([-1_500_000, -1_000_000, -500_000, 0], dtype=np.int64)


def prepare_scene(prediction: PredictionInput) -> tuple[Any, int, Any]:
    """Build Qwen's causal three-view scene in the current ego coordinate frame.

    Camera exposure times may trail their requested sample by at most one 10 Hz
    tick. Select by exposure time and anchor the plan to the latest
    observed ego pose. Derive dynamics from poses because CL warmup states can
    contain placeholder zero velocities.
    """
    from qwen_drive.scene import CAMERA_VIEWS, CameraFrame, DrivingScene

    if not prediction.ego_pose_history:
        raise ModelInputValidationError("Qwen requires observed ego poses")
    poses = prediction.ego_pose_history
    pose_times = np.array([int(p.timestamp_us) for p in poses], dtype=np.int64)
    if np.any(np.diff(pose_times) <= 0):
        raise ModelInputValidationError("Qwen ego timestamps must increase strictly")
    t0 = int(pose_times[-1])
    if pose_times[0] > t0 - 1_700_000:
        raise ModelInputValidationError("Qwen requires at least 1.7 seconds of ego history")
    targets = t0 + FRAME_OFFSETS_US
    views = {}
    for camera, view in zip(QWEN_CAMERAS, CAMERA_VIEWS, strict=True):
        frames = prediction.camera_images[camera]
        times = np.array([int(timestamp) for timestamp, _ in frames], dtype=np.int64)
        if not len(times) or np.any(np.diff(times) <= 0) or times[-1] > t0:
            raise ModelInputValidationError(
                f"Qwen requires causal, increasing camera times: {camera}"
            )
        selected = np.searchsorted(times, targets, side="right") - 1
        if np.any(selected < 0) or np.any(targets - times[selected] > 100_000):
            raise ModelInputValidationError(
                f"Qwen requires four causal camera samples spaced at 500 ms: {camera}: {times}"
            )
        images = []
        for index in selected:
            _, image = frames[index]
            image = np.asarray(image)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ModelInputValidationError(f"Qwen requires CPU uint8 HWC RGB: {camera}")
            images.append(CameraFrame(Image.fromarray(image)))
        views[view] = images

    xyz, rotations, origin = build_ego_history(poses, t0, 18, 0.1)
    xyz = xyz[0, 0].numpy().astype(np.float64)
    rotations = rotations[0, 0].numpy()
    heading = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
    velocity = np.gradient(xyz[:, :2], 0.1, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, 0.1, axis=0, edge_order=2)
    history = np.column_stack([xyz[-16:, :2], heading[-16:]]).astype(np.float32)
    history[-1] = 0
    scene = DrivingScene(
        views=views,
        history=history,
        history_velocity=velocity[-16:].astype(np.float32),
        history_acceleration=acceleration[-16:].astype(np.float32),
        ego_velocity=velocity[-1],
        ego_acceleration=acceleration[-1],
        # The four ego-status channels and the three navigation commands use
        # different vocabularies in the released reference protocol.
        driving_command=np.eye(4, dtype=np.float32)[int(prediction.command)],
        nav_command=QwenDriveModel._encode_command(prediction.command),
    )
    return scene, t0, origin


class QwenDriveModel(BaseTrajectoryModel):
    """One shared OL/CL adapter; the upstream SDK owns preprocessing and inference."""

    def __init__(self, checkpoint_path: str, device: torch.device) -> None:
        """Load the public VLM and its RL planner from a prepared HF snapshot."""
        from qwen_drive import QwenDriveForPlanning

        checkpoint = Path(checkpoint_path).expanduser()
        planner = checkpoint / "planner-rl"
        if not (planner / "model.safetensors").is_file():
            raise FileNotFoundError(f"Qwen RL planner not found: {planner / 'model.safetensors'}")
        self._model = (
            QwenDriveForPlanning.from_pretrained(
                str(checkpoint),
                planner=str(planner),
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )

    @classmethod
    def from_config(
        cls,
        model_cfg: ModelConfig,
        device: torch.device,
        camera_ids: list[str],
        context_length: int | None,
        output_frequency_hz: int,
    ) -> QwenDriveModel:
        """Validate the released camera and trajectory protocol before loading weights."""
        if (
            len(camera_ids) != 3
            or set(camera_ids) != set(QWEN_CAMERAS)
            or context_length not in (None, 21)
            or output_frequency_hz != 10
        ):
            raise ValueError("Qwen requires three front views, 21-frame buffers and 10 Hz output")
        return cls(model_cfg.checkpoint_path, device)

    @property
    def camera_ids(self) -> list[str]:
        """Return the front views in upstream training order."""
        return list(QWEN_CAMERAS)

    @property
    def context_length(self) -> int:
        """Request two seconds of 10 Hz images; the adapter selects four at 2 Hz."""
        return 21

    @property
    def output_frequency_hz(self) -> int:
        """Return the released planner's waypoint rate."""
        return 10

    @staticmethod
    def _encode_command(command: DriveCommand) -> int:
        """Map AlpaSim's turn command to Qwen's straight/left/right vocabulary."""
        return {
            DriveCommand.STRAIGHT: 0,
            DriveCommand.LEFT: 1,
            DriveCommand.RIGHT: 2,
            DriveCommand.UNKNOWN: 0,
        }[command]

    @torch.inference_mode()
    def predict(self, prediction_input: PredictionInput) -> ModelPrediction:
        """Generate one five-second plan with an explicit spatial and temporal origin."""
        from qwen_drive import InferenceMode

        self._validate_cameras(prediction_input.camera_images)
        scene, t0, origin = prepare_scene(prediction_input)
        result = self._model.run(
            InferenceMode.REASONING_PLANNING,
            scene=scene,
            num_samples=1,
            seed=prediction_input.inference_seed,
        )
        trajectory = np.asarray(result.trajectory)
        if trajectory.shape != (50, 3) or not np.isfinite(trajectory).all():
            raise ValueError("Qwen produced invalid trajectory waypoints; expected finite [50, 3]")
        prediction = ModelPrediction.from_planar(trajectory[:, :2], trajectory[:, 2])
        prediction.reasoning_text = result.reasoning
        prediction.model_t0_us = t0
        prediction.pose_local_to_rig_t0 = origin
        prediction.waypoint_timestamps_us = t0 + np.arange(1, 51, dtype=np.int64) * 100_000
        return prediction
