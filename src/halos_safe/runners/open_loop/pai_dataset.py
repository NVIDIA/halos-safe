# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert PhysicalAI-AV manifest rows into AlpaSim driver prediction inputs."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from alpasim_driver.models.base import CameraFrame, DriveCommand, PredictionInput
from alpasim_grpc.v0.common_pb2 import Pose, PoseAtTime, Quat, Vec3
from alpasim_grpc.v0.egodriver_pb2 import NavigationInstruction
from physical_ai_av.egomotion import EgomotionState
from physical_ai_av.utils.interpolation import Interpolator
from scipy.spatial.transform import Rotation

from halos_safe.data_utils.navigation import ClipNavigation
from halos_safe.data_utils.physical_ai_av import LocalPhysicalAIDataset


def load_prediction_input(
    dataset: LocalPhysicalAIDataset,
    *,
    clip_id: str,
    eval_timestamp_us: int,
    camera_names: list[str],
    history_steps: int,
    dt_s: float,
    context_length: int,
    inference_seed: int,
) -> PredictionInput:
    """Load one open-loop eval row as a public AlpaSim ``PredictionInput``.

    Args:
        dataset: Materialized local PAI-AV dataset reader.
        clip_id: PAI-AV clip id from the manifest.
        eval_timestamp_us: Model evaluation timestamp in microseconds.
        camera_names: PAI-AV camera feature names expected by the model.
        history_steps: Number of ego poses ending at ``eval_timestamp_us``.
        dt_s: Fixed interval between history and image samples.
        context_length: Number of frames to load for each camera.
        inference_seed: Deterministic seed passed through the driver interface.

    Returns:
        Public AlpaSim driver input with world-frame ego poses and released PAI navigation.
    """
    if history_steps <= 0:
        raise ValueError(f"history_steps must be positive, got {history_steps}.")
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}.")
    if context_length <= 0:
        raise ValueError(f"context_length must be positive, got {context_length}.")

    dt_us = int(round(dt_s * 1_000_000))
    history_timestamps = np.array(
        [eval_timestamp_us - (history_steps - 1 - idx) * dt_us for idx in range(history_steps)],
        dtype=np.int64,
    )
    image_timestamps = np.array(
        [eval_timestamp_us - (context_length - 1 - idx) * dt_us for idx in range(context_length)],
        dtype=np.int64,
    )

    egomotion: Interpolator[EgomotionState] = dataset.get_clip_feature(clip_id, "egomotion")
    if (
        history_timestamps[0] < egomotion.timestamps[0]
        or history_timestamps[-1] > egomotion.timestamps[-1]
    ):
        raise ValueError(f"Clip {clip_id} egomotion does not cover the observation history")
    history_xyz, history_quat_xyzw, history_velocity, history_acceleration = _interpolate_egomotion(
        egomotion, history_timestamps
    )

    camera_images: dict[str, list[CameraFrame]] = {}
    for camera_name in camera_names:
        camera = dataset.get_clip_feature(clip_id, camera_name)
        frames, frame_timestamps = camera.decode_images_from_timestamps(image_timestamps)
        frame_timestamps = np.asarray(frame_timestamps, dtype=np.int64)
        if (
            len(frames) != context_length
            or len(frame_timestamps) != context_length
            or np.any(frame_timestamps > image_timestamps)
            or np.any(np.diff(frame_timestamps) <= 0)
        ):
            raise ValueError("Camera decoder returned future, repeated, or missing frames")
        camera_images[camera_name] = [
            CameraFrame(timestamp_us=int(timestamp_us), image=frame)
            for timestamp_us, frame in zip(
                frame_timestamps.astype(np.int64, copy=False),
                frames.astype(np.uint8, copy=False),
                strict=True,
            )
        ]

    ego_pose_history = _ego_pose_history(
        timestamps_us=history_timestamps,
        xyz_world_m=history_xyz,
        quat_world_wxyz=_xyzw_to_wxyz(history_quat_xyzw),
    )

    current_velocity = history_velocity[-1]
    current_acceleration = history_acceleration[-1]
    current_forward_world = Rotation.from_quat(history_quat_xyzw[-1]).apply(
        np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )
    longitudinal_acceleration = float(np.dot(current_acceleration, current_forward_world))
    navigation: ClipNavigation = dataset.get_clip_feature(clip_id, "navigation")

    return PredictionInput(
        camera_images=camera_images,
        command=DriveCommand.STRAIGHT,
        speed=float(np.linalg.norm(current_velocity[:2])),
        acceleration=longitudinal_acceleration,
        ego_pose_history=ego_pose_history,
        inference_seed=inference_seed,
        previous_plan=None,
        route=None,
        navigation=NavigationInstruction(instruction_text=navigation.at(eval_timestamp_us)),
    )


def _interpolate_egomotion(
    egomotion: Interpolator[EgomotionState],
    timestamps_us: npt.NDArray[np.int64],
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    """Interpolate PAI egomotion into pose, velocity, and acceleration arrays."""
    state = egomotion(timestamps_us)
    xyz = np.asarray(state.pose.translation)
    quat_xyzw = np.asarray(state.pose.rotation.as_quat())
    velocity = np.asarray(state.velocity)
    acceleration = np.asarray(state.acceleration)
    if xyz.ndim == 1:
        xyz = xyz[None]
    if quat_xyzw.ndim == 1:
        quat_xyzw = quat_xyzw[None]
    if velocity.ndim == 1:
        velocity = velocity[None]
    if acceleration.ndim == 1:
        acceleration = acceleration[None]
    return (
        xyz.astype(np.float32),
        quat_xyzw.astype(np.float32),
        velocity.astype(np.float32),
        acceleration.astype(np.float32),
    )


def _xyzw_to_wxyz(quat_xyzw: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Convert quaternion arrays from xyzw order to AlpaSim wxyz order."""
    return np.concatenate([quat_xyzw[..., 3:4], quat_xyzw[..., :3]], axis=-1)


def _ego_pose_history(
    *,
    timestamps_us: npt.NDArray[np.int64],
    xyz_world_m: npt.NDArray[np.float32],
    quat_world_wxyz: npt.NDArray[np.float32],
) -> list[PoseAtTime]:
    """Build AlpaSim gRPC pose history from PAI-AV world-frame egomotion."""
    ego_pose_history: list[PoseAtTime] = []
    for timestamp_us, xyz, quat_wxyz in zip(
        timestamps_us,
        xyz_world_m,
        quat_world_wxyz,
        strict=True,
    ):
        ego_pose_history.append(
            PoseAtTime(
                timestamp_us=int(timestamp_us),
                pose=Pose(
                    vec=Vec3(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])),
                    quat=Quat(
                        w=float(quat_wxyz[0]),
                        x=float(quat_wxyz[1]),
                        y=float(quat_wxyz[2]),
                        z=float(quat_wxyz[3]),
                    ),
                ),
            )
        )
    return ego_pose_history
