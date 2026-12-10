# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen observes the same causal buffers and frame conventions in OL and CL."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from alpasim_driver.models.base import CameraFrame, DriveCommand, PredictionInput
from alpasim_driver.schema import ModelConfig
from alpasim_grpc.v0.common_pb2 import Pose, PoseAtTime, Quat, Vec3

from halos_qwen_drive.model import QWEN_CAMERAS, QwenDriveModel, prepare_scene


@pytest.fixture
def sdk(monkeypatch):
    """Replace only the external SDK boundary; exercise the actual adapter math."""
    views = ("front", "left", "right")
    monkeypatch.setitem(
        sys.modules,
        "qwen_drive.scene",
        SimpleNamespace(
            CAMERA_VIEWS=views,
            CameraFrame=lambda image: SimpleNamespace(image=image),
            DrivingScene=SimpleNamespace,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "qwen_drive",
        SimpleNamespace(InferenceMode=SimpleNamespace(REASONING_PLANNING="reasoning_planning")),
    )
    return views


@pytest.fixture
def observation():
    """Translate along world Y while facing Y, with known nonzero acceleration."""
    t0 = 3_000_000
    times = np.arange(t0 - 2_000_000, t0 + 1, 100_000)
    poses = []
    for timestamp in times:
        t = (int(timestamp) - t0) / 1_000_000
        poses.append(
            PoseAtTime(
                timestamp_us=int(timestamp),
                pose=Pose(
                    vec=Vec3(x=100, y=50 + 2 * t + 0.25 * t * t, z=0),
                    quat=Quat(w=np.sqrt(0.5), x=0, y=0, z=np.sqrt(0.5)),
                ),
            )
        )
    return PredictionInput(
        camera_images={
            camera: [
                CameraFrame(int(timestamp) - delay, np.full((4, 6, 3), i, dtype=np.uint8))
                for i, timestamp in enumerate(times)
            ]
            for camera, delay in zip(QWEN_CAMERAS, [0, 25_000, 80_000], strict=True)
        },
        command=DriveCommand.STRAIGHT,
        speed=0,  # Warmup placeholders must not overwrite the observed dynamics.
        acceleration=0,
        ego_pose_history=poses,
        inference_seed=37,
        previous_plan=None,
        route=None,
        navigation=None,
    )


def test_scene_selects_2hz_images_and_derives_dynamics_in_current_rig(sdk, observation):
    """Model sampling belongs in the adapter; exposure lag does not move the plan origin."""
    scene, t0, origin = prepare_scene(observation)
    assert t0 == 3_000_000 and origin is not None
    for view in sdk:
        assert [np.asarray(f.image)[0, 0, 0] for f in scene.views[view]] == [5, 10, 15, 20]
    assert scene.history.shape == (16, 3)
    np.testing.assert_array_equal(scene.history[-1], 0)
    np.testing.assert_allclose(scene.history[0], [-2.4375, 0, 0], atol=1e-5)
    np.testing.assert_allclose(scene.ego_velocity, [2, 0], atol=1e-4)
    np.testing.assert_allclose(scene.ego_acceleration, [0.5, 0], atol=1e-3)


@pytest.mark.parametrize(
    "command,nav,status",
    [
        (DriveCommand.STRAIGHT, 0, 1),
        (DriveCommand.LEFT, 1, 0),
        (DriveCommand.RIGHT, 2, 2),
        (DriveCommand.UNKNOWN, 0, 3),
    ],
)
def test_navigation_and_ego_status_keep_their_separate_vocabularies(
    sdk, observation, command, nav, status
):
    """Preserve the released protocol's distinct navigation and ego-status channels."""
    observation.command = command
    scene, _, _ = prepare_scene(observation)
    assert scene.nav_command == nav
    np.testing.assert_array_equal(scene.driving_command, np.eye(4)[status])


@pytest.mark.parametrize("invalid", ["future", "stale", "missing_history"])
def test_invalid_observation_fails_before_inference(sdk, observation, invalid):
    """Reject future images and history gaps rather than silently changing model inputs."""
    camera = QWEN_CAMERAS[0]
    if invalid == "future":
        _, image = observation.camera_images[camera][-1]
        observation.camera_images[camera][-1] = CameraFrame(3_000_001, image)
    elif invalid == "stale":
        observation.camera_images[camera] = observation.camera_images[camera][:-2]
    else:
        observation.ego_pose_history = observation.ego_pose_history[-10:]
    with pytest.raises(ValueError):
        prepare_scene(observation)


def test_prediction_preserves_seed_reasoning_and_five_second_timestamps(sdk, observation):
    """The same output can be consumed by native CL and the existing OL record writer."""
    calls = []
    plan = np.column_stack([np.arange(1, 51) * 0.1, np.zeros((50, 2))])

    def run(mode, **kwargs):
        calls.append((mode, kwargs))
        return SimpleNamespace(trajectory=plan, reasoning="Continue on the road")

    model = QwenDriveModel.__new__(QwenDriveModel)
    model._model = SimpleNamespace(run=run)
    prediction = model.predict(observation)
    assert calls[0][0] == "reasoning_planning"
    assert calls[0][1]["seed"] == 37 and calls[0][1]["num_samples"] == 1
    assert prediction.model_t0_us == 3_000_000
    assert prediction.pose_local_to_rig_t0 is not None
    assert prediction.reasoning_text == "Continue on the road"
    np.testing.assert_array_equal(
        prediction.waypoint_timestamps_us, 3_000_000 + np.arange(1, 51) * 100_000
    )
    np.testing.assert_allclose(prediction.selected_positions, plan)


def test_wrong_camera_protocol_is_rejected_without_loading_sdk():
    """A misconfigured camera contract fails before downloading or loading weights."""
    with pytest.raises(ValueError, match="three front views"):
        QwenDriveModel.from_config(
            ModelConfig(checkpoint_path="unused"), torch.device("cpu"), ["front"], 21, 10
        )
