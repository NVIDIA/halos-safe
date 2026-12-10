# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recorded observations obey the public AlpaSim Edge preprocessing contract."""

from types import SimpleNamespace

import numpy as np
import pytest
from alpasim_driver.models.alpamayo2_edge_model import Alpamayo2EdgeModel
from scipy.spatial.transform import RigidTransform, Rotation

from halos_safe.data_utils.navigation import ClipNavigation
from halos_safe.runners.open_loop.pai_dataset import load_prediction_input


class _Dataset:
    """Provide timestamped camera frames and analytic world-frame ego motion."""

    def __init__(self, camera_shift_us=-25000):
        """Set decoded camera delay relative to each request."""
        self.camera_shift_us = camera_shift_us

    def get_clip_feature(self, clip_id, feature):
        """Return images or continuous egomotion without future labels."""
        if feature == "egomotion":
            return _Egomotion()
        if feature == "navigation":
            return ClipNavigation(np.array([0, 3000000]), ("Continue straight", "Turn left in 42m"))
        return SimpleNamespace(
            decode_images_from_timestamps=lambda timestamps: (
                np.full((len(timestamps), 8, 12, 3), 42, dtype=np.uint8),
                timestamps + self.camera_shift_us,
            )
        )


class _Egomotion:
    """Represent a translating, turning ego vehicle over four seconds."""

    timestamps = np.array([0, 4000000], dtype=np.int64)

    def __call__(self, timestamps):
        """Compute poses, velocity and acceleration on the requested history grid."""
        seconds = np.asarray(timestamps) / 1e6
        return SimpleNamespace(
            pose=RigidTransform.from_components(
                translation=np.column_stack([2 * seconds, seconds, np.zeros_like(seconds)]),
                rotation=Rotation.from_euler("z", seconds[:, None]),
            ),
            velocity=np.tile([2.0, 1.0, 0], (len(seconds), 1)),
            acceleration=np.zeros((len(seconds), 3)),
        )


def _load(dataset, timestamp_us=3000000):
    """Load the public driver's camera buffer and twenty-pose history."""
    return load_prediction_input(
        dataset,
        clip_id="clip",
        eval_timestamp_us=timestamp_us,
        camera_names=list(Alpamayo2EdgeModel.CAMERA_IDS),
        history_steps=20,
        dt_s=0.1,
        context_length=21,
        inference_seed=123,
    )


def test_recorded_data_runs_through_alpasim_edge_preprocessing():
    """The real shared adapter selects 22 images and keeps planning and capture times distinct."""
    observation = _load(_Dataset())
    model = object.__new__(Alpamayo2EdgeModel)
    prepared = model._prepare_sample(observation, 3000000)
    sample = prepared["sample"]
    assert sample["image_frames"].shape == (22, 1, 3, 8, 12)
    ids, counts = np.unique(sample["camera_indices"].numpy(), return_counts=True)
    assert dict(zip(ids.tolist(), counts.tolist(), strict=True)) == {
        0: 3,
        1: 5,
        2: 3,
        3: 3,
        5: 3,
        6: 5,
    }
    assert sample["absolute_timestamps"].max() == 2975000
    assert sample["nav_text"] == ["Turn left in 42m"]
    assert observation.ego_pose_history[-1].timestamp_us == 3000000
    np.testing.assert_allclose(prepared["origin"].vec3, [6, 3, 0])
    assert observation.previous_plan is None


def test_recorded_loader_rejects_future_camera_frames():
    """A decoder cannot supply information beyond a requested image time."""
    with pytest.raises(ValueError, match="future"):
        _load(_Dataset(camera_shift_us=1))


def test_recorded_loader_rejects_extrapolated_history():
    """Early observations cannot fabricate the history required by the checkpoint."""
    with pytest.raises(ValueError, match="does not cover"):
        _load(_Dataset(), timestamp_us=1000000)
