# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for AlpaSim model prediction conversion."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from halos_safe.runners.open_loop.model import build_record_from_model_prediction


def test_build_record_uses_selected_public_alpasim_plan() -> None:
    """The persisted record keeps the selected plan and cheap metadata."""
    prediction = SimpleNamespace(
        selected_positions=np.array(
            [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]],
            dtype=np.float32,
        ),
        selected_rotations=np.tile(np.eye(3, dtype=np.float32), (2, 1, 1)),
        waypoint_timestamps_us=np.array([1_100_000, 1_200_000], dtype=np.uint64),
        selected_index=1,
        reasoning_text="yield to pedestrian",
        model_t0_us=1_000_000,
        candidate_positions=np.zeros((2, 2, 3), dtype=np.float32),
        candidate_rotations=np.tile(np.eye(3, dtype=np.float32), (2, 2, 1, 1)),
    )

    record = build_record_from_model_prediction(
        clip_id="clip_a",
        eval_timestamp_us=1_000_000,
        prediction=prediction,
        output_frequency_hz=10,
        write_debug_payloads=False,
    )

    assert record.clip_id == "clip_a"
    assert record.timestamps_us.tolist() == [1_100_000, 1_200_000]
    torch.testing.assert_close(
        record.plan_xyz_rig_m,
        torch.tensor([[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]], dtype=torch.float32),
    )
    torch.testing.assert_close(
        record.plan_quat_rig_wxyz,
        torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
    )
    assert record.extras == {
        "selected_index": 1,
        "reasoning_text": "yield to pedestrian",
        "model_t0_us": 1_000_000,
    }


def test_build_record_adds_driver_style_timestamps_when_prediction_omits_them() -> None:
    """Models that omit waypoint timestamps use the public driver fallback."""
    prediction = SimpleNamespace(
        selected_positions=np.zeros((3, 3), dtype=np.float32),
        selected_rotations=np.tile(np.eye(3, dtype=np.float32), (3, 1, 1)),
        waypoint_timestamps_us=None,
        selected_index=0,
        reasoning_text=None,
        model_t0_us=None,
        candidate_positions=np.zeros((1, 3, 3), dtype=np.float32),
        candidate_rotations=np.tile(np.eye(3, dtype=np.float32), (1, 3, 1, 1)),
    )

    record = build_record_from_model_prediction(
        clip_id="clip_a",
        eval_timestamp_us=1_000_000,
        prediction=prediction,
        output_frequency_hz=5,
        write_debug_payloads=True,
    )

    assert record.timestamps_us.tolist() == [1_200_000, 1_400_000, 1_600_000]
    assert sorted(record.extras) == [
        "candidate_positions",
        "candidate_rotations",
        "selected_index",
    ]
    assert tuple(record.extras["candidate_positions"].shape) == (1, 3, 3)


def test_record_preserves_planning_frame_when_camera_and_request_times_differ():
    """The selected candidate, body rotation and model clock survive artifact conversion."""
    from alpasim_driver.models.base import ModelPrediction

    rotations = np.tile(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]), (2, 2, 1, 1))
    prediction = ModelPrediction(
        candidate_positions=np.array([[[0, 0, 0], [0, 0, 0]], [[1, 2, 0], [2, 3, 0]]]),
        candidate_rotations=rotations,
        selected_index=1,
        model_t0_us=975000,
        waypoint_timestamps_us=np.array([1075000, 1175000], dtype=np.uint64),
        reasoning_text="yield",
    )
    record = build_record_from_model_prediction(
        clip_id="clip",
        eval_timestamp_us=1000000,
        prediction=prediction,
        output_frequency_hz=10,
        write_debug_payloads=True,
    )
    assert record.trajectory_frame_timestamp_us == 975000
    assert record.timestamps_us.tolist() == [1075000, 1175000]
    torch.testing.assert_close(record.plan_xyz_rig_m, torch.tensor([[1.0, 2, 0], [2.0, 3, 0]]))
    torch.testing.assert_close(record.plan_quat_rig_wxyz[:, [0, 3]], torch.full((2, 2), 2**-0.5))
    assert record.extras["selected_index"] == 1
    assert record.extras["reasoning_text"] == "yield"
    prediction.model_t0_us = 1000001
    with pytest.raises(ValueError, match="later"):
        build_record_from_model_prediction(
            clip_id="clip",
            eval_timestamp_us=1000000,
            prediction=prediction,
            output_frequency_hz=10,
            write_debug_payloads=False,
        )
