# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for open-loop ground-truth future loading."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import scipy.spatial.transform as spt
import torch
from physical_ai_av.egomotion import EgomotionState

from halos_safe.evaluators.open_loop.ground_truth import (
    GroundTruthFeatureUnavailableError,
    GroundTruthHorizonError,
    OpenLoopGroundTruth,
)
from halos_safe.schema.open_loop import OpenLoopTrajectoryRecord


class _FakeDataset:
    """Dataset returning fake ground-truth features."""

    def __init__(
        self,
        *,
        egomotion,
        obstacle_df: pd.DataFrame | None = None,
        has_obstacles: bool = True,
        clip_id: str = "clip_a",
    ) -> None:
        """Store fake feature payloads."""
        self.clip_id = clip_id
        self.egomotion = egomotion
        self.obstacle_df = obstacle_df
        self.feature_presence = pd.DataFrame(
            [{"clip_id": clip_id, "obstacle.offline": has_obstacles}]
        ).set_index("clip_id", drop=False)

    def get_clip_feature(self, clip_id: str, feature: str):
        """Return the requested fake clip feature."""
        assert clip_id == self.clip_id
        if feature == "egomotion":
            return self.egomotion
        if feature == "obstacle.offline":
            return {"obstacle.offline": self.obstacle_df}
        raise KeyError(feature)


def _egomotion(timestamps_us, translations_m, yaw_rad: float = 0.0):
    """Create a PAI egomotion interpolator."""
    quat_xyzw = np.array(
        [0.0, 0.0, math.sin(yaw_rad / 2.0), math.cos(yaw_rad / 2.0)],
        dtype=np.float64,
    )
    return EgomotionState(
        pose=spt.RigidTransform.from_components(
            rotation=spt.Rotation.from_quat(np.repeat(quat_xyzw[None], len(timestamps_us), axis=0)),
            translation=translations_m,
        ),
        velocity=np.zeros((len(timestamps_us), 3), dtype=np.float64),
        acceleration=np.zeros((len(timestamps_us), 3), dtype=np.float64),
        curvature=np.zeros((len(timestamps_us), 1), dtype=np.float64),
    ).create_interpolator(timestamps_us)


def _record(timestamps_us: list[int], clip_id: str = "clip_a") -> OpenLoopTrajectoryRecord:
    """Create a valid open-loop trajectory record."""
    horizon = len(timestamps_us)
    return OpenLoopTrajectoryRecord(
        clip_id=clip_id,
        eval_timestamp_us=100,
        trajectory_frame_timestamp_us=100,
        timestamps_us=torch.tensor(timestamps_us, dtype=torch.int64),
        plan_xyz_rig_m=torch.zeros((horizon, 3), dtype=torch.float32),
        plan_quat_rig_wxyz=torch.ones((horizon, 4), dtype=torch.float32),
    )


def _obstacle_df(center_x: list[float]) -> pd.DataFrame:
    """Create one obstacle track in timestamp-local rig frames."""
    return pd.DataFrame(
        {
            "timestamp_us": [100, 200],
            "source": ["test", "test"],
            "track_id": ["obstacle_a", "obstacle_a"],
            "center_x": center_x,
            "center_y": [0.0, 0.0],
            "center_z": [0.0, 0.0],
            "size_x": [4.0, 6.0],
            "size_y": [2.0, 3.0],
            "size_z": [1.5, 2.5],
            "orientation_x": [0.0, 0.0],
            "orientation_y": [0.0, 0.0],
            "orientation_z": [0.0, 0.0],
            "orientation_w": [1.0, 1.0],
            "label_class": ["automobile", "automobile"],
            "reference_frame": ["rig", "rig"],
            "reference_frame_timestamp_us": [100, 200],
        }
    )


def test_open_loop_ground_truth_future_xyz_rig_m_transforms_to_current_rig_frame() -> None:
    """Future world positions are transformed into the eval-time rig frame."""
    egomotion = _egomotion(
        np.array([100, 200], dtype=np.int64),
        np.array([[10.0, 0.0, 0.0], [10.0, 1.0, 0.0]], dtype=np.float64),
        yaw_rad=math.pi / 2.0,
    )
    record = _record([100, 200])

    ground_truth = OpenLoopGroundTruth(_FakeDataset(egomotion=egomotion))
    gt_future_xyz_rig_m = ground_truth.future_xyz_rig_m(record)

    torch.testing.assert_close(
        gt_future_xyz_rig_m,
        torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        ),
        atol=1e-6,
        rtol=1e-6,
    )


def test_open_loop_ground_truth_future_xyz_rig_m_reports_incomplete_horizon() -> None:
    """Requests beyond egomotion timestamps raise a metric-specific horizon error."""
    egomotion = _egomotion(
        np.array([100, 200], dtype=np.int64),
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
    )
    record = _record([100, 300])

    ground_truth = OpenLoopGroundTruth(_FakeDataset(egomotion=egomotion))

    with pytest.raises(GroundTruthHorizonError, match="outside egomotion range"):
        ground_truth.future_xyz_rig_m(record)


def test_ground_truth_uses_declared_frame_instead_of_manifest_time():
    """Changing observation identity must not move the frame used to score the trajectory."""
    egomotion = _egomotion(
        np.array([100, 200], dtype=np.int64),
        np.array([[10.0, 0, 0], [12.0, 0, 0]], dtype=np.float64),
    )
    ground_truth = OpenLoopGroundTruth(
        _FakeDataset(egomotion=egomotion, obstacle_df=_obstacle_df([1.0, 2.0]))
    )
    record = _record([100, 200])
    delayed = replace(record, eval_timestamp_us=150)
    torch.testing.assert_close(
        ground_truth.future_xyz_rig_m(record), ground_truth.future_xyz_rig_m(delayed)
    )
    np.testing.assert_allclose(
        ground_truth.obstacle_future_tracks(record)[0].tf_rig_obstacle.translation,
        ground_truth.obstacle_future_tracks(delayed)[0].tf_rig_obstacle.translation,
    )


def test_open_loop_ground_truth_obstacle_tracks_transform_to_eval_time_rig_frame() -> None:
    """Obstacle labels are transformed through world into the eval-time rig frame."""
    egomotion = _egomotion(
        np.array([100, 200], dtype=np.int64),
        np.array([[10.0, 0.0, 0.0], [12.0, 0.0, 0.0]], dtype=np.float64),
    )

    ground_truth = OpenLoopGroundTruth(
        _FakeDataset(egomotion=egomotion, obstacle_df=_obstacle_df([1.0, 2.0]))
    )
    tracks = ground_truth.obstacle_future_tracks(_record([100, 200]))

    assert len(tracks) == 1
    np.testing.assert_array_equal(tracks[0].future_indices, np.array([0, 1], dtype=np.int64))
    np.testing.assert_array_equal(tracks[0].timestamps_us, np.array([100, 200], dtype=np.int64))
    np.testing.assert_allclose(
        tracks[0].tf_rig_obstacle.translation,
        np.array([[1.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float64),
    )
    np.testing.assert_allclose(
        tracks[0].size_lwh_m,
        np.array([[4.0, 2.0, 1.5], [6.0, 3.0, 2.5]], dtype=np.float32),
    )


def test_open_loop_ground_truth_reports_missing_obstacles() -> None:
    """Unavailable obstacle labels are reported by the ground-truth loader."""
    egomotion = _egomotion(
        np.array([100, 200], dtype=np.int64),
        np.zeros((2, 3), dtype=np.float64),
    )

    ground_truth = OpenLoopGroundTruth(_FakeDataset(egomotion=egomotion, has_obstacles=False))

    with pytest.raises(GroundTruthFeatureUnavailableError, match="obstacle.offline"):
        ground_truth.obstacle_future_tracks(_record([100, 200]))


def test_open_loop_ground_truth_lazy_loads_vehicle_dimensions_without_egomotion() -> None:
    """Vehicle dimensions are cached without loading unrelated clip features."""

    class FakeDataset:
        """Dataset with observable feature loads."""

        def __init__(self) -> None:
            """Store fake feature load history."""
            self.feature_loads: list[str] = []

        def get_clip_feature(self, clip_id: str, feature: str):
            """Return requested fake features."""
            assert clip_id == "clip_a"
            self.feature_loads.append(feature)
            if feature == "vehicle_dimensions":
                return pd.Series({"length": 4.0, "width": 2.0})
            raise AssertionError(f"Unexpected feature load: {feature}")

    dataset = FakeDataset()
    ground_truth = OpenLoopGroundTruth(dataset)

    first_dimensions = ground_truth.vehicle_dimensions(_record([100, 200]))
    second_dimensions = ground_truth.vehicle_dimensions(_record([100, 200]))

    pd.testing.assert_series_equal(first_dimensions, pd.Series({"length": 4.0, "width": 2.0}))
    pd.testing.assert_series_equal(second_dimensions, first_dimensions)
    assert dataset.feature_loads == ["vehicle_dimensions"]


def test_open_loop_ground_truth_reuses_obstacle_tracks_until_clip_eviction() -> None:
    """Obstacle interpolators are cached by clip and evicted by LRU order."""
    egomotion = _egomotion(
        np.array([100, 200], dtype=np.int64),
        np.zeros((2, 3), dtype=np.float64),
    )

    class FakeDataset:
        """Dataset with two clips and observable obstacle loads."""

        def __init__(self) -> None:
            """Store fake feature payloads."""
            self.obstacle_loads: list[str] = []
            self.feature_presence = pd.DataFrame(
                [
                    {"clip_id": "clip_a", "obstacle.offline": True},
                    {"clip_id": "clip_b", "obstacle.offline": True},
                ]
            ).set_index("clip_id", drop=False)

        def get_clip_feature(self, clip_id: str, feature: str):
            """Return requested fake features."""
            if feature == "egomotion":
                return egomotion
            if feature == "obstacle.offline":
                self.obstacle_loads.append(clip_id)
                return {"obstacle.offline": _obstacle_df([1.0, 2.0])}
            raise KeyError(feature)

    dataset = FakeDataset()
    ground_truth = OpenLoopGroundTruth(dataset, clip_cache_size=1)

    ground_truth.obstacle_future_tracks(_record([100, 200], clip_id="clip_a"))
    ground_truth.obstacle_future_tracks(_record([100, 200], clip_id="clip_a"))
    ground_truth.obstacle_future_tracks(_record([100, 200], clip_id="clip_b"))
    ground_truth.obstacle_future_tracks(_record([100, 200], clip_id="clip_a"))

    assert dataset.obstacle_loads == ["clip_a", "clip_b", "clip_a"]
