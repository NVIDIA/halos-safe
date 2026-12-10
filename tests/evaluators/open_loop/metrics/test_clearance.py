# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for planned-trajectory clearance against recorded obstacle boxes."""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import scipy.spatial.transform as spt
import torch
from physical_ai_av.egomotion import EgomotionState

from halos_safe.evaluators.open_loop.ground_truth import OpenLoopGroundTruth
from halos_safe.evaluators.open_loop.metrics.clearance import MinimumClearance
from halos_safe.schema.open_loop import OpenLoopTrajectoryRecord


class _Dataset:
    """Provide in-memory PAI features to the real ground-truth interpolator."""

    def __init__(
        self, obstacles, end_s=6.4, rear_axle_offset=0.0, has_obstacles=True, ego_speed=0.0
    ):
        """Build recorded ego motion, dimensions and obstacle labels."""
        self.obstacles = obstacles
        self.feature_presence = pd.DataFrame(
            {"obstacle.offline": [has_obstacles]}, index=["clip_a"]
        )
        self.dimensions = pd.Series(
            {
                "length": 4.0,
                "width": 2.0,
                "height": 1.5,
                "rear_axle_to_bbox_center": rear_axle_offset,
            }
        )
        self.egomotion = EgomotionState(
            pose=spt.RigidTransform.from_components(
                rotation=spt.Rotation.identity(2),
                translation=np.array([[0, 0, 0], [ego_speed * end_s, 0, 0]], dtype=float),
            ),
            velocity=np.zeros((2, 3)),
            acceleration=np.zeros((2, 3)),
            curvature=np.zeros((2, 1)),
        ).create_interpolator(np.array([0, round(end_s * 1e6)], dtype=np.int64))

    def get_clip_feature(self, clip_id, feature):
        """Return recorded features without mocking ground-truth transformations."""
        assert clip_id == "clip_a"
        return {
            "egomotion": self.egomotion,
            "vehicle_dimensions": self.dimensions,
            "obstacle.offline": {"obstacle.offline": self.obstacles},
        }[feature]


def _record(times_s=(1, 2, 3, 4, 6.4), yaw=0.0):
    """Build a stationary plan with explicit future waypoint times."""
    quaternions = np.tile([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)], (len(times_s), 1))
    return OpenLoopTrajectoryRecord(
        clip_id="clip_a",
        eval_timestamp_us=0,
        trajectory_frame_timestamp_us=0,
        timestamps_us=torch.tensor([round(t * 1e6) for t in times_s], dtype=torch.int64),
        plan_xyz_rig_m=torch.zeros((len(times_s), 3), dtype=torch.float32),
        plan_quat_rig_wxyz=torch.tensor(quaternions[:, [3, 0, 1, 2]], dtype=torch.float32),
    )


def _obstacles(times_s, centers, yaw=0.0, length=4.0, width=2.0, track="obstacle_a"):
    """Build one oriented obstacle track in timestamp-local rig frames."""
    count = len(times_s)
    quaternions = np.tile([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)], (count, 1))
    return pd.DataFrame(
        {
            "timestamp_us": [round(t * 1e6) for t in times_s],
            "reference_frame_timestamp_us": [round(t * 1e6) for t in times_s],
            "reference_frame": "rig",
            "track_id": track,
            "center_x": [center[0] for center in centers],
            "center_y": [center[1] for center in centers],
            "center_z": 0.0,
            "orientation_x": quaternions[:, 0],
            "orientation_y": quaternions[:, 1],
            "orientation_z": quaternions[:, 2],
            "orientation_w": quaternions[:, 3],
            "size_x": length,
            "size_y": width,
            "size_z": 1.5,
        }
    )


@pytest.fixture
def metric():
    """Score the five requested horizons together."""
    return MinimumClearance(horizons_s=[1, 2, 3, 4, 6.4])


@pytest.mark.parametrize(
    "center,yaw,length,width,expected",
    [
        ((10, 0), 0, 4, 2, 6.0),
        ((5, 5), 0, 4, 2, math.sqrt(10)),
        ((3, 0), 0, 4, 2, 0.0),
        ((4, 0), 0, 4, 2, 0.0),
        ((0, 0), 0, 1, 1, 0.0),
        ((0, 0), math.pi / 2, 4, 0.25, 0.0),
        ((7, 0), math.pi / 4, 4, 2, 5 - 3 / math.sqrt(2)),
    ],
)
def test_clearance_measures_box_gap_including_rotation_and_overlap(
    metric, center, yaw, length, width, expected
):
    """Use Euclidean footprint separation rather than center or axis-projection distances."""
    obstacles = _obstacles([0, 6.4], [center, center], yaw, length, width)
    values = metric.compute(_record(), OpenLoopGroundTruth(_Dataset(obstacles)))
    assert list(values.values()) == pytest.approx([expected] * 5, abs=1e-5)


def test_clearance_reduces_all_waypoints_inside_each_horizon(metric):
    """An earlier close pass remains the minimum even after the obstacle moves away."""
    times = [0, 1, 2, 3, 4, 6.4]
    obstacles = _obstacles(times, [(10, 0), (5, 0), (9, 0), (3, 0), (8, 0), (10, 0)])
    values = metric.compute(_record(), OpenLoopGroundTruth(_Dataset(obstacles)))
    assert values == pytest.approx({"1s": 1, "2s": 1, "3s": 0, "4s": 0, "6_4s": 0})


def test_clearance_uses_the_planned_ego_motion(metric):
    """A moving plan approaches a stationary obstacle using its own predicted positions."""
    record = replace(
        _record(),
        plan_xyz_rig_m=torch.tensor(
            [[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [6.4, 0, 0]], dtype=torch.float32
        ),
    )
    ground_truth = OpenLoopGroundTruth(_Dataset(_obstacles([0, 6.4], [(10, 0), (10, 0)])))
    assert list(metric.compute(record, ground_truth).values()) == pytest.approx([5, 4, 3, 2, 0])


def test_clearance_uses_nearest_obstacle_independent_of_track_order(metric):
    """The nearest labeled obstacle determines clearance regardless of track identity."""
    far = _obstacles([0, 6.4], [(10, 0), (10, 0)], track="a_far")
    near = _obstacles([0, 6.4], [(5, 0), (5, 0)], track="z_near")
    ground_truth = OpenLoopGroundTruth(_Dataset(pd.concat([far, near], ignore_index=True)))
    assert list(metric.compute(_record(), ground_truth).values()) == pytest.approx([1] * 5)


@pytest.mark.parametrize("yaw,offset,expected", [(0, 1, 3), (math.pi / 2, 0, 5)])
def test_clearance_respects_ego_orientation_and_rear_axle_offset(metric, yaw, offset, expected):
    """Rig-origin plans are translated and rotated into actual ego footprints."""
    ground_truth = OpenLoopGroundTruth(
        _Dataset(_obstacles([0, 6.4], [(8, 0), (8, 0)]), rear_axle_offset=offset)
    )
    assert list(metric.compute(_record(yaw=yaw), ground_truth).values()) == pytest.approx(
        [expected] * 5, abs=1e-5
    )


def test_clearance_matches_logged_obstacle_motion_in_the_planning_frame(metric):
    """Recorded ego motion must not drag obstacle labels along the hypothetical plan."""
    obstacles = _obstacles([0, 1, 2], [(20, 0), (10, 0), (0, 0)])
    ground_truth = OpenLoopGroundTruth(_Dataset(obstacles, end_s=2, ego_speed=10))
    values = metric.compute(_record(), ground_truth)
    assert values["1s"] == pytest.approx(16)
    assert values["2s"] == pytest.approx(16)
    assert all(math.isnan(values[key]) for key in ["3s", "4s", "6_4s"])


def test_clearance_horizon_uses_planning_origin_and_includes_boundary(metric):
    """A delayed manifest timestamp must not include a close pass beyond the plan horizon."""
    times = [0, 1, 1.02, 2, 3, 4, 6.4]
    centers = [(8, 0), (8, 0), (3, 0), (8, 0), (8, 0), (8, 0), (8, 0)]
    ground_truth = OpenLoopGroundTruth(_Dataset(_obstacles(times, centers)))
    record = _record(times[1:])
    delayed = replace(record, eval_timestamp_us=25_000)
    original = metric.compute(record, ground_truth)
    assert metric.compute(delayed, ground_truth) == original
    assert original == pytest.approx({"1s": 4, "2s": 0, "3s": 0, "4s": 0, "6_4s": 0})


def test_clearance_preserves_short_horizons_when_later_ground_truth_is_unavailable(metric):
    """Incomplete 6.4-second coverage does not erase valid one- and two-second metrics."""
    obstacles = _obstacles([0, 1, 2], [(8, 0), (8, 0), (6, 0)])
    values = metric.compute(_record(), OpenLoopGroundTruth(_Dataset(obstacles, end_s=2)))
    assert values["1s"] == pytest.approx(4)
    assert values["2s"] == pytest.approx(2)
    assert all(math.isnan(values[key]) for key in ["3s", "4s", "6_4s"])


def test_clearance_preserves_short_horizons_for_a_shorter_plan(metric):
    """Short predictions score supported prefixes and leave longer horizons unavailable."""
    ground_truth = OpenLoopGroundTruth(_Dataset(_obstacles([0, 6.4], [(8, 0), (8, 0)])))
    values = metric.compute(_record([1, 2]), ground_truth)
    assert values["1s"] == pytest.approx(4)
    assert values["2s"] == pytest.approx(4)
    assert all(math.isnan(values[key]) for key in ["3s", "4s", "6_4s"])


def test_clearance_indexes_a_track_that_appears_after_the_first_waypoint(metric):
    """Track visibility selects matching plan poses without extrapolating absent actors."""
    record = replace(
        _record(),
        plan_xyz_rig_m=torch.tensor(
            [[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [6.4, 0, 0]], dtype=torch.float32
        ),
    )
    ground_truth = OpenLoopGroundTruth(_Dataset(_obstacles([2, 6.4], [(8, 0), (8, 0)])))
    assert list(metric.compute(record, ground_truth).values()) == pytest.approx(
        [float("inf"), 2, 1, 0, 0]
    )


def test_clearance_batches_tracks_with_different_lifetimes(metric):
    """Actors appearing and disappearing use the right timestamps in the packed reduction."""
    record = replace(
        _record(),
        plan_xyz_rig_m=torch.tensor(
            [[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [6.4, 0, 0]], dtype=torch.float32
        ),
    )
    far = _obstacles([0, 6.4], [(15, 0), (15, 0)], track="far")
    near = _obstacles([2, 3], [(8, 0), (8, 0)], track="near")
    ground_truth = OpenLoopGroundTruth(_Dataset(pd.concat([near, far], ignore_index=True)))
    assert list(metric.compute(record, ground_truth).values()) == pytest.approx([10, 2, 1, 1, 1])


def test_clearance_supports_a_nonzero_planning_origin(metric):
    """Horizon selection is relative to the planning origin on the clip clock."""
    record = _record()
    record = replace(
        record,
        eval_timestamp_us=1_025_000,
        trajectory_frame_timestamp_us=1_000_000,
        timestamps_us=record.timestamps_us + 1_000_000,
    )
    ground_truth = OpenLoopGroundTruth(_Dataset(_obstacles([1, 7.4], [(8, 0), (8, 0)]), end_s=7.4))
    assert list(metric.compute(record, ground_truth).values()) == pytest.approx([4] * 5)


def test_clearance_distinguishes_no_obstacles_from_unavailable_labels(metric):
    """Known empty space is infinite clearance; missing labels leave clearance unknown."""
    empty = OpenLoopGroundTruth(_Dataset(pd.DataFrame()))
    missing = OpenLoopGroundTruth(_Dataset(pd.DataFrame(), has_obstacles=False))
    assert all(math.isinf(value) for value in metric.compute(_record(), empty).values())
    assert all(math.isnan(value) for value in metric.compute(_record(), missing).values())


def test_clearance_accepts_horizons_between_waypoint_times():
    """A horizon need not coincide with a waypoint to score its sampled prefix."""
    obstacles = _obstacles([0, 1, 2, 3, 6.4], [(10, 0), (9, 0), (5, 0), (3, 0), (3, 0)])
    ground_truth = OpenLoopGroundTruth(_Dataset(obstacles))
    values = MinimumClearance(horizons_s=[1.5, 2.5]).compute(_record(), ground_truth)
    assert values == pytest.approx({"1_5s": 5, "2_5s": 1})


def test_clearance_returns_unknown_for_an_empty_plan(metric):
    """No forecast waypoints cannot establish clearance even with available empty labels."""
    empty = OpenLoopGroundTruth(_Dataset(pd.DataFrame()))
    assert all(math.isnan(value) for value in metric.compute(_record([]), empty).values())


@pytest.mark.parametrize("horizons", [[], [0], [-1], [float("nan")], [float("inf")], [1, 1]])
def test_clearance_rejects_invalid_horizons(horizons):
    """Invalid or duplicate horizons cannot define distinct clearance intervals."""
    with pytest.raises(ValueError, match="horizon"):
        MinimumClearance(horizons_s=horizons)


def test_clearance_rejects_out_of_order_waypoints(metric):
    """Prefix reduction requires increasing waypoint timestamps."""
    ground_truth = OpenLoopGroundTruth(_Dataset(pd.DataFrame()))
    with pytest.raises(ValueError, match="timestamps"):
        metric.compute(_record([2, 1]), ground_truth)
