# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analytic collision cases and causal motion estimates for closed-loop TTC."""

from dataclasses import replace

import numpy as np
import pytest

from halos_safe.evaluators.closed_loop.asl import ClosedLoopLog
from halos_safe.evaluators.closed_loop.metrics.constant_velocity_ttc import (
    ConstantVelocityTTC,
    swept_box_ttc,
)


@pytest.mark.parametrize(
    "position, velocity, yaw, expected",
    [
        ([20, 0], [-5, 0], 0, 1.6),
        ([20, 0], [5, 0], 0, float("inf")),
        ([20, 0], [0, 0], 0, 3.2),
        ([10, 10], [0, -5], np.pi / 2, 1.4),
        ([0, 0], [0, 0], 0, 0),
        ([20, 3], [-5, 0], 0, float("inf")),
        ([20, 2], [-5, 0], 0, 1.6),
        ([0, 30], [0, 0], np.pi / 2, float("inf")),
    ],
)
def test_swept_rectangles(position, velocity, yaw, expected):
    """Moving oriented footprints collide at analytic continuous times."""
    result = swept_box_ttc(
        np.zeros(2),
        np.array([5.0, 0]),
        0.0,
        np.array([4.0, 2]),
        np.array(position),
        np.array(velocity),
        yaw,
        np.array([4.0, 2]),
        10.0,
    )
    assert result == pytest.approx(expected)


def test_swept_ttc_is_independent_of_world_origin_and_heading():
    """A global rigid transform preserves the collision time for crossing boxes."""
    theta = 0.723
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    offset = np.array([100000.0, -20000.0])
    ttc = swept_box_ttc(
        offset,
        rotation @ [5, 0],
        theta,
        np.array([4, 2]),
        offset + rotation @ [10, 10],
        rotation @ [0, -5],
        theta + np.pi / 2,
        np.array([4, 2]),
        10,
    )
    assert ttc == pytest.approx(1.4)


def _log():
    """Create irregularly timed poses for ego approaching a stationary vehicle."""
    times = np.array([0, 100000, 300000, 400000])
    positions = np.zeros((4, 2, 3))
    positions[:, 0, 0] = times * 1e-6 * 5
    positions[:, 1, 0] = 20
    return ClosedLoopLog(
        scene_key="clipgt-test@t0=AUTO",
        clip_id="test",
        usdz_uuid="artifact",
        recording_start_timestamp_us=0,
        recording_end_timestamp_us=1000000,
        rollout_id="session",
        takeover_timestamp_us=100000,
        control_timestep_us=100000,
        timestamps_us=times,
        actor_ids=("EGO", "other"),
        positions_m=positions,
        yaw_rad=np.zeros((4, 2)),
        dimensions_m=np.array([[4, 2, 2], [4, 2, 2]]),
        present=np.ones((4, 2), dtype=bool),
    )


def test_ttc_uses_past_motion_and_excludes_warmup():
    """Actual deltas determine velocity; changing future poses leaves earlier TTC unchanged."""
    log = _log()
    result = ConstantVelocityTTC().compute(log)
    assert result.timestamps_us.tolist() == [300000, 400000]
    np.testing.assert_allclose(result.values["ttc_s"], [2.9, 2.8])
    assert result.valid.tolist() == [True, True]
    changed = log.positions_m.copy()
    changed[-1, 1, 0] = 200
    other_result = ConstantVelocityTTC().compute(replace(log, positions_m=changed))
    assert other_result.values["ttc_s"][0] == result.values["ttc_s"][0]
    assert result.extras["actor_ids"] == ["other", "other"]


def test_missing_motion_is_invalid_but_current_overlap_is_known():
    """An appearing actor has unknown velocity, unless it already overlaps ego."""
    log = _log()
    present = log.present.copy()
    present[1, 1] = False
    result = ConstantVelocityTTC().compute(replace(log, present=present))
    assert not result.valid[0]
    assert np.isnan(result.values["ttc_s"][0])
    positions = log.positions_m.copy()
    positions[2, 1] = positions[2, 0]
    result = ConstantVelocityTTC().compute(replace(log, present=present, positions_m=positions))
    assert result.valid[0]
    assert result.values["ttc_s"][0] == 0


def test_horizon_stale_history_and_vertical_separation():
    """Horizon clipping, stale state, and nonoverlapping height have explicit semantics."""
    log = _log()
    result = ConstantVelocityTTC(horizon_s=1).compute(log)
    assert np.isinf(result.values["ttc_s"]).all()
    assert ConstantVelocityTTC(max_history_gap_s=0.15).compute(log).valid.tolist() == [False, True]
    positions = log.positions_m.copy()
    positions[:, 1, 2] = 10
    result = ConstantVelocityTTC().compute(replace(log, positions_m=positions))
    assert np.isinf(result.values["ttc_s"]).all()


def test_no_other_actors_and_no_scored_states():
    """Empty surroundings are safe; an empty controlled interval has no valid coverage."""
    log = _log()
    present = log.present.copy()
    present[:, 1] = False
    result = ConstantVelocityTTC().compute(replace(log, present=present))
    assert result.valid.all()
    assert np.isinf(result.summaries["min_ttc_s"])
    empty = ConstantVelocityTTC().compute(replace(log, takeover_timestamp_us=500000))
    assert empty.timestamps_us.size == 0
    assert np.isnan(empty.summaries["min_ttc_s"])
    assert empty.summaries["valid_fraction"] == 0
