# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summary validity and mixed closed-loop artifact behavior."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from halos_safe.schema.closed_loop_eval import (
    CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA,
    ClosedLoopMetricRecord,
)


def test_summary_only_round_trip_preserves_uncertainty(tmp_path):
    """Missing binary decisions survive serialization without becoming negatives."""
    record = ClosedLoopMetricRecord(
        source_run_uuid="run",
        scene_key="scene",
        rollout_id="session",
        clip_id="clip",
        usdz_uuid="artifact",
        recording_start_timestamp_us=0,
        recording_end_timestamp_us=1000000,
        takeover_timestamp_us=100,
        timestamps_us=torch.empty(0, dtype=torch.int64),
        metrics={},
        valid={},
        summaries={"collision": float("nan"), "parsed": 1.0},
        summary_valid={"collision": False, "parsed": True},
        extras={"decision": "uncertain"},
    )
    path = tmp_path / "metrics.pt"
    CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA.save_shard(path, 0, 0, [record])
    restored = CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA.load_shard(path).records[0]
    assert np.isnan(restored.summaries["collision"])
    assert restored.summary_valid == {"collision": False, "parsed": True}
    assert restored.extras["decision"] == "uncertain"
    with pytest.raises(ValueError, match="NaN"):
        replace(record, summary_valid={"collision": True, "parsed": True}).validate()
    with pytest.raises(ValueError, match="timestamps"):
        replace(record, timestamps_us=torch.tensor([101])).validate()
    with pytest.raises(ValueError, match="summary"):
        replace(record, summary_valid={}).validate()


def test_combined_record_allows_infinite_ttc_and_rejects_empty_result():
    """Time-series and summary validity are independent, and infinity is meaningful."""
    record = ClosedLoopMetricRecord(
        source_run_uuid="run",
        scene_key="scene",
        rollout_id="session",
        clip_id="clip",
        usdz_uuid="artifact",
        recording_start_timestamp_us=0,
        recording_end_timestamp_us=1000000,
        takeover_timestamp_us=100,
        timestamps_us=torch.tensor([101]),
        metrics={"ttc": torch.tensor([float("inf")])},
        valid={"ttc": torch.tensor([True])},
        summaries={"minimum": float("inf")},
        summary_valid={"minimum": True},
    )
    record.validate()
    with pytest.raises(ValueError, match="series or summary"):
        replace(
            record,
            timestamps_us=torch.empty(0, dtype=torch.int64),
            metrics={},
            valid={},
            summaries={},
            summary_valid={},
        ).validate()


def test_builder_combines_summary_only_and_timestamped_metrics():
    """Rollout judgments can share a record with TTC without manufacturing a timestamp grid."""
    from test_constant_velocity_ttc import _log

    from halos_safe.evaluators.closed_loop.metrics.base import ClosedLoopMetricResult
    from halos_safe.evaluators.closed_loop.metrics.constant_velocity_ttc import (
        ConstantVelocityTTC,
    )
    from halos_safe.evaluators.closed_loop.runner import build_metric_record

    class Judgment:
        """Supply a complete rollout judgment independently of a dense timestamp grid."""

        def compute(self, log):
            """Return only an explicitly valid scalar judgment."""
            return ClosedLoopMetricResult(
                timestamps_us=np.empty(0, dtype=np.int64),
                values={},
                valid=np.empty(0, dtype=bool),
                summaries={"confirmed": 1.0},
                summary_valid={"confirmed": True},
            )

    log = _log()
    summary = build_metric_record("run", log, {"judge": Judgment()})
    assert summary.timestamps_us.numel() == 0
    combined = build_metric_record("run", log, {"judge": Judgment(), "ttc": ConstantVelocityTTC()})
    assert combined.timestamps_us.tolist() == [300000, 400000]
    assert combined.summaries["judge/confirmed"] == 1.0
    assert combined.summary_valid["judge/confirmed"]
    assert combined.summaries["ttc/min_ttc_s"] == pytest.approx(2.8)
