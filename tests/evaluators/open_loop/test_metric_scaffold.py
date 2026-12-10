# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for open-loop metric runner scaffolding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from halos_safe.evaluators.open_loop import runner as runner_module
from halos_safe.runtime.sharded_artifacts import (
    ShardedArtifactReader,
    ShardedArtifactWriter,
    merge_sharded_result_indices,
)
from halos_safe.schema.open_loop import (
    OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
    OpenLoopTrajectoryRecord,
)
from halos_safe.schema.open_loop_eval import (
    OPEN_LOOP_METRIC_ARTIFACT_SCHEMA,
    OpenLoopMetricRecord,
)


def _trajectory_record(clip_id: str, timestamp_us: int) -> OpenLoopTrajectoryRecord:
    """Create a valid trajectory record for metric runner tests."""
    return OpenLoopTrajectoryRecord(
        clip_id=clip_id,
        eval_timestamp_us=timestamp_us,
        trajectory_frame_timestamp_us=timestamp_us,
        timestamps_us=torch.tensor([timestamp_us, timestamp_us + 100_000], dtype=torch.int64),
        plan_xyz_rig_m=torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [3.0, 4.0, 0.0],
            ],
            dtype=torch.float32,
        ),
        plan_quat_rig_wxyz=torch.ones((2, 4), dtype=torch.float32),
    )


def test_metric_schema_round_trip(tmp_path) -> None:
    """Metric shards save and load through the versioned metric schema."""
    path = tmp_path / "metrics.pt"
    record = OpenLoopMetricRecord(
        clip_id="clip_a",
        eval_timestamp_us=10,
        metrics={"distance_m": np.float32(1.5), "ttc_s": float("inf")},
        extras={"debug_tensor": torch.ones((1,), dtype=torch.float32)},
    )

    OPEN_LOOP_METRIC_ARTIFACT_SCHEMA.save_shard(
        path,
        rank=0,
        shard_id=0,
        records=[record],
    )
    loaded = OPEN_LOOP_METRIC_ARTIFACT_SCHEMA.load_shard(path)

    assert loaded.records[0].clip_id == "clip_a"
    assert loaded.records[0].metrics == {"distance_m": 1.5, "ttc_s": float("inf")}
    torch.testing.assert_close(
        loaded.records[0].extras["debug_tensor"],
        torch.ones((1,), dtype=torch.float32),
    )


def test_build_metric_record_flattens_compound_metric_results() -> None:
    """Metric dictionaries are flattened with slash-delimited output names."""

    class ScalarMetric:
        """Metric returning one scalar."""

        def compute(self, trajectory_record, ground_truth) -> float:
            """Return a scalar and validate call arguments."""
            assert trajectory_record.clip_id == "clip_a"
            assert ground_truth is None
            return 1.0

    class CompoundMetric:
        """Metric returning multiple scalars."""

        def compute(self, trajectory_record, ground_truth) -> dict[str, float]:
            """Return a compound metric result."""
            assert trajectory_record.eval_timestamp_us == 10
            assert ground_truth is None
            return {"ttc": 2.0, "kinetic_energy": 3.0}

    metric_record = runner_module.build_metric_record(
        _trajectory_record("clip_a", 10),
        {"scalar": ScalarMetric(), "hindsight_ttc": CompoundMetric()},
        None,
    )

    assert metric_record.metrics == {
        "scalar": 1.0,
        "hindsight_ttc/ttc": 2.0,
        "hindsight_ttc/kinetic_energy": 3.0,
    }


@pytest.mark.parametrize("interrupt", [False, True])
def test_metric_runner_reads_trajectory_index_and_writes_resumable_outputs(
    tmp_path,
    monkeypatch,
    interrupt,
) -> None:
    """Metric runner writes configured metric values for each trajectory record."""
    for env_name in [
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "SLURM_PROCID",
        "SLURM_NTASKS",
        "SLURM_LOCALID",
    ]:
        monkeypatch.delenv(env_name, raising=False)

    fake_datasets = []
    fail_second_record = interrupt

    class FakeDataset:
        """Fake PAI dataset used to keep runner tests data-free."""

        def __init__(self, dataset_dir, clip_feature_cache_size: int) -> None:
            """Capture dataset construction arguments."""
            self.dataset_dir = dataset_dir
            self.clip_feature_cache_size = clip_feature_cache_size
            self.closed = False
            fake_datasets.append(self)

        def close(self) -> None:
            """Record that the runner closed the dataset."""
            self.closed = True

    class FakeGroundTruth:
        """Fake ground-truth accessor used by configured ADE."""

        def __init__(self, dataset) -> None:
            """Capture the runner dataset."""
            self.dataset = dataset

        def future_xyz_rig_m(self, trajectory_record):
            """Return zero ground truth matching the predicted trajectory."""
            if fail_second_record and trajectory_record.clip_id == "clip_b":
                raise RuntimeError("simulated metric failure")
            return torch.zeros_like(trajectory_record.plan_xyz_rig_m)

    monkeypatch.setattr(runner_module, "LocalPhysicalAIDataset", FakeDataset)
    monkeypatch.setattr(runner_module, "OpenLoopGroundTruth", FakeGroundTruth)

    source_dir = tmp_path / "source"
    trajectory_writer = ShardedArtifactWriter(
        source_dir,
        rank=0,
        world_size=1,
        records_per_shard=1,
        resume=False,
        schema=OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
    )
    trajectory_writer.append(_trajectory_record("clip_a", 10))
    trajectory_writer.append(_trajectory_record("clip_b", 20))
    trajectory_writer.flush()
    trajectory_writer.write_index()
    merge_sharded_result_indices(
        source_dir,
        OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
        world_size=1,
    )

    metrics_dir = tmp_path / "metrics"
    config = OmegaConf.create(
        {
            "source_output_dir": str(source_dir),
            "output_dir": str(metrics_dir),
            "dataset": {
                "dataset_dir": str(tmp_path / "dataset"),
                "clip_feature_cache_size": 2,
            },
            "artifacts": {"records_per_shard": 128, "flush_interval_s": 1800},
            "runtime": {
                "resume": False,
                "cpu_threads": 1,
                "cpu_interop_threads": 1,
                "progress_interval_s": 60,
            },
            "metrics": {
                "ade": {
                    "_target_": (
                        "halos_safe.evaluators.open_loop.metrics.ade.AverageDisplacementError"
                    ),
                    "use_xy": True,
                }
            },
        }
    )

    if interrupt:
        with pytest.raises(RuntimeError, match="simulated metric failure"):
            runner_module.run_open_loop_metrics(config)
        partial = pd.read_parquet(metrics_dir / "rank=00000/result_index.parquet")
        assert list(partial["clip_id"]) == ["clip_a"]
        assert fake_datasets[0].closed
        fail_second_record = False
        config.runtime.resume = True
    runner_module.run_open_loop_metrics(config)

    metric_index = pd.read_parquet(metrics_dir / "result_index.parquet")
    assert list(metric_index["clip_id"]) == ["clip_a", "clip_b"]
    reader = ShardedArtifactReader(metrics_dir, schema=OPEN_LOOP_METRIC_ARTIFACT_SCHEMA)
    metric_records = [record for _, record in reader.iter_records()]
    assert [(record.clip_id, record.eval_timestamp_us) for record in metric_records] == [
        ("clip_a", 10),
        ("clip_b", 20),
    ]
    assert [record.metrics for record in metric_records] == [{"ade": 2.5}, {"ade": 2.5}]
    assert fake_datasets[0].closed

    metric_shards_before_resume = sorted(
        path.name for path in (metrics_dir / "rank=00000").glob("*.pt")
    )
    config.runtime.resume = True
    runner_module.run_open_loop_metrics(config)

    metric_shards_after_resume = sorted(
        path.name for path in (metrics_dir / "rank=00000").glob("*.pt")
    )
    assert metric_shards_after_resume == metric_shards_before_resume
    assert len(fake_datasets) == (2 if interrupt else 1)
    assert (metrics_dir / "evaluation_metadata.json").is_file()
    config.metrics.ade.use_xy = False
    with pytest.raises(ValueError, match="evaluation metadata"):
        runner_module.run_open_loop_metrics(config)
