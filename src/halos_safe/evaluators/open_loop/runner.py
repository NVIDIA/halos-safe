# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run open-loop metric computation over trajectory artifacts."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from halos_safe.data_utils.physical_ai_av import LocalPhysicalAIDataset
from halos_safe.evaluators.open_loop.ground_truth import OpenLoopGroundTruth
from halos_safe.evaluators.open_loop.metrics.base import OpenLoopMetric
from halos_safe.runners.open_loop.manifest import shard_manifest_by_clip
from halos_safe.runtime.distributed import resolve_distributed_context
from halos_safe.runtime.evaluation_metadata import write_evaluation_metadata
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

logger = logging.getLogger(__name__)


def run_open_loop_metrics(config: DictConfig) -> None:
    """Compute resumable metrics with periodic progress reporting."""
    context = resolve_distributed_context()
    torch.set_num_threads(int(config.runtime.cpu_threads))
    if torch.get_num_interop_threads() != int(config.runtime.cpu_interop_threads):
        torch.set_num_interop_threads(int(config.runtime.cpu_interop_threads))
    logger.info(
        "Rank %d CPU threads: intra_op=%d inter_op=%d",
        context.rank,
        torch.get_num_threads(),
        torch.get_num_interop_threads(),
    )
    progress_interval_s = float(config.runtime.progress_interval_s)
    if progress_interval_s <= 0:
        raise ValueError("progress_interval_s must be positive")
    metrics = _instantiate_metrics(config.metrics)
    trajectory_reader = ShardedArtifactReader(
        config.source_output_dir,
        schema=OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
    )
    source_index = trajectory_reader.index
    local_index = shard_manifest_by_clip(source_index, context.rank, context.world_size)

    output_dir = Path(config.output_dir)
    writer = ShardedArtifactWriter(
        output_dir,
        rank=context.rank,
        world_size=context.world_size,
        records_per_shard=int(config.artifacts.records_per_shard),
        resume=bool(config.runtime.resume),
        schema=OPEN_LOOP_METRIC_ARTIFACT_SCHEMA,
        flush_interval_s=float(config.artifacts.flush_interval_s),
    )
    source_metadata = Path(config.source_output_dir) / "evaluation_metadata.json"
    write_evaluation_metadata(
        output_dir,
        {
            "workflow": "open_loop_metrics",
            "source_output_dir": str(config.source_output_dir),
            "source_evaluation": (
                json.loads(source_metadata.read_text()) if source_metadata.exists() else None
            ),
            "metrics": OmegaConf.to_container(config.metrics, resolve=True),
        },
        context.rank,
    )
    identity_columns = list(writer.identity_columns)
    local_keys = set(local_index[identity_columns].itertuples(index=False, name=None))
    stale_completed_keys = writer.completed_keys - local_keys
    if stale_completed_keys:
        raise ValueError(
            "Existing metric shards contain rows not assigned to this rank in the "
            f"current source index: {sorted(stale_completed_keys)[:10]}."
        )
    if writer.completed_keys:
        keep_rows = [
            row_key not in writer.completed_keys
            for row_key in local_index[identity_columns].itertuples(
                index=False,
                name=None,
            )
        ]
        local_index = local_index.loc[keep_rows].reset_index(drop=True)
        logger.info(
            "Rank %d/%d skipping %d rows already present in existing metric shards.",
            context.rank,
            context.world_size,
            len(writer.completed_keys),
        )
    logger.info(
        "Rank %d/%d computing metrics for %d rows from %d trajectory rows.",
        context.rank,
        context.world_size,
        len(local_index),
        len(source_index),
    )
    if local_index.empty:
        writer.write_index()
        if context.world_size == 1:
            merge_sharded_result_indices(
                output_dir,
                OPEN_LOOP_METRIC_ARTIFACT_SCHEMA,
                world_size=context.world_size,
            )
        return

    started = last_progress = perf_counter()
    completed = 0
    dataset = None
    try:
        logger.info("Rank %d opening PAI dataset", context.rank)
        dataset = LocalPhysicalAIDataset(
            config.dataset.dataset_dir,
            clip_feature_cache_size=int(config.dataset.clip_feature_cache_size),
        )
        ground_truth = OpenLoopGroundTruth(dataset)
        for _, index_row in local_index.iterrows():
            trajectory_record = trajectory_reader.get(index_row)
            record = build_metric_record(trajectory_record, metrics, ground_truth)
            writer.append(record)
            completed += 1
            now = perf_counter()
            if completed == 1 or now - last_progress >= progress_interval_s:
                logger.info(
                    "Rank %d progress: completed=%d/%d persisted=%d elapsed_s=%.1f "
                    "records_per_s=%.4f",
                    context.rank,
                    completed,
                    len(local_index),
                    len(writer.completed_keys),
                    now - started,
                    completed / (now - started),
                )
                last_progress = now
    finally:
        try:
            # Persist completed rows even if a subsequent observation raises an exception.
            writer.flush()
            writer.write_index()
        finally:
            if dataset is not None:
                dataset.close()
    logger.info(
        "Rank %d finished: completed=%d elapsed_s=%.1f",
        context.rank,
        completed,
        perf_counter() - started,
    )
    if context.world_size == 1:
        merge_sharded_result_indices(
            output_dir,
            OPEN_LOOP_METRIC_ARTIFACT_SCHEMA,
            world_size=context.world_size,
        )


def build_metric_record(
    trajectory_record: OpenLoopTrajectoryRecord,
    metrics: Mapping[str, OpenLoopMetric],
    ground_truth: OpenLoopGroundTruth,
) -> OpenLoopMetricRecord:
    """Build the metric output record for one trajectory record."""
    return OpenLoopMetricRecord(
        clip_id=trajectory_record.clip_id,
        eval_timestamp_us=trajectory_record.eval_timestamp_us,
        metrics=_compute_metric_values(trajectory_record, metrics, ground_truth),
        extras={},
    )


def _compute_metric_values(
    trajectory_record: OpenLoopTrajectoryRecord,
    metrics: Mapping[str, OpenLoopMetric],
    ground_truth: OpenLoopGroundTruth,
) -> dict[str, float]:
    """Compute metrics and flatten compound metric results with slash names."""
    metric_values: dict[str, float] = {}
    for metric_name, metric in metrics.items():
        result = metric.compute(
            trajectory_record=trajectory_record,
            ground_truth=ground_truth,
        )
        if isinstance(result, dict):
            for submetric_name, value in result.items():
                metric_values[f"{metric_name}/{submetric_name}"] = value
        else:
            metric_values[metric_name] = result
    return metric_values


def _instantiate_metrics(metrics_config: DictConfig) -> dict[str, OpenLoopMetric]:
    """Instantiate configured open-loop metrics keyed by output metric name."""
    if not metrics_config:
        raise ValueError("Configure at least one metric under the top-level metrics key.")
    return {
        str(metric_name): instantiate(metric_config)
        for metric_name, metric_config in metrics_config.items()
    }
