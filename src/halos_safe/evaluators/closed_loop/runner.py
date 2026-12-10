# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compute resumable metrics over completed AlpaSim ASL rollouts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from halos_safe.evaluators.closed_loop.asl import ClosedLoopLog, load_asl
from halos_safe.evaluators.closed_loop.metrics.base import ClosedLoopMetric
from halos_safe.runners.closed_loop.campaigns import campaign_dirs
from halos_safe.runtime.distributed import resolve_distributed_context
from halos_safe.runtime.evaluation_metadata import write_evaluation_metadata
from halos_safe.runtime.sharded_artifacts import (
    ShardedArtifactWriter,
    merge_sharded_result_indices,
)
from halos_safe.schema.closed_loop_eval import (
    CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA,
    ClosedLoopMetricRecord,
)

logger = logging.getLogger(__name__)


def discover_rollouts(source_run_dirs: Sequence[str]) -> tuple[pd.DataFrame, list[dict]]:
    """Index completed AlpaSim campaigns using the aggregate run identity.

    AlpaSim aggregation combines task UUIDs into a campaign hash. Use that identity
    for both TTC records and AlpaSim scalar joins; task identities remain provenance.
    Scoring failures still have valid rollouts. Execution failures have an error
    metric and are retained separately alongside scene-materialization rejections.
    """
    rows, sources = [], []
    seen_runs = set()
    for root in campaign_dirs(source_run_dirs):
        config_path = root / "halos.yaml"
        config = OmegaConf.load(config_path)
        alpasim_config_path = root / "alpasim.yaml"
        summary_path = root / "alpasim/aggregate/results-summary.json"
        summary = json.loads(summary_path.read_text())
        if summary["schema_version"] != 1:
            raise ValueError("Unsupported AlpaSim summary schema version")
        successful, failures = [], []
        for rollout in summary["rollouts"]:
            if rollout["metrics"].get("error") is not None:
                failures.append(rollout)
            else:
                successful.append(rollout)
        run_ids = {row["run_uuid"] for row in successful}
        if len(run_ids) != 1 or not next(iter(run_ids)):
            raise ValueError("Require one aggregate run UUID with completed rollouts")
        run_uuid = next(iter(run_ids))
        if run_uuid in seen_runs:
            raise ValueError(f"Repeated source run UUID {run_uuid}")
        seen_runs.add(run_uuid)
        paths, tasks = {}, []
        alpasim_root = root / "alpasim"
        task_dirs = sorted(alpasim_root.glob("task-*"))
        if (alpasim_root / "run_metadata.yaml").is_file():
            task_dirs.insert(0, alpasim_root)
        for task in task_dirs:
            manifest_path = task / "scene-manifest.yaml"
            metadata_path = task / "run_metadata.yaml"
            manifest = OmegaConf.to_container(OmegaConf.load(manifest_path), resolve=True)
            task_metadata = OmegaConf.load(metadata_path)
            tasks.append(
                {
                    "task_dir": str(task),
                    "run_uuid": str(task_metadata.run_uuid),
                    "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
                    "scene_materialization": manifest.get("scene_materialization", {}),
                }
            )
            for path in task.glob("rollouts/*/*/*.asl"):
                key = (path.parent.parent.name, path.parent.name)
                if key in paths:
                    raise ValueError(f"Multiple ASL logs for {key} in {root}")
                paths[key] = path
        seen_rollouts = set()
        for rollout in successful:
            scene_key, rollout_id = rollout["scene_key"], rollout["rollout_id"]
            key = (scene_key, rollout_id)
            if key in seen_rollouts:
                raise ValueError(f"Duplicate source rollout identity: {key}")
            seen_rollouts.add(key)
            if key not in paths:
                raise ValueError(f"Missing ASL for completed rollout: {key}")
            path = paths[key]
            if not (path.parent / "_complete").is_file():
                raise ValueError(f"Incomplete rollout: {path}")
            stat = path.stat()
            rows.append(
                {
                    "source_run_uuid": run_uuid,
                    "scene_key": scene_key,
                    "clip_id": scene_key.partition("@")[0].removeprefix("clipgt-"),
                    "rollout_id": rollout_id,
                    "asl_path": str(path),
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            )
        sources.append(
            {
                "run_uuid": run_uuid,
                "run_dir": str(root),
                "run_name": str(config.run_name),
                "checkpoint_path": str(config.checkpoint_path),
                "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "native_config_sha256": hashlib.sha256(alpasim_config_path.read_bytes()).hexdigest(),
                "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                "completed_rollouts": len(successful),
                "failed_scenes": failures,
                "tasks": tasks,
            }
        )
        logger.info("Source %s: completed=%d failed=%d", root, len(successful), len(failures))
    if not rows:
        raise ValueError("No completed ASL rollouts in source_run_dirs")
    index = (
        pd.DataFrame(rows)
        .sort_values(["source_run_uuid", "scene_key", "rollout_id"])
        .reset_index(drop=True)
    )
    return index, sorted(sources, key=lambda item: item["run_uuid"])


def build_metric_record(
    source_run_uuid: str, log: ClosedLoopLog, metrics: Mapping[str, ClosedLoopMetric]
) -> ClosedLoopMetricRecord:
    """Compute configured metrics once per loaded log and namespace their series and summaries."""
    timestamps = np.empty(0, dtype=np.int64)
    series, validity, summaries, summary_valid, extras = {}, {}, {}, {}, {}
    for name, metric in metrics.items():
        result = metric.compute(log)
        if result.values:
            expected = log.timestamps_us[log.timestamps_us > log.takeover_timestamp_us]
            if not np.array_equal(expected, result.timestamps_us):
                raise ValueError(f"Metric {name} must use the log's post-handover timestamp grid")
            timestamps = expected
        elif len(result.timestamps_us) or len(result.valid):
            raise ValueError(f"Summary-only metric {name} must use empty timestamps")
        for quantity, values in result.values.items():
            key = f"{name}/{quantity}"
            series[key] = torch.as_tensor(values, dtype=torch.float64)
            validity[key] = torch.as_tensor(result.valid, dtype=torch.bool)
        summaries.update({f"{name}/{key}": float(value) for key, value in result.summaries.items()})
        summary_valid.update(
            {f"{name}/{key}": value for key, value in result.summary_valid.items()}
        )
        extras[name] = result.extras
    record = ClosedLoopMetricRecord(
        source_run_uuid=source_run_uuid,
        scene_key=log.scene_key,
        rollout_id=log.rollout_id,
        clip_id=log.clip_id,
        usdz_uuid=log.usdz_uuid,
        recording_start_timestamp_us=log.recording_start_timestamp_us,
        recording_end_timestamp_us=log.recording_end_timestamp_us,
        takeover_timestamp_us=log.takeover_timestamp_us,
        timestamps_us=torch.from_numpy(timestamps),
        metrics=series,
        valid=validity,
        summaries=summaries,
        summary_valid=summary_valid,
        extras=extras,
    )
    record.validate()
    return record


def run_closed_loop_metrics(config: DictConfig) -> None:
    """Shard whole ASL files across ranks and persist resumable time-series records."""
    context = resolve_distributed_context()
    torch.set_num_threads(int(config.runtime.cpu_threads))
    if torch.get_num_interop_threads() != int(config.runtime.cpu_interop_threads):
        torch.set_num_interop_threads(int(config.runtime.cpu_interop_threads))
    progress_interval = float(config.runtime.progress_interval_s)
    if (
        progress_interval <= 0
        or not config.metrics
        or not OmegaConf.is_list(config.source_run_dirs)
    ):
        raise ValueError(
            "Require source_run_dirs list, configured metrics, and positive progress interval"
        )
    metrics: dict[str, ClosedLoopMetric] = {
        name: instantiate(value) for name, value in config.metrics.items()
    }
    index, sources = discover_rollouts(config.source_run_dirs)
    input_digest = hashlib.sha256(
        json.dumps(index.to_dict("records"), sort_keys=True).encode()
    ).hexdigest()
    output_dir = Path(config.output_dir)
    usdz_dir = Path(config.usdz_dir).expanduser().resolve()
    writer = ShardedArtifactWriter(
        output_dir,
        rank=context.rank,
        world_size=context.world_size,
        records_per_shard=int(config.artifacts.records_per_shard),
        flush_interval_s=float(config.artifacts.flush_interval_s),
        resume=bool(config.runtime.resume),
        schema=CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA,
    )
    write_evaluation_metadata(
        output_dir,
        {
            "workflow": "closed_loop_metrics",
            "source_runs": sources,
            "source_index_sha256": input_digest,
            "usdz_dir": str(usdz_dir),
            "metrics": OmegaConf.to_container(config.metrics, resolve=True),
        },
        context.rank,
    )
    if context.rank == 0:
        temporary = output_dir / "source_index.parquet.tmp"
        index.to_parquet(temporary, index=False)
        temporary.replace(output_dir / "source_index.parquet")
    local = index.iloc[context.rank :: context.world_size]
    identity = list(writer.identity_columns)
    assigned = set(local[identity].itertuples(index=False, name=None))
    if writer.completed_keys - assigned:
        raise ValueError("Existing metric records are not assigned to this rank")
    started = last_progress = perf_counter()
    completed = 0
    logger.info(
        "Rank %d/%d: assigned=%d resumed=%d",
        context.rank,
        context.world_size,
        len(local),
        len(writer.completed_keys),
    )
    try:
        for row in local.itertuples(index=False):
            key = (row.source_run_uuid, row.scene_key, row.rollout_id)
            if key in writer.completed_keys:
                continue
            log = asyncio.run(load_asl(row.asl_path, usdz_dir))
            if (log.scene_key, log.rollout_id) != (row.scene_key, row.rollout_id):
                raise ValueError(f"ASL metadata disagrees with source results: {row.asl_path}")
            writer.append(build_metric_record(row.source_run_uuid, log, metrics))
            completed += 1
            now = perf_counter()
            if completed == 1 or now - last_progress >= progress_interval:
                logger.info(
                    "Rank %d: completed=%d persisted=%d elapsed_s=%.1f",
                    context.rank,
                    completed,
                    len(writer.completed_keys),
                    now - started,
                )
                last_progress = now
    finally:
        writer.flush()
        writer.write_index()
    if context.world_size == 1:
        merge_sharded_result_indices(output_dir, CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA, world_size=1)
