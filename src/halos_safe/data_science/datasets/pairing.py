# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export one policy's paired evaluations without constructing training labels."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from halos_safe.runtime.sharded_artifacts import ShardedArtifactReader
from halos_safe.schema.closed_loop_eval import (
    CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA,
    ClosedLoopMetricRecord,
)
from halos_safe.schema.data_science import (
    DatasetMetadata,
    EvaluationSource,
    JsonValue,
    MetricDefinitions,
    AlpaSimMetricSource,
    write_dataset,
)
from halos_safe.schema.open_loop_eval import OPEN_LOOP_METRIC_ARTIFACT_SCHEMA


def build_dataset(config: dict) -> None:
    """Pair all supplied evaluation shards for one immutable policy checkpoint.

    Every closed-loop rollout produces one row containing recorded open-loop
    measurements and its original scalar summaries. NaN and infinity are retained.
    The pinned asset and recording bounds define the scene window and clock mapping.
    Optional scalar metrics come from the source runs' AlpaSim summaries.
    Unmatched open-loop observations are saved separately without rollout targets.
    Dataset splits and label transforms belong to training.
    """
    if not config["checkpoint_id"]:
        raise ValueError("Require an immutable checkpoint_id")
    readers, checkpoint_path, definitions, sources, execution_failures = _load_sources(
        config["open_loop_dirs"], config["closed_loop_dirs"]
    )
    alpasim_metrics = None
    if config["include_alpasim_metrics"]:
        if "alpasim" in definitions.closed_loop:
            raise ValueError("The alpasim metric namespace is reserved for AlpaSim metrics")
        definitions.closed_loop["alpasim"] = {
            "summary_schema_version": 1,
            "definition_compatibility": "unverified",
        }
        alpasim_metrics, alpasim_sources = _load_alpasim_metrics(readers["closed_loop"])
        for source in sources:
            if source.kind == "closed_loop":
                source.native_metrics = [
                    alpasim_sources[run["run_uuid"]]
                    for run in source.evaluation_metadata["source_runs"]
                ]
    observations, metric_names, seen_observations = _load_open_loop_observations(
        readers["open_loop"]
    )
    rows, used_observations, counts = _pair_rollouts(
        readers["closed_loop"], observations, config["checkpoint_id"], alpasim_metrics
    )
    unpaired_rows = _collect_unpaired_inputs(observations, used_observations)
    summary_names = _format_measurements(rows, unpaired_rows, metric_names)
    paired_clips = {row["clip_id"] for row in rows}
    unpaired_clips = {row["clip_id"] for row in unpaired_rows}
    report = {
        "closed_loop_rollouts": counts["closed_loop_rollouts"],
        "paired_rollouts": len(rows),
        "unpaired_rollouts": counts["unpaired_rollouts"],
        "unused_open_loop_records": len(seen_observations - used_observations),
        "partially_paired_clips": len(paired_clips & unpaired_clips),
        "unpaired_only_clips": len(unpaired_clips - paired_clips),
        "execution_failures": execution_failures,
        "missing_summary_values": {
            name: sum(bool(np.isnan(row["summary_values"][i])) for row in rows)
            for i, name in enumerate(summary_names)
        },
    }
    metadata = DatasetMetadata(
        checkpoint_id=config["checkpoint_id"],
        checkpoint_path=checkpoint_path,
        metric_names=metric_names,
        summary_names=summary_names,
        metric_definitions=definitions,
        sources=sources,
    )
    input_columns = [
        "scene_window_id",
        "clip_id",
        "scenario_asset_id",
        "start_us",
        "end_us",
        "metric_timestamps_us",
        "metric_values",
        "open_loop_records",
    ]
    paired_columns = [
        *input_columns,
        "pair_id",
        "source_run_uuid",
        "scene_key",
        "rollout_id",
        "scored_start_us",
        "scored_end_us",
        "summary_values",
        "closed_loop_record",
    ]
    write_dataset(
        config["output_dir"],
        pd.DataFrame(rows, columns=paired_columns),
        metadata,
        report,
        unpaired_open_loop=pd.DataFrame(unpaired_rows, columns=input_columns),
    )


def _load_sources(
    open_loop_dirs: list[str], closed_loop_dirs: list[str]
) -> tuple[dict, str, MetricDefinitions, list[EvaluationSource], list[dict]]:
    """Validate source checkpoints and metric definitions, then open shard readers."""
    readers = {"open_loop": [], "closed_loop": []}
    definitions = MetricDefinitions(open_loop={}, closed_loop={})
    checkpoint_paths = set()
    sources: list[EvaluationSource] = []
    execution_failures = []
    reported_runs = set()
    for kind, directories, schema, workflow_definitions in [
        ("open_loop", open_loop_dirs, OPEN_LOOP_METRIC_ARTIFACT_SCHEMA, definitions.open_loop),
        (
            "closed_loop",
            closed_loop_dirs,
            CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA,
            definitions.closed_loop,
        ),
    ]:
        paths = [Path(path).resolve() for path in directories]
        if not paths or len(set(paths)) != len(paths):
            raise ValueError(f"Require non-empty, unique {kind}_dirs")
        for root in paths:
            metadata: dict[str, JsonValue] = json.loads(
                (root / "evaluation_metadata.json").read_text()
            )
            for name, definition in metadata["metrics"].items():
                if name in workflow_definitions and workflow_definitions[name] != definition:
                    raise ValueError(f"Conflicting {kind} metric definition: {name}")
                workflow_definitions[name] = definition
            if kind == "open_loop":
                checkpoint_paths.add(
                    metadata["source_evaluation"]["driver"]["model"]["checkpoint_path"]
                )
            else:
                if not metadata["source_runs"]:
                    raise ValueError("Closed-loop sources must identify their evaluated policies")
                for source in metadata["source_runs"]:
                    checkpoint_paths.add(source["checkpoint_path"])
                    if source["run_uuid"] not in reported_runs:
                        execution_failures.extend(source["failed_scenes"])
                        reported_runs.add(source["run_uuid"])
            sources.append(
                EvaluationSource(
                    kind=kind,
                    directory=str(root),
                    evaluation_metadata=metadata,
                    index_sha256=hashlib.sha256(
                        (root / "result_index.parquet").read_bytes()
                    ).hexdigest(),
                )
            )
            readers[kind].append((root, metadata, ShardedArtifactReader(root, schema)))
    if len(checkpoint_paths) != 1 or not next(iter(checkpoint_paths)):
        raise ValueError("Every evaluation source must belong to the same policy checkpoint")

    return (
        readers,
        next(iter(checkpoint_paths)),
        definitions,
        sources,
        execution_failures,
    )


def _load_alpasim_metrics(
    readers: list,
) -> tuple[dict[tuple[str, str, str], dict[str, float]], dict[str, AlpaSimMetricSource]]:
    """Load each AlpaSim run once, retaining file identity and resolved simulator settings."""
    alpasim_metrics = {}
    sources = {}
    for _, metadata, _ in readers:
        for source in metadata["source_runs"]:
            run_uuid = source["run_uuid"]
            if run_uuid in sources:
                previous = sources[run_uuid]
                if (
                    previous.config_sha256 != source["config_sha256"]
                    or previous.native_config_sha256 != source["native_config_sha256"]
                    or previous.summary_sha256 != source["summary_sha256"]
                    or previous.config_path != str(Path(source["run_dir"]).resolve() / "halos.yaml")
                ):
                    raise ValueError("Conflicting AlpaSim source metadata for one run UUID")
                continue
            metrics, provenance = _load_run_metrics(source)
            alpasim_metrics.update(metrics)
            sources[run_uuid] = provenance
    expected = {
        (record.source_run_uuid, record.scene_key, record.rollout_id)
        for _, _, reader in readers
        for _, record in reader.iter_records()
    }
    if set(alpasim_metrics) != expected:
        raise ValueError("AlpaSim summary does not cover the completed evaluation rollouts")
    return alpasim_metrics, sources


def _load_run_metrics(
    source: dict,
) -> tuple[dict[tuple[str, str, str], dict[str, float]], AlpaSimMetricSource]:
    """Read one AlpaSim summary and require exact coverage of completed evaluation rollouts."""
    alpasim_metrics: dict[tuple[str, str, str], dict[str, float]] = {}
    run_dir = Path(source["run_dir"]).resolve()
    run_uuid = source["run_uuid"]
    config_path = run_dir / "halos.yaml"
    config_bytes = config_path.read_bytes()
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    if config_sha256 != source["config_sha256"]:
        raise ValueError("Source run config differs from evaluation metadata")
    config = OmegaConf.create(config_bytes.decode())
    if str(config.checkpoint_path) != source["checkpoint_path"]:
        raise ValueError("Source run config identity disagrees with evaluation metadata")
    alpasim_config_path = run_dir / "alpasim.yaml"
    alpasim_config_bytes = alpasim_config_path.read_bytes()
    if hashlib.sha256(alpasim_config_bytes).hexdigest() != source["native_config_sha256"]:
        raise ValueError("AlpaSim config differs from evaluation metadata")
    summary_path = run_dir / "alpasim/aggregate/results-summary.json"
    summary_bytes = summary_path.read_bytes()
    if hashlib.sha256(summary_bytes).hexdigest() != source["summary_sha256"]:
        raise ValueError("AlpaSim summary differs from evaluation metadata")
    summary: dict = json.loads(summary_bytes)
    if summary["schema_version"] != 1:
        raise ValueError("Unsupported AlpaSim summary schema version")
    for rollout in summary["rollouts"]:
        if rollout["metrics"].get("error") is not None:
            continue
        if rollout["run_uuid"] != run_uuid:
            raise ValueError("AlpaSim summary aggregate identity disagrees with metric metadata")
        identity = (run_uuid, rollout["scene_key"], rollout["rollout_id"])
        if identity in alpasim_metrics:
            raise ValueError("Duplicate AlpaSim rollout identity")
        metrics = {}
        for name, value in rollout["metrics"].items():
            if name in {"rollout_id", "run_name", "run_uuid", "scene_key"}:
                continue
            if not name or (value is not None and not isinstance(value, (int, float))):
                raise ValueError(f"AlpaSim metric must be a named numeric scalar: {name}")
            metrics[f"alpasim/{name}"] = float(value) if value is not None else np.nan
        alpasim_metrics[identity] = metrics
    if len(alpasim_metrics) != source["completed_rollouts"]:
        raise ValueError("AlpaSim summary does not cover the completed evaluation rollouts")

    provenance = AlpaSimMetricSource(
        run_uuid=run_uuid,
        config_path=str(config_path),
        config_sha256=config_sha256,
        alpasim_config_yaml=alpasim_config_bytes.decode(),
        native_config_path=str(alpasim_config_path),
        native_config_sha256=hashlib.sha256(alpasim_config_bytes).hexdigest(),
        summary_path=str(summary_path),
        summary_sha256=hashlib.sha256(summary_bytes).hexdigest(),
        summary_schema_version=summary["schema_version"],
    )
    provenance.validate()
    return alpasim_metrics, provenance


def _load_open_loop_observations(readers: list) -> tuple[dict, list[str], set[tuple[str, int]]]:
    """Index unique open-loop observations by clip and collect their shared metric order."""
    observations = defaultdict(list)
    metric_names, seen_observations = set(), set()
    for root, _, reader in readers:
        for index, record in reader.iter_records():
            identity = (record.clip_id, record.eval_timestamp_us)
            if identity in seen_observations:
                raise ValueError("Duplicate open-loop observation across source directories")
            seen_observations.add(identity)
            metric_names.update(record.metrics)
            observations[record.clip_id].append(
                (
                    record,
                    identity,
                    {
                        "directory": str(root),
                        "shard_path": index.shard_path,
                        "record_index": int(index.record_index),
                    },
                )
            )
    return observations, sorted(metric_names), seen_observations


def _pair_rollouts(
    readers: list, observations: dict, checkpoint_id: str, alpasim_metrics: dict | None
) -> tuple[list[dict], set[tuple[str, int]], dict]:
    """Match each rollout to recorded open-loop inputs while preserving its raw summaries."""
    rows, seen_rollouts, used_observations = [], set(), set()
    report = {"closed_loop_rollouts": 0, "unpaired_rollouts": 0}
    for root, metadata, reader in readers:
        source_runs = {source["run_uuid"] for source in metadata["source_runs"]}
        for index, record in reader.iter_records():
            if record.source_run_uuid not in source_runs:
                raise ValueError("Closed-loop record refers to an undeclared source run")
            identity = (record.source_run_uuid, record.scene_key, record.rollout_id)
            if identity in seen_rollouts:
                raise ValueError("Duplicate closed-loop rollout across source directories")
            seen_rollouts.add(identity)
            report["closed_loop_rollouts"] += 1
            start = 0
            end = record.recording_end_timestamp_us - record.recording_start_timestamp_us
            matching = sorted(
                [
                    item
                    for item in observations[record.clip_id]
                    if start <= item[0].eval_timestamp_us <= end
                ],
                key=lambda item: item[0].eval_timestamp_us,
            )
            if not matching:
                report["unpaired_rollouts"] += 1
                continue
            if not len(record.timestamps_us):
                raise ValueError("Require a non-empty scored rollout")
            used_observations.update(item[1] for item in matching)
            rows.append(
                _make_paired_row(
                    record,
                    checkpoint_id,
                    matching,
                    alpasim_metrics,
                    reference={
                        "directory": str(root),
                        "shard_path": index.shard_path,
                        "record_index": int(index.record_index),
                    },
                )
            )
    return rows, used_observations, report


def _make_paired_row(
    record: ClosedLoopMetricRecord,
    checkpoint_id: str,
    matching: list,
    alpasim_metrics: dict | None,
    reference: dict,
) -> dict:
    """Construct a rollout row with stable scene/pair IDs and clip-relative scoring times."""
    identity = (record.source_run_uuid, record.scene_key, record.rollout_id)
    start = 0
    end = record.recording_end_timestamp_us - record.recording_start_timestamp_us
    times = record.timestamps_us.numpy() - record.recording_start_timestamp_us
    window_id = hashlib.sha256(
        json.dumps(
            [
                record.clip_id,
                record.usdz_uuid,
                start,
                end,
            ]
        ).encode()
    ).hexdigest()
    summaries = {
        name: value if record.summary_valid[name] else float("nan")
        for name, value in record.summaries.items()
    }
    if alpasim_metrics is not None:
        summaries.update(alpasim_metrics[identity])
    return {
        "pair_id": hashlib.sha256(
            json.dumps(
                [
                    checkpoint_id,
                    window_id,
                    *identity,
                ]
            ).encode()
        ).hexdigest(),
        "scene_window_id": window_id,
        "clip_id": record.clip_id,
        "scenario_asset_id": record.usdz_uuid,
        "start_us": start,
        "end_us": end,
        "source_run_uuid": record.source_run_uuid,
        "scene_key": record.scene_key,
        "rollout_id": record.rollout_id,
        "scored_start_us": int(times[0]),
        "scored_end_us": int(times[-1]),
        "observations": matching,
        "summaries": summaries,
        "closed_loop_record": json.dumps(reference),
    }


def _collect_unpaired_inputs(observations: dict, used_observations: set) -> list[dict]:
    """Group unused observations by clip without inventing context bounds or target fields."""
    unpaired_rows = []
    for clip_id, items in sorted(observations.items()):
        unmatched = [item for item in items if item[1] not in used_observations]
        if unmatched:
            unpaired_rows.append(
                {
                    "scene_window_id": None,
                    "clip_id": clip_id,
                    "scenario_asset_id": None,
                    "start_us": None,
                    "end_us": None,
                    "observations": unmatched,
                }
            )
    return unpaired_rows


def _format_measurements(
    rows: list[dict], unpaired_rows: list[dict], metric_names: list[str]
) -> list[str]:
    """Encode sorted input sequences and align rollout summaries to one shared name order."""
    for row in [*rows, *unpaired_rows]:
        matching = sorted(row.pop("observations"), key=lambda item: item[0].eval_timestamp_us)
        row["metric_timestamps_us"] = [item[0].eval_timestamp_us for item in matching]
        row["metric_values"] = [
            [
                item[0].metrics[name] if name in item[0].metrics else float("nan")
                for name in metric_names
            ]
            for item in matching
        ]
        row["open_loop_records"] = json.dumps([item[2] for item in matching])

    summary_names = sorted({name for row in rows for name in row["summaries"]})
    for row in rows:
        summaries = row.pop("summaries")
        row["summary_values"] = [
            summaries[name] if name in summaries else float("nan") for name in summary_names
        ]
    return summary_names
