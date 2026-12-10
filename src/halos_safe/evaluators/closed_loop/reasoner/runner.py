# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate completed rollouts with CPU packaging and a local or existing vLLM server."""

import asyncio
import logging
import multiprocessing
import re
import shlex
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import httpx
from omegaconf import DictConfig, OmegaConf

from halos_safe.evaluators.closed_loop.reasoner.generation import (
    evaluate_evidence,
    reasoner_record,
)
from halos_safe.evaluators.closed_loop.reasoner.inputs import prepare_rollout, response_schema
from halos_safe.evaluators.closed_loop.reasoner.server import local_server
from halos_safe.evaluators.closed_loop.reasoner.types import (
    JsonObject,
    PreparedRollout,
    RolloutSource,
)
from halos_safe.evaluators.closed_loop.runner import discover_rollouts
from halos_safe.runtime.distributed import resolve_distributed_context
from halos_safe.runtime.evaluation_metadata import write_evaluation_metadata
from halos_safe.runtime.sharded_artifacts import (
    ShardedArtifactWriter,
    merge_sharded_result_indices,
)
from halos_safe.schema.closed_loop_eval import CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA

logger = logging.getLogger(__name__)


async def _evaluate_rows(
    rollouts: list[RolloutSource],
    client: httpx.AsyncClient,
    model: str,
    config: JsonObject,
    writer: ShardedArtifactWriter,
) -> None:
    """Bound preparation and HTTP concurrency, keeping all artifact writes in this process."""
    queue: asyncio.Queue[PreparedRollout | None] = asyncio.Queue(
        maxsize=config["loader"]["prefetch_rollouts"]
    )
    context = multiprocessing.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=config["loader"]["workers"], mp_context=context)
    loop = asyncio.get_running_loop()
    last_progress = monotonic()
    completed = 0

    async def produce():
        """Keep a bounded set of whole-rollout preparation jobs ahead of inference."""
        iterator = iter(rollouts)
        pending: set[asyncio.Future[PreparedRollout]] = set()
        exhausted = False
        try:
            while pending or not exhausted:
                while not exhausted and len(pending) < config["loader"]["prefetch_rollouts"]:
                    try:
                        rollout = next(iterator)
                    except StopIteration:
                        exhausted = True
                        break
                    pending.add(
                        loop.run_in_executor(
                            pool,
                            prepare_rollout,
                            rollout,
                            config["inputs"],
                            config["reasoner_prompt"],
                            config["usdz_dir"],
                        )
                    )
                if pending:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for future in done:
                        await queue.put(future.result())
            for _ in range(config["requests"]["concurrent_rollouts"]):
                await queue.put(None)
        finally:
            for future in pending:
                future.cancel()

    async def consume():
        """Execute both dependent stages for each scene and append its completed record."""
        nonlocal completed, last_progress
        while (evidence := await queue.get()) is not None:
            output = await evaluate_evidence(
                client, evidence, model, config["generation"], config["reasoner_prompt"]
            )
            writer.append(reasoner_record(evidence, output))
            completed += 1
            now = monotonic()
            if completed == 1 or now - last_progress >= config["runtime"]["progress_interval_s"]:
                logger.info(
                    "Halos Safety Reasoner rank=%d completed=%d assigned_pending=%d",
                    writer.rank,
                    completed,
                    len(rollouts),
                )
                last_progress = now

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(produce())
            for _ in range(config["requests"]["concurrent_rollouts"]):
                group.create_task(consume())
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def run_closed_loop_reasoner(config: DictConfig) -> None:
    """Prepare rollout evidence, query vLLM and write resumable metric shards.

    Args:
        config: Resolved ``eval/closed_loop_reasoner`` Hydra configuration. Each evaluation
            rank owns a local server unless server.base_url selects an existing endpoint.
    """
    settings = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    if settings["launch"]["ranks_per_array_element"] != 1:
        raise ValueError("The local Halos Safety Reasoner requires one evaluation rank per array element")
    for section, keys in (
        ("loader", ["workers", "prefetch_rollouts"]),
        ("requests", ["concurrent_rollouts", "timeout_s"]),
        ("generation", ["classification_max_new_tokens", "explanation_max_new_tokens"]),
        ("runtime", ["progress_interval_s"]),
    ):
        if any(settings[section][key] <= 0 for key in keys):
            raise ValueError(f"{section} limits must be positive")
    if settings["generation"]["retries"] < 0:
        raise ValueError("Generation retries must be nonnegative")
    server = settings["server"]
    if not re.fullmatch(r"[0-9a-f]{40}", server["revision"]):
        raise ValueError("server.revision must be a full Hugging Face commit SHA")
    context = resolve_distributed_context()
    index, _ = discover_rollouts(settings["source_run_dirs"])
    index = index[["source_run_uuid", "scene_key", "clip_id", "rollout_id", "asl_path"]].copy()
    index["metrics_path"] = index["asl_path"].map(
        lambda path: str(Path(path).with_name("metrics.parquet"))
    )
    metadata = {
        "workflow": "closed_loop_reasoner",
        "source_rollouts": index.to_dict("records"),
        "model_id": server["model_id"],
        "model_revision": server["revision"],
        "model_dtype": server["dtype"],
        "reasoner_prompt": settings["reasoner_prompt"],
        "response_schema": response_schema(),
        "usdz_dir": settings["usdz_dir"],
        "inputs": settings["inputs"],
        "generation": {
            key: settings["generation"][key]
            for key in ("classification_max_new_tokens", "explanation_max_new_tokens", "seed")
        },
    }
    output_dir = Path(settings["output_dir"]).expanduser()
    writer = ShardedArtifactWriter(
        output_dir,
        rank=context.rank,
        world_size=context.world_size,
        records_per_shard=settings["artifacts"]["records_per_shard"],
        flush_interval_s=settings["artifacts"]["flush_interval_s"],
        resume=settings["runtime"]["resume"],
        schema=CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA,
    )
    write_evaluation_metadata(output_dir, metadata, context.rank)
    if context.rank == 0:
        temporary = output_dir / "source_index.parquet.tmp"
        index.to_parquet(temporary, index=False)
        temporary.replace(output_dir / "source_index.parquet")
    identity = list(writer.identity_columns)
    local = index.iloc[context.rank :: context.world_size]
    assigned = set(local[identity].itertuples(index=False, name=None))
    if writer.completed_keys - assigned:
        raise ValueError("Existing Halos Safety Reasoner records are not assigned to this rank")
    local_rollouts: list[RolloutSource] = local.to_dict("records")
    pending_rollouts = [
        rollout
        for rollout in local_rollouts
        if (rollout["source_run_uuid"], rollout["scene_key"], rollout["rollout_id"])
        not in writer.completed_keys
    ]
    logger.info(
        "Halos Safety Reasoner rank=%d/%d assigned=%d resumed=%d",
        context.rank,
        context.world_size,
        len(assigned),
        len(writer.completed_keys),
    )

    async def evaluate(url, model):
        """Reuse one HTTP connection pool for all requests owned by this evaluation rank."""
        async with httpx.AsyncClient(
            base_url=url, trust_env=False, timeout=settings["requests"]["timeout_s"]
        ) as client:
            await _evaluate_rows(pending_rollouts, client, model, settings, writer)

    try:
        if pending_rollouts:
            with local_server(server, output_dir, context.rank) as (url, model):
                asyncio.run(evaluate(url, model))
    finally:
        writer.flush()
        writer.write_index()
    if writer.completed_keys != assigned:
        raise ValueError("Halos Safety Reasoner output does not cover every assigned rollout")
    if context.world_size == 1:
        merge_sharded_result_indices(output_dir, CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA, world_size=1)
        logger.info(
            "Halos Safety Reasoner evaluation complete. Results saved for %d rollouts.", len(assigned)
        )
        logger.info(
            "To review the results, run this from the repository root.\n"
            "uv run --no-sync python dashboards/reasoner/launch.py %s",
            shlex.quote(str(output_dir.absolute())),
        )
    else:
        logger.info(
            "Halos Safety Reasoner rank %d complete. Results saved for %d rollouts.",
            context.rank,
            len(assigned),
        )
