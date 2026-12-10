# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run batched open-loop inference over manifest rows."""

from __future__ import annotations

import hashlib
import logging
from contextlib import closing
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from halos_safe.alpasim_config import compose_alpasim_config
from halos_safe.data_utils.navigation import DEFAULT_NAVIGATION_TEXT, NAVIGATION_RELATIVE_PATH
from halos_safe.data_utils.physical_ai_av import LocalPhysicalAIDataset
from halos_safe.runners.open_loop.loader import iter_open_loop_test_batches
from halos_safe.runners.open_loop.manifest import read_manifest, shard_manifest_by_clip
from halos_safe.runners.open_loop.model import (
    build_driver_config,
    build_record_from_model_prediction,
    create_driver_model,
)
from halos_safe.runtime.distributed import resolve_distributed_context, resolve_torch_device
from halos_safe.runtime.evaluation_metadata import write_evaluation_metadata
from halos_safe.runtime.sharded_artifacts import (
    ShardedArtifactWriter,
    merge_sharded_result_indices,
)
from halos_safe.schema.open_loop import OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA

logger = logging.getLogger(__name__)


def run_open_loop(config: DictConfig) -> None:
    """Run open-loop evaluation from a composed Hydra config."""
    torch.set_num_threads(int(config.runtime.cpu_threads))
    if torch.get_num_interop_threads() != int(config.runtime.cpu_interop_threads):
        torch.set_num_interop_threads(int(config.runtime.cpu_interop_threads))
    context = resolve_distributed_context()
    output_dir = Path(config.output_dir).expanduser().resolve()
    alpasim_config = compose_alpasim_config(config, output_dir / "alpasim")
    driver_config = build_driver_config(alpasim_config.driver)
    device = resolve_torch_device(str(driver_config.model.device), context.local_rank)
    manifest = read_manifest(config.manifest_path)

    camera_names = list(driver_config.inference.use_cameras)
    local_manifest = shard_manifest_by_clip(manifest, context.rank, context.world_size)
    required_features = {"egomotion", "navigation", *camera_names}
    _validate_manifest(config.dataset.dataset_dir, local_manifest, required_features)

    manifest_rows = [
        (str(row.clip_id), int(row.eval_timestamp_us))
        for row in local_manifest.itertuples(index=False)
    ]
    writer = ShardedArtifactWriter(
        output_dir,
        rank=context.rank,
        world_size=context.world_size,
        records_per_shard=int(config.artifacts.records_per_shard),
        resume=bool(config.runtime.resume),
        schema=OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
    )
    checkpoint_config = Path(driver_config.model.checkpoint_path) / "config.json"
    write_evaluation_metadata(
        output_dir,
        {
            "driver": OmegaConf.to_container(alpasim_config.driver, resolve=True),
            "manifest_sha256": hashlib.sha256(Path(config.manifest_path).read_bytes()).hexdigest(),
            "sampling": OmegaConf.to_container(config.sampling, resolve=True),
            "navigation": {
                "source": "pai_navigation",
                "lookup": "last_timestamp_at_or_before_eval",
                "fallback_text": DEFAULT_NAVIGATION_TEXT,
                "sha256": hashlib.sha256(
                    (Path(config.dataset.dataset_dir) / NAVIGATION_RELATIVE_PATH).read_bytes()
                ).hexdigest(),
            },
            "random_seed": int(config.random_seed),
            "alpasim_revision": str(config.alpasim.revision),
            "checkpoint_config_sha256": (
                hashlib.sha256(checkpoint_config.read_bytes()).hexdigest()
                if checkpoint_config.is_file()
                else None
            ),
        },
        context.rank,
    )
    local_keys = set(manifest_rows)
    stale_completed_keys = writer.completed_keys - local_keys
    if stale_completed_keys:
        raise ValueError(
            "Existing trajectory shards contain rows not assigned to this rank in the "
            f"current manifest: {sorted(stale_completed_keys)[:10]}."
        )
    if writer.completed_keys:
        manifest_rows = [row for row in manifest_rows if row not in writer.completed_keys]
        logger.info(
            "Rank %d/%d skipping %d rows already present in existing trajectory shards.",
            context.rank,
            context.world_size,
            len(writer.completed_keys),
        )
    logger.info(
        "Rank %d/%d evaluating %d rows from %d manifest rows.",
        context.rank,
        context.world_size,
        len(manifest_rows),
        len(manifest),
    )

    batch_size = int(driver_config.inference.max_batch_size)
    if batch_size <= 0:
        raise ValueError(f"inference.max_batch_size must be positive, got {batch_size}.")

    model = create_driver_model(driver_config, device)
    context_length = int(model.context_length)
    test_batches = iter_open_loop_test_batches(
        rows=manifest_rows,
        dataset_dir=config.dataset.dataset_dir,
        clip_feature_cache_size=int(config.dataset.clip_feature_cache_size),
        camera_names=camera_names,
        history_steps=int(config.sampling.history_steps),
        dt_s=float(config.sampling.dt_s),
        context_length=context_length,
        base_seed=int(config.random_seed),
        batch_size=batch_size,
        loader_workers=int(config.runtime.loader_workers),
        prefetch_batches=int(config.runtime.prefetch_batches),
    )

    with closing(test_batches), torch.inference_mode():
        for batch in test_batches:
            predictions = model.predict_batch([item.prediction_input for item in batch])
            for item, prediction in zip(batch, predictions, strict=True):
                writer.append(
                    build_record_from_model_prediction(
                        clip_id=item.clip_id,
                        eval_timestamp_us=item.eval_timestamp_us,
                        prediction=prediction,
                        output_frequency_hz=int(model.output_frequency_hz),
                        write_debug_payloads=bool(config.output.write_debug_payloads),
                    )
                )
    writer.flush()
    writer.write_index()
    if context.world_size == 1:
        merge_sharded_result_indices(
            output_dir,
            OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
            world_size=context.world_size,
        )


def _validate_manifest(
    dataset_dir: str | Path, manifest: pd.DataFrame, required_features: set[str]
) -> None:
    """Validates that the clips and features needed for a manifest match the downloaded dataset.

    Raises a ValueError if the manifest is invalid.
    """
    dataset = LocalPhysicalAIDataset(
        dataset_dir,
        clip_feature_cache_size=1,
    )
    try:
        dataset.validate_manifest_features(
            set(manifest["clip_id"].unique()),
            required_features,
        )
    finally:
        dataset.close()
