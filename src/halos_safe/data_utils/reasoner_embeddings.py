# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create clip-sharded stores of historical, camera-conditioned Halos Safety Reasoner representations."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig, OmegaConf

from halos_safe.runners.open_loop.manifest import read_manifest

PROMPT = "Describe the driving scene and safety-relevant interactions visible in these chronological front-camera frames."
KEYS = ["clip_id", "eval_timestamp_us"]


@contextmanager
def _staged_file(destination: Path):
    """Stage on the destination filesystem. Concurrent identical retries may share a store."""
    with NamedTemporaryFile(dir=destination.parent, prefix=".staging-", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        yield path
        try:
            os.link(path, destination)
        except FileExistsError:
            pass
    finally:
        path.unlink(missing_ok=True)


def prepare_store(config: DictConfig) -> tuple[Path, pd.DataFrame, int]:
    """Bind every prefix to the same input manifest, checkpoint and preprocessing recipe."""
    manifest = read_manifest(config.manifest_path)[KEYS]
    uuid_pattern = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    if manifest.empty or not manifest.clip_id.str.fullmatch(uuid_pattern).all():
        raise ValueError("Expected a nonempty manifest of clip UUIDs")
    inputs = config.inputs
    if (
        min(inputs.frames, inputs.spacing_us) <= 0
        or len(inputs.image_size) != 2
        or min(inputs.image_size) <= 0
    ):
        raise ValueError("Frame count, spacing and image dimensions must be positive")
    arch = json.loads((Path(config.checkpoint_path) / "config.json").read_text())
    width = int(arch["text_config"]["hidden_size"])
    recipe = {
        "schema": "halos_safe.reasoner_clip_embeddings.v1",
        "manifest_sha256": hashlib.sha256(Path(config.manifest_path).read_bytes()).hexdigest(),
        "num_vectors": len(manifest),
        "num_clips": manifest.clip_id.nunique(),
        "dataset_dir": str(Path(config.dataset_dir).resolve()),
        "checkpoint": str(Path(config.checkpoint_path).resolve()),
        "model_id": config.models.reasoner.repo_id,
        "revision": config.models.reasoner.revision,
        "inputs": OmegaConf.to_container(inputs, resolve=True),
        "prompt": PROMPT,
        "pooling": "final_hidden_state_last_chat_prompt_token",
        "image_resampling": "bilinear",
        "compute_dtype": "bfloat16",
        "embedding_dtype": "float32",
        "embedding_dim": width,
    }
    root = Path(config.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    metadata = root / "metadata.json"
    if not metadata.exists():
        if (root / "clip_index.parquet").exists() or (root / "embedding_shards").exists():
            if not metadata.exists():
                raise FileExistsError(f"Existing embedding store without matching metadata: {root}")
        with _staged_file(metadata) as path:
            path.write_text(json.dumps(recipe, indent=2) + "\n")
    if json.loads(metadata.read_text()) != recipe:
        raise ValueError(f"Incompatible extraction metadata in {root}. Choose a new output_dir.")
    (root / "embedding_shards").mkdir(exist_ok=True)
    return root, manifest, width


def _shards(root, manifest):
    for prefix, rows in manifest.groupby(manifest.clip_id.str[:2].str.lower(), sort=True):
        yield prefix, root / "embedding_shards" / f"clip_shard={prefix}.parquet", rows


class CameraEncoder:
    """One frozen Halos Safety Reasoner backbone and processor per GPU worker."""

    def __init__(self, checkpoint: str, device):
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.device = device
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                checkpoint,
                dtype=torch.bfloat16,
                local_files_only=True,
            )
            .model.eval()
            .to(device)
        )

    def __call__(self, images) -> np.ndarray:
        import torch

        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": PROMPT})
        batch = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**batch, use_cache=False).last_hidden_state
            # A single unpadded prompt ends after all image and instruction tokens.
            return hidden[0, -1].float().cpu().numpy()


def _records(rows, dataset, encoder, inputs, width):
    from PIL import Image

    offsets = np.arange(inputs.frames - 1, -1, -1, dtype=np.int64) * inputs.spacing_us
    for clip_id, timestamp in rows[KEYS].itertuples(index=False, name=None):
        try:
            requested = timestamp - offsets
            camera = dataset.get_clip_feature(clip_id, inputs.camera)
            frames, actual = camera.decode_images_from_timestamps(requested)
            actual = np.asarray(actual, dtype=np.int64)
            if (
                actual.shape != requested.shape
                or len(frames) != len(actual)
                or np.any(actual > requested)
                or np.any(np.diff(actual) <= 0)
            ):
                raise ValueError("Missing, repeated or future camera frame")
            images = [
                Image.fromarray(frame).resize(tuple(inputs.image_size), Image.Resampling.BILINEAR)
                for frame in frames
            ]
            vector = np.asarray(encoder(images), dtype=np.float32)
            if vector.shape != (width,) or not np.isfinite(vector).all():
                raise ValueError(f"Expected a finite {width}-dimensional embedding")
        except Exception as exc:
            raise RuntimeError(f"Embedding failed for {clip_id} at {timestamp} us: {exc}") from exc
        yield {
            "clip_id": clip_id,
            "eval_timestamp_us": timestamp,
            "start_timestamp": int(actual[0]),
            "end_timestamp": int(actual[-1]),
            "embedding": vector,
        }


def write_shard(path, rows, dataset, encoder, inputs, width):
    """Publish a prefix only after all manifest rows for it have been encoded."""
    from itertools import batched

    schema = pa.schema(
        [
            ("clip_id", pa.string()),
            ("eval_timestamp_us", pa.int64()),
            ("start_timestamp", pa.int64()),
            ("end_timestamp", pa.int64()),
            ("embedding", pa.list_(pa.float32(), width)),
        ]
    )
    with _staged_file(path) as staged, pq.ParquetWriter(staged, schema) as writer:
        for batch in batched(_records(rows, dataset, encoder, inputs, width), 64):
            writer.write_table(pa.Table.from_pylist(list(batch), schema=schema))


def merge_store(root, manifest, width):
    """Verify exact manifest coverage and causal ordering before publishing the reader index."""
    indexes = []
    for _, path, expected in _shards(root, manifest):
        with pq.ParquetFile(path) as shard:
            if shard.schema_arrow.field("embedding").type != pa.list_(pa.float32(), width):
                raise ValueError(f"Unexpected embedding type in {path}")
            data = shard.read(columns=[*KEYS, "start_timestamp", "end_timestamp"]).to_pandas()
        if not data[KEYS].equals(expected[KEYS].reset_index(drop=True)):
            raise ValueError(f"Embedding rows differ from manifest in {path}")
        if (
            (data.start_timestamp > data.end_timestamp).any()
            or (data.end_timestamp > data.eval_timestamp_us).any()
            or (data.groupby("clip_id").end_timestamp.diff() < 0).any()
        ):
            raise ValueError(f"Invalid embedding context timestamps in {path}")
        index = (
            data.groupby("clip_id", sort=False)
            .agg(num_embeddings=("clip_id", "size"), end_timestamp=("end_timestamp", "max"))
            .reset_index()
        )
        index["row_end"] = index.num_embeddings.cumsum()
        index["row_start"] = index.row_end - index.num_embeddings
        index["start_timestamp"] = 0
        index["has_embeddings"] = True
        index["shard_path"] = str(path.relative_to(root))
        indexes.append(index)
    with _staged_file(root / "clip_index.parquet") as staged:
        pd.concat(indexes, ignore_index=True).to_parquet(staged, index=False)
    print(
        f"Indexed {len(manifest)} vectors for {manifest.clip_id.nunique()} clips in {root}",
        flush=True,
    )


def run(config: DictConfig) -> None:
    """Assign whole UUID prefixes to ranks, reusing completed shards on a matching retry."""
    from halos_safe.data_utils.physical_ai_av import LocalPhysicalAIDataset
    from halos_safe.runtime.distributed import resolve_distributed_context, resolve_torch_device

    context = resolve_distributed_context()
    root, manifest, width = prepare_store(config)
    shards = [
        (path, rows)
        for prefix, path, rows in _shards(root, manifest)
        if int(prefix, 16) % context.world_size == context.rank and not path.exists()
    ]
    if shards:
        dataset = LocalPhysicalAIDataset(config.dataset_dir, clip_feature_cache_size=1)
        try:
            clip_ids = {clip for _, rows in shards for clip in rows.clip_id.unique()}
            dataset.validate_manifest_features(clip_ids, {config.inputs.camera})
            encoder = CameraEncoder(
                config.checkpoint_path, resolve_torch_device("cuda", context.local_rank)
            )
            for path, rows in shards:
                write_shard(path, rows, dataset, encoder, config.inputs, width)
                print(f"Wrote {len(rows)} vectors to {path}", flush=True)
        finally:
            dataset.close()
    if context.world_size == 1:
        merge_store(root, manifest, width)
