# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise clip-prefix writing, retry isolation and x4val's historical feature lookup."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from halos_safe.data_science.features import extract_scenario_embeddings
from halos_safe.data_utils.reasoner_embeddings import merge_store, prepare_store, write_shard

CLIP_A = "ab000001-0000-0000-0000-000000000000"
CLIP_B = "ab000002-0000-0000-0000-000000000000"


class Camera:
    def __init__(self, color, timestamp_delta=-1):
        self.color = color
        self.timestamp_delta = timestamp_delta

    def decode_images_from_timestamps(self, requested):
        return np.stack(
            [np.full((2, 4, 3), self.color, np.uint8)] * len(requested)
        ), requested + self.timestamp_delta


class Dataset:
    def __init__(self, timestamp_delta=-1):
        self.timestamp_delta = timestamp_delta

    def get_clip_feature(self, clip, name):
        return Camera(1 if clip == CLIP_A else 2, self.timestamp_delta)


def encode(images):
    return np.array([images[0].getpixel((0, 0))[0], len(images)], dtype=np.float32)


@pytest.fixture
def config(tmp_path: Path):
    csv = tmp_path / "manifest.csv"
    pd.DataFrame({"clip_id": [CLIP_B, CLIP_A, CLIP_A], "eval_timestamp_us": [20, 30, 20]}).to_csv(
        csv, index=False
    )
    (tmp_path / "config.json").write_text('{"text_config":{"hidden_size":2}}')
    return OmegaConf.create(
        {
            "manifest_path": str(csv),
            "dataset_dir": str(tmp_path),
            "output_dir": str(tmp_path / "store"),
            "checkpoint_path": str(tmp_path),
            "models": {"reasoner": {"repo_id": "test", "revision": "test"}},
            "inputs": {"camera": "front", "frames": 2, "spacing_us": 5, "image_size": [4, 2]},
        }
    )


def test_store_round_trip(config):
    root, manifest, width = prepare_store(config)
    path = root / "embedding_shards/clip_shard=ab.parquet"
    write_shard(path, manifest, Dataset(), encode, config.inputs, width)
    merge_store(root, manifest, width)
    references = pd.DataFrame({"clip_id": [CLIP_B, CLIP_A, CLIP_A], "timestamp_us": [20, 28, 30]})
    features = extract_scenario_embeddings(references, str(root), max_offset_us=10)
    np.testing.assert_array_equal(np.stack(features["values"]), [[2, 2], [1, 2], [1, 2]])
    assert features.end_us.tolist() == [19, 19, 29]
    assert features.start_us.tolist() == [14, 14, 24]
    index = pd.read_parquet(root / "clip_index.parquet")
    assert list(zip(index.row_start, index.row_end, strict=True)) == [(0, 2), (2, 3)]
    prepare_store(config)
    config.inputs.frames = 3
    with pytest.raises(ValueError, match="Incompatible"):
        prepare_store(config)


def test_incomplete_prefix_stays_unpublished(config):
    root, manifest, width = prepare_store(config)
    path = root / "embedding_shards/clip_shard=ab.parquet"
    with pytest.raises(RuntimeError, match=f"{CLIP_A} at 20"):
        write_shard(path, manifest, Dataset(timestamp_delta=1), encode, config.inputs, width)
    assert not path.exists()
    write_shard(path, manifest.iloc[:-1], Dataset(), encode, config.inputs, width)
    with pytest.raises(ValueError, match="differ from manifest"):
        merge_store(root, manifest, width)
    assert not (root / "clip_index.parquet").exists()
