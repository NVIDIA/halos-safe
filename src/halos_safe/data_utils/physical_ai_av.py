# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read features from a materialized PhysicalAI-AV dataset tree."""

from __future__ import annotations

import io
import json
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pandas as pd
from physical_ai_av.dataset import Features
from physical_ai_av.egomotion import EgomotionState
from physical_ai_av.video import SeekVideoReader

from halos_safe.data_utils.navigation import NAVIGATION_RELATIVE_PATH, ClipNavigation


class LocalPhysicalAIDataset:
    """Read PAI-AV features from a materialized local dataset directory."""

    def __init__(self, dataset_dir: str | Path, *, clip_feature_cache_size: int) -> None:
        """Initialize the local dataset reader.

        Args:
            dataset_dir: Directory containing ``features.csv``, ``clip_index.parquet``,
                metadata parquet files, and chunk feature files.
            clip_feature_cache_size: Number of clip-feature objects to keep open.
        """
        if clip_feature_cache_size <= 0:
            raise ValueError(
                f"clip_feature_cache_size must be positive, got {clip_feature_cache_size}."
            )
        self.dataset_dir = Path(dataset_dir)
        self.clip_feature_cache_size = clip_feature_cache_size
        self._clip_feature_cache: OrderedDict[tuple[str, str], Any] = OrderedDict()

        features_df = pd.read_csv(self.dataset_dir / "features.csv", index_col="feature")
        features_df["clip_files_in_zip"] = features_df["clip_files_in_zip"].map(
            _parse_zip_file_map,
            na_action="ignore",
        )
        self.features = Features(features_df)

        self.clip_index = pd.read_parquet(self.dataset_dir / "clip_index.parquet")
        if "clip_id" in self.clip_index.columns:
            self.clip_index = self.clip_index.set_index("clip_id", drop=False)

        feature_presence_path = self.dataset_dir / "metadata" / "feature_presence.parquet"
        self.feature_presence = pd.read_parquet(feature_presence_path)
        if "clip_id" in self.feature_presence.columns:
            self.feature_presence = self.feature_presence.set_index("clip_id", drop=False)

    def validate_manifest_features(
        self,
        clip_ids: set[str],
        required_features: set[str],
    ) -> None:
        """Validate that all manifest clips and required features are present."""
        missing_clips = sorted(clip_ids - set(self.clip_index.index))
        if missing_clips:
            raise ValueError(f"Manifest references unknown clip_ids: {missing_clips[:10]}.")
        if "navigation" in required_features:
            navigation_path = self.dataset_dir / NAVIGATION_RELATIVE_PATH
            if not navigation_path.is_file():
                raise FileNotFoundError(
                    f"Released PAI navigation feature is missing: {navigation_path}"
                )
            # This whole-dataset table is independent of the older chunk feature metadata.
            required_features = required_features - {"navigation"}
        missing_features = sorted(required_features - set(self.feature_presence.columns))
        if missing_features:
            raise ValueError(f"Dataset feature presence metadata lacks: {missing_features}.")
        unavailable_rows = []
        for clip_id in sorted(clip_ids):
            for feature in sorted(required_features):
                if not bool(self.feature_presence.at[clip_id, feature]):
                    unavailable_rows.append({"clip_id": clip_id, "feature": feature})
        if unavailable_rows:
            raise ValueError(
                f"Manifest requires features unavailable for some clips: {unavailable_rows[:10]}."
            )

    def get_clip_chunk(self, clip_id: str) -> int:
        """Return the chunk id containing ``clip_id``."""
        return int(self.clip_index.at[clip_id, "chunk"])

    def get_clip_feature(self, clip_id: str, feature: str) -> Any:
        """Return one feature object for one clip, caching recently used features."""
        key = (clip_id, feature)
        if key in self._clip_feature_cache:
            value = self._clip_feature_cache.pop(key)
            self._clip_feature_cache[key] = value
            return value

        value = self._read_clip_feature(clip_id=clip_id, feature=feature)
        self._clip_feature_cache[key] = value
        if len(self._clip_feature_cache) > self.clip_feature_cache_size:
            _old_key, old_value = self._clip_feature_cache.popitem(last=False)
            if isinstance(old_value, SeekVideoReader):
                old_value.close()
        return value

    def close(self) -> None:
        """Close cached feature handles."""
        for value in self._clip_feature_cache.values():
            if isinstance(value, SeekVideoReader):
                value.close()
        self._clip_feature_cache.clear()

    def _read_clip_feature(self, *, clip_id: str, feature: str) -> Any:
        """Read one clip feature from its local chunk file."""
        if feature == "navigation":
            return ClipNavigation.read(self.dataset_dir / NAVIGATION_RELATIVE_PATH, clip_id)
        chunk_filename = self.features.get_chunk_feature_filename(
            self.get_clip_chunk(clip_id),
            feature,
        )
        chunk_path = self.dataset_dir / chunk_filename
        if chunk_filename.endswith(".parquet"):
            feature_df = pd.read_parquet(chunk_path)
            if "clip_id" in feature_df.columns:
                feature_df = feature_df.set_index("clip_id", drop=False)
            return feature_df.loc[clip_id]
        if chunk_filename.endswith(".zip"):
            with zipfile.ZipFile(chunk_path, "r") as zf:
                clip_files_in_zip = self.features.get_clip_files_in_zip(clip_id, feature)
                if feature == "egomotion":
                    egomotion_df = pd.read_parquet(
                        io.BytesIO(zf.read(clip_files_in_zip["egomotion"]))
                    )
                    return EgomotionState.from_egomotion_df(egomotion_df).create_interpolator(
                        egomotion_df["timestamp"].to_numpy(copy=True)
                    )
                if feature.startswith("camera"):
                    return SeekVideoReader(
                        video_data=io.BytesIO(zf.read(clip_files_in_zip["video"])),
                        timestamps=pd.read_parquet(
                            io.BytesIO(zf.read(clip_files_in_zip["frame_timestamps"]))
                        )["timestamp"].to_numpy(copy=True),
                    )
                return {
                    key: pd.read_parquet(io.BytesIO(zf.read(value)))
                    if value.endswith(".parquet")
                    else io.BytesIO(zf.read(value))
                    for key, value in clip_files_in_zip.items()
                }
        raise ValueError(f"Unexpected feature chunk file extension: {chunk_filename}.")


def _parse_zip_file_map(value: Any) -> Any:
    """Parse the JSON-encoded ``clip_files_in_zip`` feature metadata."""
    if isinstance(value, str):
        return json.loads(value)
    return value
