# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Extract recorded, historical scenario vectors on the clip-relative clock."""

import numpy as np
import pandas as pd

from halos_safe.data_utils.embeddings import Embeddings


def extract_scenario_embeddings(
    references: pd.DataFrame, store_dir: str, max_offset_us: int
) -> pd.DataFrame:
    """Associate the latest stored embedding whose context ends before each reference.

    Args:
        references: Unique ``clip_id``, ``timestamp_us`` rows, in requested output order.
        store_dir: Indexed embedding store containing ``clip_index.parquet``.
        max_offset_us: Inclusive maximum embedding age in clip-relative microseconds.

    Returns:
        An aligned frame of float32 vectors in values, and actual context bounds in
        start_us/end_us. Missing historical matches fail lookup.
    """
    if type(max_offset_us) is not int or max_offset_us < 0:
        raise ValueError("Embedding maximum age must be a nonnegative integer")
    store = Embeddings(store_dir)
    if store.clip_index.index.duplicated().any():
        raise ValueError("Embedding clip index contains duplicate identities")
    rows = []
    try:
        for row in references.itertuples(index=False):
            match = store.get_embedding(
                row.clip_id, row.timestamp_us, max_offset_us, strategy="nearest_historical"
            )
            if match is None:
                raise ValueError(f"No historical embedding for {row.clip_id} at {row.timestamp_us}")
            rows.append(
                {
                    "values": match.embedding,
                    "start_us": match.start_timestamp,
                    "end_us": match.end_timestamp,
                }
            )
    finally:
        store.close()
    return pd.DataFrame(rows, index=references.index)


def extract_egomotion(references: pd.DataFrame, dataset_dir: str) -> pd.DataFrame:
    """Extract current speed and longitudinal/lateral acceleration from recorded motion.

    Args:
        references: Unique ``clip_id``, ``timestamp_us`` rows, in requested output order.
        dataset_dir: Materialized PAI-AV dataset containing the egomotion feature archives.

    Returns:
        Aligned float32 vectors containing speed (3D velocity norm, m/s), longitudinal
        acceleration (rig +x, m/s²), and lateral acceleration (rig +y/left, m/s²).
        Both sample bounds equal the latest recorded timestamp at or before the reference.
        References outside the recorded range fail. Read raw values to avoid interpolation
        that depends on future recordings.
    """
    from physical_ai_av.egomotion import EgomotionState
    from physical_ai_av.utils.interpolation import Interpolator

    from halos_safe.data_utils.physical_ai_av import LocalPhysicalAIDataset

    dataset = LocalPhysicalAIDataset(dataset_dir, clip_feature_cache_size=4)
    rows = []
    try:
        dataset.validate_manifest_features(set(references.clip_id), {"egomotion"})
        for row in references.itertuples(index=False):
            motion: Interpolator[EgomotionState] = dataset.get_clip_feature(
                row.clip_id, "egomotion"
            )
            index = int(np.searchsorted(motion.timestamps, row.timestamp_us, side="right")) - 1
            if (
                row.timestamp_us < 0
                or index < 0
                or row.timestamp_us > motion.timestamps[-1]
            ):
                raise ValueError(
                    f"No current egomotion sample for {row.clip_id} at {row.timestamp_us}"
                )
            acceleration = motion.values.pose.rotation[index].inv().apply(
                motion.values.acceleration[index]
            )
            values = np.array(
                [np.linalg.norm(motion.values.velocity[index]), *acceleration[:2]],
                dtype=np.float32,
            )
            timestamp_us = int(motion.timestamps[index])
            rows.append({"values": values, "start_us": timestamp_us, "end_us": timestamp_us})
    finally:
        dataset.close()
    return pd.DataFrame(rows, index=references.index)
