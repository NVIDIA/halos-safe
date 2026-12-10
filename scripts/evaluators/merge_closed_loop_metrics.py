# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge complete rank-local indices for closed-loop metric artifacts."""

from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from halos_safe.runtime.distributed import resolve_distributed_context
from halos_safe.runtime.sharded_artifacts import merge_sharded_result_indices
from halos_safe.schema.closed_loop_eval import CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/closed_loop_metrics")
def main(config: DictConfig) -> None:
    """Require every source rollout and rank before publishing the merged index."""
    context = resolve_distributed_context()
    output_dir = Path(config.output_dir)
    source = pd.read_parquet(output_dir / "source_index.parquet")
    indices = sorted(output_dir.glob("rank=*/result_index.parquet"))
    merged = pd.concat([pd.read_parquet(path) for path in indices], ignore_index=True)
    columns = list(CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA.identity_columns)
    if set(source[columns].itertuples(index=False, name=None)) != set(
        merged[columns].itertuples(index=False, name=None)
    ):
        raise ValueError("Closed-loop metrics do not cover all source rollouts")
    merge_sharded_result_indices(
        output_dir, CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA, world_size=context.world_size
    )


if __name__ == "__main__":
    main()
