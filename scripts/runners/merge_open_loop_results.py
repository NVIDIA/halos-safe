# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose config and merge per-rank open-loop result indices."""

from __future__ import annotations

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/open_loop")
def main(config: DictConfig) -> None:
    """Merge rank-local ``result_index.parquet`` files under ``output_dir``."""
    from halos_safe.runtime.distributed import resolve_distributed_context
    from halos_safe.runtime.sharded_artifacts import merge_sharded_result_indices
    from halos_safe.schema.open_loop import OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA

    context = resolve_distributed_context()
    merge_sharded_result_indices(
        config.output_dir,
        OPEN_LOOP_TRAJECTORY_ARTIFACT_SCHEMA,
        world_size=context.world_size,
    )


if __name__ == "__main__":
    main()
