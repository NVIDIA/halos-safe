# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Encode a PAI-AV open-loop manifest into a clip-sharded Halos Safety Reasoner embedding store."""

import os
from contextlib import ExitStack
from tempfile import TemporaryDirectory

import hydra
from omegaconf import DictConfig

from halos_safe.data_utils.reasoner_embeddings import run


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/reasoner_embeddings")
def main(config: DictConfig) -> None:
    with ExitStack() as stack:
        if "HALOS_SLURM_RUN_DIR" in os.environ and "TRITON_CACHE_DIR" not in os.environ:
            # Concurrent GPU workers observed stale file handles in Triton's shared cache.
            cache = stack.enter_context(TemporaryDirectory(prefix="halos-triton-", dir="/tmp"))
            os.environ["TRITON_CACHE_DIR"] = cache
            stack.callback(os.environ.pop, "TRITON_CACHE_DIR")
        run(config)


if __name__ == "__main__":
    main()
