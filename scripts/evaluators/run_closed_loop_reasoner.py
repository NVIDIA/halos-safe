# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run Halos Safety Reasoner evaluation with CPU evidence workers and a localhost vLLM server."""

import os

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/closed_loop_reasoner")
def main(config: DictConfig) -> None:
    """Limit CPU pools before importing numerical libraries and launch the Halos Safety Reasoner pass."""
    threads = int(config.runtime.cpu_threads)
    if threads <= 0:
        raise ValueError("CPU thread count must be positive")
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "POLARS_MAX_THREADS",
    ):
        os.environ[name] = str(threads)
    from halos_safe.evaluators.closed_loop.reasoner.runner import run_closed_loop_reasoner

    run_closed_loop_reasoner(config)


if __name__ == "__main__":
    main()
