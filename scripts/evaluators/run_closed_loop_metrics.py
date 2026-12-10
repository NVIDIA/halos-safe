# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run postprocessing metrics on completed AlpaSim logs."""

import os

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/closed_loop_metrics")
def main(config: DictConfig) -> None:
    """Set CPU pools before importing numerical dependencies and evaluate the logs."""
    threads = int(config.runtime.cpu_threads)
    if threads <= 0 or int(config.runtime.cpu_interop_threads) <= 0:
        raise ValueError("CPU thread limits must be positive")
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[name] = str(threads)
    from halos_safe.evaluators.closed_loop.runner import run_closed_loop_metrics

    run_closed_loop_metrics(config)


if __name__ == "__main__":
    main()
