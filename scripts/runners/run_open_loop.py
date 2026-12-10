# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose config and launch the open-loop inference runner."""

from __future__ import annotations

import os

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/open_loop")
def main(config: DictConfig) -> None:
    """Run open-loop evaluation from a Hydra config."""
    cpu_threads = int(config.runtime.cpu_threads)
    cpu_interop_threads = int(config.runtime.cpu_interop_threads)
    if cpu_threads <= 0 or cpu_interop_threads <= 0:
        raise ValueError("runtime.cpu_threads and runtime.cpu_interop_threads must be positive")
    # Limit thread pools in compiled libraries before importing numerical dependencies.
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[variable] = str(cpu_threads)

    from halos_safe.runners.open_loop.runner import run_open_loop

    run_open_loop(config)


if __name__ == "__main__":
    main()
