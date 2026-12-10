# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare direct control variates or X4Val with Monte Carlo on extracted tables."""

import hydra
from halos_safe.data_science.estimation import run_estimation
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../../configs", config_name="data_science/estimate")
def main(config: DictConfig) -> None:
    """Write full-dataset confidence bounds and equivalent MC scene counts."""
    run_estimation(config)


if __name__ == "__main__":
    main()
