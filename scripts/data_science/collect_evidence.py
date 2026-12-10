# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a per-policy dataset from completed open-loop and closed-loop evaluations."""

import hydra
from omegaconf import DictConfig, OmegaConf

from halos_safe.data_science.datasets.pairing import build_dataset


@hydra.main(
    version_base=None, config_path="../../configs", config_name="data_science/build_dataset"
)
def main(config: DictConfig) -> None:
    """Export paired measurements and unmatched open-loop inputs with one resolved config."""
    build_dataset(OmegaConf.to_container(config, resolve=True))


if __name__ == "__main__":
    main()
