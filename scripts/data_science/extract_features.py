# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materialize recorded scenario features and x4val columns from a policy snapshot."""

import hydra
from omegaconf import DictConfig, OmegaConf

from halos_safe.data_science.datasets.features import augment_dataset


@hydra.main(
    version_base=None, config_path="../../configs", config_name="data_science/extract_features"
)
def main(config: DictConfig) -> None:
    """Run the configured feature extractors and write reusable Parquets."""
    augment_dataset(OmegaConf.to_container(config, resolve=True))


if __name__ == "__main__":
    main()
