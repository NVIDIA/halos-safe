# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Index a completed distributed Halos Safety Reasoner embedding extraction."""

import hydra
from omegaconf import DictConfig

from halos_safe.data_utils.reasoner_embeddings import merge_store, prepare_store


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/reasoner_embeddings")
def main(config: DictConfig) -> None:
    merge_store(*prepare_store(config))


if __name__ == "__main__":
    main()
