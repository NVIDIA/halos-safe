# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distributed runtime helpers"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DistributedContext:
    """Resolved process identity for a multi-rank run."""

    rank: int
    world_size: int
    local_rank: int


def resolve_distributed_context() -> DistributedContext:
    """Resolve rank information from torchrun or Slurm environment variables."""
    if "RANK" in os.environ:
        return DistributedContext(
            rank=int(os.environ["RANK"]),
            world_size=int(os.environ["WORLD_SIZE"]),
            local_rank=int(os.environ["LOCAL_RANK"]),
        )
    if "SLURM_PROCID" in os.environ:
        return DistributedContext(
            rank=int(os.environ["SLURM_PROCID"]),
            world_size=int(os.environ["SLURM_NTASKS"]),
            local_rank=int(os.environ["SLURM_LOCALID"]),
        )
    return DistributedContext(rank=0, world_size=1, local_rank=0)


def resolve_torch_device(device_name: str, local_rank: int) -> torch.device:
    """Resolve and initialize the torch device for this rank."""
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name != "cuda":
        raise ValueError(f"Unsupported device={device_name!r}; use 'cuda' or 'cpu'.")
    if not torch.cuda.is_available():
        raise RuntimeError("Requested device is 'cuda', but CUDA is not available.")
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)
