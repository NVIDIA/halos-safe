# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialization helpers shared by persisted artifact schemas."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def ensure_torch_weights_only_loadable(value: Any) -> Any:
    """Return a ``torch.load(weights_only=True)`` compatible payload."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value).cpu()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {key: ensure_torch_weights_only_loadable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [ensure_torch_weights_only_loadable(item) for item in value]
    if isinstance(value, tuple):
        return tuple(ensure_torch_weights_only_loadable(item) for item in value)
    raise TypeError(f"Unsupported artifact payload type: {type(value).__name__}.")
