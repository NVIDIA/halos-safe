# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic PhysicalAI tables shared by the halos_safe tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


def egomotion_frame(times_s: np.ndarray, xyz: np.ndarray, yaw: np.ndarray) -> pd.DataFrame:
    """Build a PhysicalAI egomotion table from world positions and yaw angles.

    Args:
        times_s: (N,) sample times in seconds on the clip clock.
        xyz: (N, 3) rig positions in the world frame.
        yaw: (N,) rig heading about world +z in radians.

    Returns:
        Egomotion rows with ``timestamp`` (int64 microseconds), ``x, y, z`` and the rig-to-world
        quaternion ``qx, qy, qz, qw`` (scalar last).
    """
    quaternions = Rotation.from_euler("z", np.asarray(yaw).reshape(-1, 1)).as_quat()
    return pd.DataFrame(
        {
            "timestamp": np.round(times_s * 1e6).astype(np.int64),
            "x": xyz[:, 0],
            "y": xyz[:, 1],
            "z": xyz[:, 2],
            "qx": quaternions[:, 0],
            "qy": quaternions[:, 1],
            "qz": quaternions[:, 2],
            "qw": quaternions[:, 3],
        }
    )
