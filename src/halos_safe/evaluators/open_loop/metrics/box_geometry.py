# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared oriented BEV boxes for open-loop collision and clearance metrics."""

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.spatial.transform as spt
import torch

from halos_safe.schema.open_loop import OpenLoopTrajectoryRecord


def predicted_ego_boxes(
    trajectory_record: OpenLoopTrajectoryRecord,
    vehicle_dimensions: pd.Series,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    """Return predicted ego BEV box centers, yaws, and length/width."""
    plan_xyz_rig_m = (
        trajectory_record.plan_xyz_rig_m.detach()
        .cpu()
        .numpy()
        .astype(
            np.float32,
            copy=False,
        )
    )
    plan_yaw_rad = _yaw_from_quat_wxyz(
        trajectory_record.plan_quat_rig_wxyz.detach().cpu().numpy(),
    )
    forward_xy = np.stack([np.cos(plan_yaw_rad), np.sin(plan_yaw_rad)], axis=-1)
    center_xy_m = plan_xyz_rig_m[:, :2] + forward_xy * np.float32(
        vehicle_dimensions["rear_axle_to_bbox_center"]
    )
    return (
        center_xy_m.astype(np.float32),
        plan_yaw_rad.astype(np.float32),
        np.array(
            [vehicle_dimensions["length"], vehicle_dimensions["width"]],
            dtype=np.float32,
        ),
    )


def oriented_boxes_overlap_xy(
    *,
    ego_center_xy_m: npt.NDArray[np.float32],
    ego_yaw_rad: npt.NDArray[np.float32],
    ego_length_width_m: npt.NDArray[np.float32],
    obstacle_center_xy_m: npt.NDArray[np.float32],
    obstacle_yaw_rad: npt.NDArray[np.float32],
    obstacle_length_width_m: npt.NDArray[np.float32],
) -> npt.NDArray[np.bool_]:
    """Return per-timestep BEV overlap between predicted ego and obstacle boxes."""
    return _box_corners_overlap(
        box_corners_xy(ego_center_xy_m, ego_yaw_rad, ego_length_width_m),
        box_corners_xy(obstacle_center_xy_m, obstacle_yaw_rad, obstacle_length_width_m),
    ).numpy()


def box_corners_xy(
    center_xy_m: npt.NDArray[np.float32],
    yaw_rad: npt.NDArray[np.float32],
    length_width_m: npt.NDArray[np.float32],
) -> torch.Tensor:
    """Return matching oriented footprints as a ``[T, 4, 2]`` float32 tensor."""
    return _xyrot_to_corners(
        torch.from_numpy(center_xy_m),
        _yaw_to_rotation_matrix(torch.from_numpy(yaw_rad)),
        torch.from_numpy(length_width_m).expand(len(center_xy_m), 2),
    )


def box_corners_distance_m(corners_a: torch.Tensor, corners_b: torch.Tensor) -> torch.Tensor:
    """Return exact Euclidean gaps between matching convex rectangular footprints.

    Args:
        corners_a: ``[T, 4, 2]`` first box corners in perimeter order, in meters.
        corners_b: ``[T, 4, 2]`` second box corners in the same coordinate frame.

    Returns:
        ``[T]`` nonnegative distances in meters, with zero for contact or overlap.
    """
    distances_squared = []
    for points, corners in ((corners_a, corners_b), (corners_b, corners_a)):
        edges = corners.roll(-1, dims=1) - corners
        offsets = points[:, :, None, :] - corners[:, None, :, :]
        fractions = (
            (offsets * edges[:, None, :, :]).sum(dim=-1)
            / edges.square().sum(dim=-1).clamp_min(1e-12)[:, None, :]
        ).clamp(0, 1)
        differences = offsets - fractions[..., None] * edges[:, None, :, :]
        distances_squared.append(differences.square().sum(dim=-1).amin(dim=(1, 2)))
    distances = torch.minimum(*distances_squared).sqrt()
    return distances.masked_fill(_box_corners_overlap(corners_a, corners_b), 0)


def _xyrot_to_corners(
    xy_m: torch.Tensor,
    rot: torch.Tensor,
    length_width_m: torch.Tensor,
) -> torch.Tensor:
    """Return oriented BEV rectangle corners."""
    unit_corners = torch.tensor(
        [
            [-0.5, -0.5],
            [0.5, -0.5],
            [0.5, 0.5],
            [-0.5, 0.5],
        ],
        dtype=xy_m.dtype,
        device=xy_m.device,
    )
    corners = length_width_m.unsqueeze(-2) * unit_corners
    corners = (rot.unsqueeze(-3) @ corners.unsqueeze(-1)).squeeze(-1)
    return corners + xy_m.unsqueeze(-2)


def _yaw_to_rotation_matrix(yaw_rad: torch.Tensor) -> torch.Tensor:
    """Return BEV rotation matrices from yaw angles."""
    cos_yaw = torch.cos(yaw_rad)
    sin_yaw = torch.sin(yaw_rad)
    return torch.stack(
        [
            torch.stack([cos_yaw, -sin_yaw], dim=-1),
            torch.stack([sin_yaw, cos_yaw], dim=-1),
        ],
        dim=-2,
    )


def _box_corners_overlap(
    corners_a: torch.Tensor,
    corners_b: torch.Tensor,
) -> torch.Tensor:
    """Return pairwise overlap for matching oriented rectangles."""
    axes = torch.stack(
        [
            corners_a[:, 1] - corners_a[:, 0],
            corners_a[:, 3] - corners_a[:, 0],
            corners_b[:, 1] - corners_b[:, 0],
            corners_b[:, 3] - corners_b[:, 0],
        ],
        dim=1,
    )
    axes = axes / torch.linalg.norm(axes, dim=-1, keepdim=True).clamp_min(1e-12)
    projection_a = torch.einsum("tad,tpd->tap", axes, corners_a)
    projection_b = torch.einsum("tad,tpd->tap", axes, corners_b)
    min_a = projection_a.min(dim=-1).values
    max_a = projection_a.max(dim=-1).values
    min_b = projection_b.min(dim=-1).values
    max_b = projection_b.max(dim=-1).values
    return ((max_a >= min_b) & (max_b >= min_a)).all(dim=-1)


def _yaw_from_quat_wxyz(quat_wxyz: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Return yaw from scalar-first quaternions."""
    quat_xyzw = np.concatenate([quat_wxyz[:, 1:], quat_wxyz[:, :1]], axis=-1)
    return _yaw_from_quat_xyzw(quat_xyzw)


def _yaw_from_quat_xyzw(
    quat_xyzw: npt.NDArray[np.floating],
) -> npt.NDArray[np.float32]:
    """Return yaw from scalar-last quaternions."""
    return yaw_from_rotation(spt.Rotation.from_quat(quat_xyzw)).astype(np.float32)


def yaw_from_rotation(rotation: spt.Rotation) -> npt.NDArray[np.float32]:
    """Return z-axis yaw from a SciPy rotation."""
    matrix = rotation.as_matrix()
    if matrix.ndim == 2:
        matrix = matrix[None]
    return np.arctan2(matrix[:, 1, 0], matrix[:, 0, 0]).astype(np.float32)
