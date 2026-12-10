# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load ground-truth futures for open-loop metrics."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.spatial.transform as spt
import torch
from physical_ai_av.egomotion import EgomotionState
from physical_ai_av.utils import interpolation, tf
from physical_ai_av.utils.interpolation import Interpolator

from halos_safe.data_utils.physical_ai_av import LocalPhysicalAIDataset
from halos_safe.schema.open_loop import OpenLoopTrajectoryRecord


class GroundTruthHorizonError(ValueError):
    """Raised when a trajectory requests GT timestamps outside the clip range."""


class GroundTruthFeatureUnavailableError(ValueError):
    """Raised when an optional GT feature is unavailable for a clip."""


@dataclass(frozen=True)
class ObstacleFutureTrack:
    """One obstacle track interpolated at predicted future timestamps."""

    track_id: object
    future_indices: npt.NDArray[np.int64]
    timestamps_us: npt.NDArray[np.int64]
    tf_rig_obstacle: spt.RigidTransform
    size_lwh_m: npt.NDArray[np.float32]


@dataclass
class _ObstacleTrackState(interpolation.Interpolatable):
    """Obstacle state used by the PAI interpolation utility."""

    pose: spt.RigidTransform = field(
        metadata={
            interpolation.Interpolatable.INTERPOLATION_METHOD_KEY: (
                interpolation.RigidTransformInterpolationMethod(
                    rotation=interpolation.InterpolationMethod.SLERP,
                    translation=interpolation.InterpolationMethod.LINEAR,
                )
            )
        }
    )
    size_lwh_m: npt.NDArray[np.float64] = field(metadata=interpolation.Interpolatable.LINEAR)


@dataclass(frozen=True)
class _ObstacleTrackGroundTruth:
    """One obstacle track represented by a world-frame state interpolator."""

    track_id: object
    min_timestamp_us: int
    max_timestamp_us: int
    interpolator: Interpolator[_ObstacleTrackState]


@dataclass
class _ClipGroundTruth:
    """Ground-truth data cached for one clip."""

    clip_id: str
    egomotion: Interpolator[EgomotionState] | None = None
    transform_tree: tf.TransformTree | None = None
    vehicle_dimensions: pd.Series | None = None
    obstacle_tracks_loaded: bool = False
    obstacle_tracks: list[_ObstacleTrackGroundTruth] | None = None


class OpenLoopGroundTruth:
    """PAI-backed ground-truth access with a clip-level LRU cache."""

    def __init__(self, dataset: LocalPhysicalAIDataset, clip_cache_size: int = 1) -> None:
        """Create a ground-truth loader for one metric runner process."""
        if clip_cache_size <= 0:
            raise ValueError(f"clip_cache_size must be positive, got {clip_cache_size}.")
        self.dataset = dataset
        self.clip_cache_size = clip_cache_size
        self._clip_cache: OrderedDict[str, _ClipGroundTruth] = OrderedDict()

    def future_xyz_rig_m(self, trajectory_record: OpenLoopTrajectoryRecord) -> torch.Tensor:
        """Load ground-truth future rig positions matching a predicted trajectory."""
        future_timestamps_us = _timestamps_to_numpy(trajectory_record.timestamps_us)
        clip_ground_truth = self._clip_ground_truth(trajectory_record.clip_id)
        egomotion = self._egomotion(clip_ground_truth)
        validate_egomotion_covers_timestamps(
            egomotion,
            trajectory_record.clip_id,
            np.concatenate(
                [
                    np.array([trajectory_record.trajectory_frame_timestamp_us], dtype=np.int64),
                    future_timestamps_us,
                ]
            ),
        )
        future_xyz_rig_m = (
            self._transform_tree(clip_ground_truth)
            .lookup_transform(
                target_frame_info=tf.FrameInfo(
                    "rig", int(trajectory_record.trajectory_frame_timestamp_us)
                ),
                source_frame_info=tf.FrameInfo("rig", future_timestamps_us),
            )
            .tf_target_source.translation
        )
        return torch.as_tensor(
            future_xyz_rig_m.astype(np.float32),
            dtype=trajectory_record.plan_xyz_rig_m.dtype,
            device=trajectory_record.plan_xyz_rig_m.device,
        )

    def vehicle_dimensions(self, trajectory_record: OpenLoopTrajectoryRecord) -> pd.Series:
        """Load vehicle dimensions for the clip containing an open-loop record."""
        clip_ground_truth = self._clip_ground_truth(trajectory_record.clip_id)
        if clip_ground_truth.vehicle_dimensions is None:
            clip_ground_truth.vehicle_dimensions = self.dataset.get_clip_feature(
                trajectory_record.clip_id,
                "vehicle_dimensions",
            )
        return clip_ground_truth.vehicle_dimensions

    def obstacle_future_tracks(
        self,
        trajectory_record: OpenLoopTrajectoryRecord,
    ) -> list[ObstacleFutureTrack]:
        """Load obstacle tracks in the eval-time rig frame at predicted future timestamps."""
        future_timestamps_us = _timestamps_to_numpy(trajectory_record.timestamps_us)
        clip_ground_truth = self._clip_ground_truth(trajectory_record.clip_id)
        egomotion = self._egomotion(clip_ground_truth)
        validate_egomotion_covers_timestamps(
            egomotion,
            trajectory_record.clip_id,
            np.concatenate(
                [
                    np.array([trajectory_record.trajectory_frame_timestamp_us], dtype=np.int64),
                    future_timestamps_us,
                ]
            ),
        )
        obstacle_tracks = self._obstacle_track_ground_truths(clip_ground_truth)
        tf_eval_rig_world = (
            self._transform_tree(clip_ground_truth)
            .lookup_transform(
                target_frame_info=tf.FrameInfo(
                    "rig", int(trajectory_record.trajectory_frame_timestamp_us)
                ),
                source_frame_info=tf.FrameInfo("world"),
            )
            .tf_target_source
        )

        obstacle_future_tracks = []
        for obstacle_track in obstacle_tracks:
            future_mask = (obstacle_track.min_timestamp_us <= future_timestamps_us) & (
                future_timestamps_us <= obstacle_track.max_timestamp_us
            )
            if not future_mask.any():
                continue

            future_timestamps_in_track_us = future_timestamps_us[future_mask]
            future_track_state = obstacle_track.interpolator(future_timestamps_in_track_us)
            obstacle_future_tracks.append(
                ObstacleFutureTrack(
                    track_id=obstacle_track.track_id,
                    future_indices=np.flatnonzero(future_mask).astype(np.int64),
                    timestamps_us=future_timestamps_in_track_us,
                    tf_rig_obstacle=tf_eval_rig_world * future_track_state.pose,
                    size_lwh_m=future_track_state.size_lwh_m.astype(np.float32),
                )
            )
        return obstacle_future_tracks

    def _clip_ground_truth(self, clip_id: str) -> _ClipGroundTruth:
        """Return the cached ground-truth data for one clip."""
        if clip_id in self._clip_cache:
            clip_ground_truth = self._clip_cache.pop(clip_id)
            self._clip_cache[clip_id] = clip_ground_truth
            return clip_ground_truth

        clip_ground_truth = _ClipGroundTruth(clip_id=clip_id)
        self._clip_cache[clip_id] = clip_ground_truth
        if len(self._clip_cache) > self.clip_cache_size:
            self._clip_cache.popitem(last=False)
        return clip_ground_truth

    def _egomotion(self, clip_ground_truth: _ClipGroundTruth) -> Interpolator[EgomotionState]:
        """Return cached egomotion for one clip."""
        if clip_ground_truth.egomotion is None:
            clip_ground_truth.egomotion = _load_egomotion(self.dataset, clip_ground_truth.clip_id)
        return clip_ground_truth.egomotion

    def _transform_tree(self, clip_ground_truth: _ClipGroundTruth) -> tf.TransformTree:
        """Return cached transform tree for one clip."""
        if clip_ground_truth.transform_tree is None:
            clip_ground_truth.transform_tree = _build_rig_transform_tree(
                self._egomotion(clip_ground_truth)
            )
        return clip_ground_truth.transform_tree

    def _obstacle_track_ground_truths(
        self,
        clip_ground_truth: _ClipGroundTruth,
    ) -> list[_ObstacleTrackGroundTruth]:
        """Return cached obstacle track interpolators for one clip."""
        if clip_ground_truth.obstacle_tracks_loaded:
            if clip_ground_truth.obstacle_tracks is None:
                raise GroundTruthFeatureUnavailableError(
                    f"Clip {clip_ground_truth.clip_id} has no obstacle.offline ground truth."
                )
            return clip_ground_truth.obstacle_tracks

        has_obstacles = self.dataset.feature_presence.at[
            clip_ground_truth.clip_id,
            "obstacle.offline",
        ]
        if not bool(has_obstacles):
            clip_ground_truth.obstacle_tracks_loaded = True
            raise GroundTruthFeatureUnavailableError(
                f"Clip {clip_ground_truth.clip_id} has no obstacle.offline ground truth."
            )

        obstacle_df = self.dataset.get_clip_feature(
            clip_ground_truth.clip_id,
            "obstacle.offline",
        )["obstacle.offline"]
        clip_ground_truth.obstacle_tracks = _load_obstacle_track_ground_truths(
            clip_id=clip_ground_truth.clip_id,
            obstacle_df=obstacle_df,
            egomotion=self._egomotion(clip_ground_truth),
            transform_tree=self._transform_tree(clip_ground_truth),
        )
        clip_ground_truth.obstacle_tracks_loaded = True
        return clip_ground_truth.obstacle_tracks


def _timestamps_to_numpy(timestamps_us: torch.Tensor) -> npt.NDArray[np.int64]:
    """Return a one-dimensional int64 timestamp array."""
    timestamps = timestamps_us.detach().cpu().numpy().astype(np.int64, copy=False)
    if timestamps.ndim != 1:
        raise ValueError(f"timestamps_us must be [T], got {tuple(timestamps.shape)}.")
    if timestamps.size == 0:
        raise ValueError("timestamps_us must be non-empty.")
    return timestamps


def validate_egomotion_covers_timestamps(
    egomotion: Interpolator[EgomotionState],
    clip_id: str,
    timestamps_us: npt.NDArray[np.int64],
) -> None:
    """Validate that all requested timestamps are covered by egomotion."""
    egomotion_timestamps_us = np.asarray(egomotion.timestamps, dtype=np.int64)
    if egomotion_timestamps_us.ndim != 1 or egomotion_timestamps_us.size == 0:
        raise ValueError("egomotion timestamps must be a non-empty one-dimensional array.")
    requested_min_us = int(timestamps_us.min())
    requested_max_us = int(timestamps_us.max())
    egomotion_min_us = int(egomotion_timestamps_us[0])
    egomotion_max_us = int(egomotion_timestamps_us[-1])
    if requested_min_us < egomotion_min_us or requested_max_us > egomotion_max_us:
        raise GroundTruthHorizonError(
            f"Clip {clip_id} requests GT timestamps [{requested_min_us}, "
            f"{requested_max_us}] outside egomotion range "
            f"[{egomotion_min_us}, {egomotion_max_us}]."
        )


def _build_rig_transform_tree(
    egomotion: Interpolator[EgomotionState],
) -> tf.TransformTree:
    """Build the world-rooted transform tree for timestamped rig poses."""
    transform_tree = tf.TransformTree(root_frame_id="world")
    transform_tree.add_transform("world", "rig", egomotion)
    return transform_tree


def _load_egomotion(
    dataset: LocalPhysicalAIDataset,
    clip_id: str,
) -> Interpolator[EgomotionState]:
    """Load the egomotion interpolator for one clip."""
    return dataset.get_clip_feature(clip_id, "egomotion")


def _load_obstacle_track_ground_truths(
    *,
    clip_id: str,
    obstacle_df: pd.DataFrame,
    egomotion: Interpolator[EgomotionState],
    transform_tree: tf.TransformTree,
) -> list[_ObstacleTrackGroundTruth]:
    """Load obstacle labels as world-frame track interpolators."""
    if obstacle_df.empty:
        return []
    if not obstacle_df["reference_frame"].eq("rig").all():
        raise ValueError("Obstacle ground truth must use the rig reference frame.")

    validate_egomotion_covers_timestamps(
        egomotion,
        clip_id,
        obstacle_df["reference_frame_timestamp_us"].to_numpy(dtype=np.int64),
    )
    obstacle_tracks = []
    for track_id, track_df in obstacle_df.groupby("track_id"):
        obstacle_track = _load_obstacle_track_ground_truth(
            track_id=track_id,
            track_df=track_df,
            transform_tree=transform_tree,
        )
        if obstacle_track is not None:
            obstacle_tracks.append(obstacle_track)
    return obstacle_tracks


def _load_obstacle_track_ground_truth(
    *,
    track_id: object,
    track_df: pd.DataFrame,
    transform_tree: tf.TransformTree,
) -> _ObstacleTrackGroundTruth | None:
    """Load one obstacle track as a world-frame state interpolator."""
    if not track_df["timestamp_us"].is_unique:
        raise ValueError(f"Duplicate obstacle timestamps for track_id={track_id}.")
    if len(track_df) < 2:
        return None

    track_df = track_df.sort_values("timestamp_us")
    track_timestamps_us = track_df["timestamp_us"].to_numpy(dtype=np.int64)
    tf_world_label_rig = transform_tree.lookup_transform(
        target_frame_info=tf.FrameInfo("world"),
        source_frame_info=tf.FrameInfo(
            "rig",
            track_df["reference_frame_timestamp_us"].to_numpy(dtype=np.int64),
        ),
    ).tf_target_source
    tf_label_rig_obstacle = spt.RigidTransform.from_components(
        rotation=spt.Rotation.from_quat(
            track_df[["orientation_x", "orientation_y", "orientation_z", "orientation_w"]].to_numpy(
                dtype=np.float64
            )
        ),
        translation=track_df[["center_x", "center_y", "center_z"]].to_numpy(dtype=np.float64),
    )
    track_state = _ObstacleTrackState(
        pose=tf_world_label_rig * tf_label_rig_obstacle,
        size_lwh_m=track_df[["size_x", "size_y", "size_z"]].to_numpy(dtype=np.float64),
    )
    return _ObstacleTrackGroundTruth(
        track_id=track_id,
        min_timestamp_us=int(track_timestamps_us[0]),
        max_timestamp_us=int(track_timestamps_us[-1]),
        interpolator=track_state.create_interpolator(track_timestamps_us),
    )
