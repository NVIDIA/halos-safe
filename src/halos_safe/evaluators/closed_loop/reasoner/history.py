# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Construct the checkpoint recipe's observed ego and actor histories."""

import math

from halos_safe.evaluators.closed_loop.reasoner.bev import transform_track


def observed_ego_motion(camera_frames: list[dict], map_frames: list[dict]) -> dict:
    """Project sampled logged ego poses without copying labels or simulator fault scores.

    Args:
        camera_frames: Ordered logged camera frame IDs and approximate camera/log times.
        map_frames: Matching admitted map-cache records containing local-world ego poses.

    Returns:
        One row per supplied frame, with planar displacement and wrapped heading
        relative to the earliest available pose. Missing poses produce null coordinates,
        including frames before the origin. Source time offsets remain explicit.

    Raises:
        ValueError: Frames disagree, times are unordered, or available poses are invalid.
    """
    if len(camera_frames) != len(map_frames) or not camera_frames:
        raise ValueError("Ego motion requires matching nonempty camera and pose frames")
    poses = []
    previous_time = -math.inf
    for camera, frame in zip(camera_frames, map_frames, strict=True):
        if (
            frame["camera_id"] != camera["front_id"]
            or frame["actor_geometry_id"] != camera["bev_id"]
            or frame["video_time_s"] != camera["video_time_s"]
            or frame["geometry_log_time_s"] != camera["geometry_log_time_s"]
        ):
            raise ValueError("Ego pose and camera frame alignment differs")
        timestamp = frame["video_time_s"]
        if (
            type(timestamp) not in (int, float)
            or not math.isfinite(timestamp)
            or timestamp < previous_time
        ):
            raise ValueError("Ego motion timestamps must be finite and ordered")
        previous_time = timestamp
        position = frame["ego_position_relative_to_first_logged_position_m"]
        rotation = frame["ego_rotation_local_xyzw"]
        if position is None or rotation is None:
            poses.append(None)
            continue
        if len(position) != 3 or len(rotation) != 4:
            raise ValueError("Ego position and XYZW quaternion have invalid dimensions")
        if not all(
            type(value) in (int, float) and math.isfinite(value)
            for value in [
                *position,
                *rotation,
                frame["ego_pose_offset_ms"],
                frame["geometry_log_time_s"],
            ]
        ):
            raise ValueError("Available ego poses require finite geometry and timing")
        norm = math.sqrt(sum(value * value for value in rotation))
        if abs(norm - 1.0) > 0.001:
            raise ValueError("Ego orientation must be a unit quaternion")
        poses.append(
            {
                "ego_position_relative_to_first_logged_position_m": position,
                "ego_rotation_local_xyzw": [value / norm for value in rotation],
            }
        )
    origin_index = next((index for index, pose in enumerate(poses) if pose is not None), None)
    observations = []
    for frame, pose in zip(map_frames, poses, strict=True):
        if pose is None:
            observations.append(
                [frame["actor_geometry_id"], frame["video_time_s"], None, None, None, None]
            )
            continue
        origin = poses[origin_index]
        position = transform_track([0.0, 0.0], pose, origin)
        direction = transform_track([1.0, 0.0], pose, origin) - position
        heading = math.atan2(float(direction[1]), float(direction[0]))
        observations.append(
            [
                frame["actor_geometry_id"],
                frame["video_time_s"],
                round(float(position[0]), 3),
                round(float(position[1]), 3),
                round(heading, 3),
                frame["ego_pose_offset_ms"],
            ]
        )
    return {
        "available": origin_index is not None,
        "origin_frame_id": map_frames[origin_index]["actor_geometry_id"]
        if origin_index is not None
        else None,
        "origin_video_time_s": map_frames[origin_index]["video_time_s"]
        if origin_index is not None
        else None,
        "columns": [
            "frame_id",
            "video_time_s",
            "forward_from_origin_m",
            "left_from_origin_m",
            "heading_change_from_origin_rad",
            "ego_pose_offset_ms",
        ],
        "observations": observations,
    }


def latest_actor_positions(context: dict) -> dict:
    """Project the latest synchronized sampled observation into a complete actor table.

    Args:
        context: Admitted camera context with its compact, synchronized actor geometry.

    Returns:
        Observable actor IDs, classes, signed ego-frame centers and headings, with the
        source frame and timing. Missing geometry is distinct from an empty observation.
        Labels, causal claims and other unlisted fields never enter the table.
    """
    geometry = context["actor_geometry"]
    if geometry["row_encoding"] != "zero_based_actor_index_and_property_index_v1" or geometry[
        "columns"
    ] != [
        "actor_index",
        "center_forward_m",
        "center_left_m",
        "heading_rad",
        "property_index",
        "clipped_in_original_bev",
    ]:
        raise ValueError("Unsupported actor position encoding")
    if geometry["property_columns"] != ["actor_class", "length_m", "width_m"]:
        raise ValueError("Unsupported actor property encoding")
    frames = geometry["frames"]
    if len(frames) != len(context["frames"]):
        raise ValueError("Actor and camera frame counts differ")
    synchronized = []
    for frame, camera in zip(frames, context["frames"], strict=True):
        if (
            frame["id"] != camera["bev_id"]
            or frame["video_time_s"] != camera["video_time_s"]
            or frame["geometry_log_time_s"] != camera["geometry_log_time_s"]
            or type(frame["video_time_s"]) not in (int, float)
            or not math.isfinite(frame["video_time_s"])
            or type(frame["synchronized"]) is not bool
        ):
            raise ValueError("Actor and camera frame alignment differs")
        if frame["synchronized"]:
            if not all(
                type(frame[key]) in (int, float) and math.isfinite(frame[key])
                for key in ["geometry_log_time_s", "actor_snapshot_offset_ms"]
            ):
                raise ValueError("Synchronized actor observation lacks finite timing")
            synchronized.append(frame)
    if not synchronized:
        return {"available": False, "reason": "No synchronized sampled actor observation"}
    frame = max(synchronized, key=lambda item: item["video_time_s"])
    rows = []
    seen = {}
    for actor in frame["actors"]:
        if len(actor) != 6:
            raise ValueError("Actor observation has an invalid column count")
        actor_index, forward, left, heading, property_index, _ = actor
        if (
            type(actor_index) is not int
            or not 0 <= actor_index < len(geometry["actor_ids"])
            or type(property_index) is not int
            or not 0 <= property_index < len(geometry["properties"])
            or not all(
                type(value) in (int, float) and math.isfinite(value)
                for value in [forward, left, heading]
            )
        ):
            raise ValueError("Actor observation has an invalid identity or position")
        actor_id = geometry["actor_ids"][actor_index]
        if not isinstance(actor_id, str):
            raise ValueError("Actor observation has an invalid actor ID")
        observation = tuple(actor)
        if actor_id in seen:
            if seen[actor_id] != observation:
                raise ValueError("Actor ID has conflicting observations in one snapshot")
            continue
        seen[actor_id] = observation
        actor_class = geometry["properties"][property_index][0]
        if actor_class is not None and not isinstance(actor_class, str):
            raise ValueError("Actor class must be a string or unknown")
        rows.append([actor_id, actor_class, forward, left, heading])
    return {
        "available": True,
        "frame_id": frame["id"],
        "video_time_s": frame["video_time_s"],
        "geometry_log_time_s": frame["geometry_log_time_s"],
        "actor_snapshot_offset_ms": frame["actor_snapshot_offset_ms"],
        "columns": ["actor_id", "class", "center_forward_m", "center_left_m", "heading_rad"],
        "actors": sorted(rows, key=lambda item: item[0]),
    }


def observed_actor_history(
    context: dict,
    map_frames: list[dict],
    actor_frame: str = "initial_ego",
    history_sampling: str = "uniform",
) -> dict:
    """Express four actor snapshots in a declared frame while retaining ego motion.

    Args:
        context: Admitted camera context and indexed actor observations.
        map_frames: Matching admitted observed ego poses, with source timing offsets.
        actor_frame: Initial ego frame or the current ego frame at each observation.
        history_sampling: Uniform indices or valid observations replacing unavailable slots.

    Returns:
        A target-free, deterministic table retaining every actor at four uniformly
        spaced source indices, including both endpoints. Missing poses and unsynchronized
        observations remain explicit. No interpolation, nearest-actor pruning, inferred
        contact, or responsibility is performed. IDs are source identities, not independently
        verified physical tracks. Actor values are validated only for emitted snapshots;
        alignment and ego poses are validated for all source frames. Full-source anomalies
        remain separate audit findings. This helper does not activate a training recipe.

    Raises:
        ValueError: Alignment, emitted actor identities, ego poses, or times are invalid.
    """
    if actor_frame not in ("initial_ego", "current_ego"):
        raise ValueError("Unknown actor history reference frame")
    if history_sampling not in ("uniform", "valid_observations"):
        raise ValueError("Unknown actor history sampling policy")
    ego = observed_ego_motion(context["frames"], map_frames)
    geometry = context["actor_geometry"]
    if len(geometry["frames"]) != len(map_frames):
        raise ValueError("Actor history frame counts differ")
    if len(set(geometry["actor_ids"])) != len(geometry["actor_ids"]):
        raise ValueError("Actor dictionary contains duplicate identities")
    count = len(geometry["frames"])
    indices = sorted({round(i * (count - 1) / 3) for i in range(4)})
    tables = []
    invalid_actor_indices = []
    for index, (camera, actors) in enumerate(
        zip(context["frames"], geometry["frames"], strict=True)
    ):
        validated = actors if index in indices else {**actors, "actors": []}
        single = {
            "frames": [camera],
            "actor_geometry": {**geometry, "frames": [validated]},
        }
        if history_sampling == "valid_observations":
            # Alignment and timing errors must still fail, even for unused observations.
            single["actor_geometry"]["frames"] = [{**actors, "actors": []}]
            latest_actor_positions(single)
            single["actor_geometry"]["frames"] = [actors]
            try:
                table = latest_actor_positions(single)
            except ValueError:
                invalid_actor_indices.append(index)
                table = {"available": False, "reason": "Invalid actor observation"}
            tables.append(table)
        else:
            tables.append(latest_actor_positions(single))
    poses = []
    for frame in map_frames:
        position = frame["ego_position_relative_to_first_logged_position_m"]
        rotation = frame["ego_rotation_local_xyzw"]
        if position is None or rotation is None:
            poses.append(None)
        else:
            norm = math.sqrt(sum(value * value for value in rotation))
            poses.append(
                {
                    "ego_position_relative_to_first_logged_position_m": position,
                    "ego_rotation_local_xyzw": [value / norm for value in rotation],
                }
            )
    origin = next((pose for pose in poses if pose is not None), None)
    coverage = None
    if history_sampling == "valid_observations":
        usable = {index for index in range(count) if tables[index]["available"] and poses[index]}
        selected = set(indices) & usable
        replacements = []
        unavailable = [index for index in indices if index not in usable]
        for index in unavailable:
            candidates = usable - selected
            if not candidates:
                selected.add(index)
                continue
            replacement = min(
                candidates,
                key=lambda candidate: (
                    abs(
                        context["frames"][candidate]["video_time_s"]
                        - context["frames"][index]["video_time_s"]
                    ),
                    candidate,
                ),
            )
            selected.add(replacement)
            replacements.append([index, replacement])
        indices = sorted(selected)
        coverage = {
            "usable_source_observations": len(usable),
            "unavailable_source_frame_ids": [
                context["frames"][index]["bev_id"] for index in range(count) if index not in usable
            ],
            "invalid_actor_frame_ids": [
                context["frames"][index]["bev_id"] for index in invalid_actor_indices
            ],
            "replaced_source_indices": replacements,
            "unavailable_selected_observations": len(set(indices) - usable),
        }
    actor_ids = sorted(
        {
            row[0]
            for index in indices
            if tables[index]["available"]
            for row in tables[index]["actors"]
        }
    )
    actor_index = {identity: index for index, identity in enumerate(actor_ids)}
    observations = []
    for index in indices:
        table, pose = tables[index], poses[index]
        camera = context["frames"][index]
        frame = geometry["frames"][index]
        rows = []
        if table["available"]:
            for identity, category, forward, left, heading in table["actors"]:
                coordinates = [None, None, None]
                if pose is not None and actor_frame == "current_ego":
                    coordinates = [round(value, 3) for value in (forward, left, heading)]
                elif pose is not None:
                    position = transform_track([forward, left], pose, origin)
                    direction = (
                        transform_track(
                            [forward + math.cos(heading), left + math.sin(heading)], pose, origin
                        )
                        - position
                    )
                    coordinates = [
                        round(float(position[0]), 3),
                        round(float(position[1]), 3),
                        round(math.atan2(float(direction[1]), float(direction[0])), 3),
                    ]
                rows.append([actor_index[identity], category, *coordinates])
        observations.append(
            {
                "source_frame_index": index,
                "frame_id": camera["bev_id"],
                "video_time_s": camera["video_time_s"],
                "geometry_log_time_s": camera["geometry_log_time_s"],
                "actor_observation_available": table["available"],
                "ego_pose_available": pose is not None,
                "actor_snapshot_offset_ms": frame["actor_snapshot_offset_ms"]
                if table["available"]
                else None,
                "ego": ego["observations"][index][2:],
                "actors": rows,
            }
        )
    result = {
        "version": "observed-actor-ego-four-snapshots-v1",
        "coordinate_frame": "initial_ego_forward_left_m_heading_rad",
        "origin_frame_id": ego["origin_frame_id"],
        "origin_video_time_s": ego["origin_video_time_s"],
        "source_frame_count": count,
        "sampling": "four_uniform_source_indices_including_endpoints_no_interpolation",
        "actor_ids": actor_ids,
        "actor_columns": ["actor_index", "class", "forward_m", "left_m", "heading_rad"],
        "ego_columns": ["forward_m", "left_m", "heading_rad", "ego_pose_offset_ms"],
        "observations": observations,
    }
    if actor_frame == "current_ego":
        result["version"] = "observed-actor-ego-four-snapshots-current-ego-v1"
        del result["coordinate_frame"]
        result["actor_coordinate_frame"] = "per_snapshot_ego_forward_left_m_heading_rad"
        result["ego_coordinate_frame"] = "initial_ego_forward_left_m_heading_rad"
    if coverage is not None:
        result["version"] += "-valid-observations-v1"
        result["sampling"] = "keep_usable_uniform_slots_replace_missing_nearest_unused_time"
        result["coverage"] = coverage
    return result
