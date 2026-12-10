# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rasterize logged actor footprints and map geometry into paired BEV views."""

import math

import cv2
import numpy as np


def actor_polygon(x: float, y: float, heading: float, length: float, width: float) -> np.ndarray:
    """Return four oriented footprint corners in ego-rig meters, without inflating sizes."""
    values = np.asarray([x, y, heading, length, width])
    if not np.isfinite(values).all() or min(length, width) <= 0:
        raise ValueError("Actor pose and dimensions must be finite with positive sizes")
    corners = np.asarray([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [length / 2, width / 2]
    cosine, sine = math.cos(heading), math.sin(heading)
    return corners @ np.asarray([[cosine, sine], [-sine, cosine]]) + [x, y]


def transform_track(point: list, previous: dict, current: dict) -> np.ndarray:
    """Express a past actor center in the current ego frame using planar logged ego poses."""
    rotations = []
    for frame in (previous, current):
        quaternion = np.asarray(frame["ego_rotation_local_xyzw"], dtype=float)
        x, y, z, w = quaternion / np.linalg.norm(quaternion)
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        cosine, sine = math.cos(yaw), math.sin(yaw)
        rotations.append(np.asarray([[cosine, -sine], [sine, cosine]]))
    world = rotations[0] @ np.asarray(point) + np.asarray(
        previous["ego_position_relative_to_first_logged_position_m"][:2]
    )
    return rotations[1].T @ (
        world - np.asarray(current["ego_position_relative_to_first_logged_position_m"][:2])
    )


def observed_motion(
    actors: dict, map_frames: list, index: int, ego_footprint: list | None = None
) -> tuple[dict, dict]:
    """Measure past-only ground motion and transform ghosts into the current ego frame.

    Args:
        actors: Indexed actor footprints and synchronized source observations.
        map_frames: Aligned logged ego poses, including source timestamp offsets.
        index: Current observation; later frames are never read.
        ego_footprint: Optional nominal ego polygon in ego-rig meters.

    Returns:
        Actor-indexed motion and ego motion, each with centers, age/polygon ghosts,
        and approximate speed in km/h (None without a valid baseline). Speeds use
        the latest adjacent source samples; ghosts retain observed dimensions and
        headings within three seconds. Missing observations, stale poses and gaps
        over three seconds break continuity. No positions are interpolated.
    """
    current, current_pose = actors["frames"][index], map_frames[index]
    motion = {
        row[0]: {"centers": [], "ghosts": [], "speed_km_h": None} for row in current["actors"]
    }
    ego = {"centers": [], "ghosts": [], "speed_km_h": None}
    histories = {identity: [] for identity in motion}
    ego_history = []
    for past_index in range(index, -1, -1):
        frame, pose = actors["frames"][past_index], map_frames[past_index]
        age = current["video_time_s"] - frame["video_time_s"]
        if age > 3:
            break
        if (
            frame["id"] != pose["actor_geometry_id"]
            or frame["video_time_s"] != pose["video_time_s"]
            or frame["geometry_log_time_s"] != pose["geometry_log_time_s"]
        ):
            raise ValueError("Actor/map frame alignment differs")
        position = pose["ego_position_relative_to_first_logged_position_m"]
        rotation = pose["ego_rotation_local_xyzw"]
        if position is None or rotation is None:
            break
        pose_offset = pose["ego_pose_offset_ms"]
        if (
            age < 0
            or pose_offset is None
            or not np.isfinite([*position, *rotation, pose_offset]).all()
            or np.linalg.norm(rotation) < 1e-6
            or abs(pose_offset) > 50
        ):
            break
        time = pose["geometry_log_time_s"] + pose_offset / 1000
        if ego_history and time >= ego_history[-1][0]:
            break
        center = transform_track([0, 0], pose, current_pose)
        ego_history.append((time, center))
        if past_index != index and ego_footprint is not None:
            ego["ghosts"].append(
                (age, np.array([transform_track(p, pose, current_pose) for p in ego_footprint]))
            )
        rows = {row[0]: row for row in frame["actors"]}
        actor_offset = frame["actor_snapshot_offset_ms"]
        for identity in list(histories):
            if (
                not frame["synchronized"]
                or actor_offset is None
                or abs(actor_offset) > 50
                or identity not in rows
            ):
                del histories[identity]
                continue
            row = rows[identity]
            history = histories[identity]
            time = frame["geometry_log_time_s"] + actor_offset / 1000
            if not np.isfinite(time) or (history and time >= history[-1][0]):
                del histories[identity]
                continue
            center = transform_track(row[1:3], pose, current_pose)
            history.append((time, center))
            item = motion[identity]
            item["centers"].append(center)
            if len(history) == 2:
                item["speed_km_h"] = float(
                    np.linalg.norm(history[0][1] - center) / (history[0][0] - time) * 3.6
                )
            _, length, width = actors["properties"][row[4]]
            if past_index != index and length is not None and width is not None:
                polygon = actor_polygon(*row[1:4], length, width)
                item["ghosts"].append(
                    (age, np.array([transform_track(p, pose, current_pose) for p in polygon]))
                )
    ego["centers"] = [center for _, center in ego_history]
    if len(ego_history) >= 2:
        (now, current_center), (past, past_center) = ego_history[:2]
        ego["speed_km_h"] = float(np.linalg.norm(current_center - past_center) / (now - past) * 3.6)
    return motion, ego


def render_frame(  # noqa: PLR0917 - checkpoint renderer interface
    actors: dict,
    map_frames: list,
    snapshots: dict,
    index: int,
    width: int,
    height: int,
) -> tuple[np.ndarray, dict]:
    """Render the near-ego BEV used by the Halos Safety Reasoner and its availability metadata.

    Args:
        actors: Verified indexed actor IDs, dimensions, and timestamped pose rows.
        map_frames: Map-cache frame records in the same order as actor frames.
        snapshots: Map snapshots indexed by their source IDs; audit metrics are ignored.
        index: Timestamp to render; trails use only earlier observations within three seconds.
        width: Output width in pixels.
        height: Output height in pixels.

    Returns:
        A uint8 RGB image and availability/timing metadata without vector coordinates.
    """
    frame, map_frame = actors["frames"][index], map_frames[index]
    if (
        frame["id"] != map_frame["actor_geometry_id"]
        or frame["video_time_s"] != map_frame["video_time_s"]
        or frame["geometry_log_time_s"] != map_frame["geometry_log_time_s"]
    ):
        raise ValueError("Actor/map frame alignment differs")
    # A single declared fused lane stream avoids painting competing estimates as extra lanes.
    streams = (
        "laneGraphWorldModel/LANEGRAPH_SOURCE_MAP_PERCEPTION_FUSION/"
        "LANEGRAPH_FUSION_TYPE_PERCEPTION",
        "contextfusion_road_boundary_array",
        "contextfusion_crosswalks",
    )
    selected = []
    offsets = {}
    for stream in streams:
        link = map_frame["sources"].get(stream)
        if link is not None and abs(link["offset_ms"]) <= 50:
            selected.append(snapshots[link["snapshot_id"]])
            offsets[stream.split("/")[0]] = link["offset_ms"]
    footprint = next(
        (item["ego_footprint_xy_m"] for item in selected if item["ego_footprint_xy_m"] is not None),
        None,
    )
    motion, ego_motion = observed_motion(actors, map_frames, index, footprint)
    # Render at twice the input resolution for smooth subpixel box edges after downsampling.
    canvas = np.full((height * 2, width * 2, 3), (12, 18, 25), dtype=np.uint8)
    colors = {
        "vehicle": (255, 148, 108),
        "pedestrian": (255, 220, 80),
        "bike": (200, 145, 255),
        "bicycle": (200, 145, 255),
    }
    x_min, x_max, y_min, y_max = -10, 30, -20, 20
    scale = min((width - 16) / (y_max - y_min), (height - 64) / (x_max - x_min))
    center_x = width / 2
    center_y = (height + 4) / 2

    def project(points):
        """Project ego forward/left coordinates with equal metric scale on both axes."""
        xy = np.asarray(points, dtype=float)[:, :2]
        if not np.isfinite(xy).all():
            raise ValueError("Nonfinite BEV geometry")
        return np.rint(
            np.column_stack(
                (
                    center_x - (xy[:, 1] - (y_min + y_max) / 2) * scale,
                    center_y - (xy[:, 0] - (x_min + x_max) / 2) * scale,
                )
            )
            * 2
        ).astype(np.int32)

    def line(points, color, thickness=1, closed=False):
        """Draw continuous source pieces without joining disconnected map segments."""
        if len(points) >= 2:
            cv2.polylines(canvas, [project(points)], closed, color, thickness * 2, cv2.LINE_AA)

    grid = 5
    for x in range(math.ceil(x_min / grid) * grid, int(x_max) + 1, grid):
        line([[x, y_min], [x, y_max]], (32, 42, 51))
    for y in range(math.ceil(y_min / grid) * grid, int(y_max) + 1, grid):
        line([[x_min, y], [x_max, y]], (32, 42, 51))
    for item in selected:
        geometry = item["geometry"]
        for crosswalk in geometry.get("crosswalks", []):
            line(crosswalk["polygon_xyz_m"], (105, 113, 120), closed=True)
        for lane in geometry.get("lanes", []):
            for kind, pieces in lane["polylines_xyz_m"].items():
                for piece in pieces:
                    line(piece, (65, 106, 130) if kind == "center" else (165, 185, 197))
        for boundary in geometry.get("boundaries", []):
            for piece in boundary["polylines_xyz_m"]:
                line(piece, (235, 170, 60), thickness=2)
    labels, occupied, speed_labels = [], [], []
    line([[0, y_min], [0, y_max]], (75, 85, 95))
    line([[x_min, 0], [x_max, 0]], (75, 85, 95))
    # Paint history before all present footprints so ghosts cannot obscure live actors.
    for identity, item in [*motion.items(), (None, ego_motion)]:
        if identity is None:
            color = (90, 255, 205)
        else:
            row = next(row for row in frame["actors"] if row[0] == identity)
            color = colors.get(actors["properties"][row[4]][0], (145, 190, 230))
        line(item["centers"], tuple(round(value * 0.4) for value in color))
        for age, polygon in reversed(item["ghosts"]):
            pixels = project(polygon)
            x0, y0 = np.maximum(pixels.min(axis=0), 0)
            x1, y1 = np.minimum(pixels.max(axis=0) + 1, [canvas.shape[1], canvas.shape[0]])
            if x0 >= x1 or y0 >= y1:
                continue
            region = canvas[y0:y1, x0:x1]
            overlay = region.copy()
            cv2.fillPoly(overlay, [pixels - [x0, y0]], color)
            alpha = 0.06 + 0.16 * (1 - age / 3)
            cv2.addWeighted(overlay, alpha, region, 1 - alpha, 0, dst=region)
            line(polygon, tuple(round(value * (0.15 + alpha)) for value in color), closed=True)
    for row in frame["actors"] if frame["synchronized"] else []:
        actor_index, x, y, heading, property_index, _ = row
        actor_class, length, breadth = actors["properties"][property_index]
        color = colors.get(actor_class, (145, 190, 230))
        center = project([[x, y]])[0]
        if length is not None and breadth is not None:
            polygon = actor_polygon(x, y, heading, length, breadth)
            pixels = project(polygon)
            occupied.append((*pixels.min(axis=0), *pixels.max(axis=0)))
            cv2.fillPoly(canvas, [project(polygon)], tuple(round(v * 0.35) for v in color))
            line(polygon, color, closed=True)
            line(
                [
                    [x, y],
                    [x + length / 2 * math.cos(heading), y + length / 2 * math.sin(heading)],
                ],
                color,
            )
        else:
            cv2.drawMarker(canvas, tuple(center), color, cv2.MARKER_TILTED_CROSS, 8, 2)
        if 0 <= center[0] < canvas.shape[1] and 54 <= center[1] < canvas.shape[0] - 48:
            speed = motion[actor_index]["speed_km_h"]
            speed_text = "?" if speed is None else f"~{speed:.0f}"
            if actor_class == "vehicle":
                speed_labels.append((speed_text, center))
            labels.append((actors["actor_ids"][actor_index], center, color))
    if footprint is not None:
        line(footprint, (90, 255, 205), thickness=2, closed=True)
        pixels = project(footprint)
        occupied.append((*pixels.min(axis=0), *pixels.max(axis=0)))
    origin = project([[0, 0]])[0]
    cv2.drawMarker(canvas, tuple(origin), (255, 255, 255), cv2.MARKER_CROSS, 12, 2)
    speed = ego_motion["speed_km_h"]
    speed_labels.append(("?" if speed is None else f"~{speed:.0f}", origin))
    speed_anchors = []
    for text, center in speed_labels:
        font_scale = 0.85
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2
        )
        anchor = (int(center[0] - text_width / 2), int(center[1] + text_height / 2))
        occupied.append(
            (
                anchor[0] - 3,
                anchor[1] - text_height - 3,
                anchor[0] + text_width + 3,
                anchor[1] + 6,
            )
        )
        speed_anchors.append((text, anchor, font_scale))
    _draw_labels(canvas, labels, occupied, font_scale=1.1)
    for text, anchor, font_scale in speed_anchors:
        for color, thickness in [((12, 18, 25), 5), ((255, 255, 255), 2)]:
            cv2.putText(
                canvas,
                text,
                anchor,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
    cv2.putText(
        canvas,
        "EGO",
        (int(origin[0]) + 12, int(origin[1]) + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (230, 255, 245),
        2,
        cv2.LINE_AA,
    )
    # Solid bands keep metadata legible even when geometry crosses the viewport.
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 46), (12, 18, 25), -1)
    cv2.rectangle(
        canvas, (0, canvas.shape[0] - 80), (canvas.shape[1], canvas.shape[0]), (12, 18, 25), -1
    )
    cv2.putText(
        canvas,
        "ghosts: past 3s | ~speed km/h | ?: unknown",
        (14, canvas.shape[0] - 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (190, 205, 215),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"NEAR EGO  {frame['id']}  {frame['video_time_s']:.2f}s",
        (14, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (230, 240, 245),
        2,
        cv2.LINE_AA,
    )
    status = "5m grid / AHEAD up / LEFT left / cropped view"
    if not frame["synchronized"]:
        status = "ACTOR GEOMETRY UNAVAILABLE"
    elif not selected:
        status = "MAP UNAVAILABLE (missing or stale)"
    cv2.putText(
        canvas,
        status,
        (14, canvas.shape[0] - 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (190, 205, 215),
        2,
        cv2.LINE_AA,
    )
    image = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
    metadata = {
        "id": frame["id"],
        "map_offsets_ms": offsets,
        "actor_count": len(frame["actors"]),
        "ego_footprint_available": footprint is not None,
        "actor_geometry_available": frame["synchronized"],
        "motion_rendering": "past-footprint-ghosts-ground-speed-v1",
        "actor_speeds_available": sum(item["speed_km_h"] is not None for item in motion.values()),
        "view": "single-near-ego-v2",
        "ego_footprint_style": "outline-transparent-interior-v1",
        "viewport_forward_m": [x_min, x_max],
        "viewport_left_m": [y_min, y_max],
        "pixels_per_meter": scale,
        "actors_with_centers_outside_view": sum(
            not (x_min <= row[1] <= x_max and y_min <= row[2] <= y_max) for row in frame["actors"]
        ),
    }
    return image, metadata


def _draw_labels(panel: np.ndarray, labels: list, occupied: list, font_scale: float = 1.1) -> None:
    """Place persistent IDs beside footprints with leader lines and opaque text backing."""
    for identity, center, color in labels:
        (width, height), baseline = cv2.getTextSize(
            identity, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2
        )
        width, height = width + 10, height + baseline + 10
        candidates = []
        for distance in (20, 50, 90, 140, 200):
            for dx, dy in (
                (distance, -height),
                (-width - distance, -height),
                (-width // 2, distance),
                (-width // 2, -height - distance),
            ):
                x = int(np.clip(center[0] + dx, 4, panel.shape[1] - width - 4))
                y = int(np.clip(center[1] + dy, 54, panel.shape[0] - height - 86))
                overlap = sum(
                    max(0, min(x + width, right) - max(x, left))
                    * max(0, min(y + height, bottom) - max(y, top))
                    for left, top, right, bottom in occupied
                )
                candidates.append((overlap, distance, x, y))
        _, _, x, y = min(candidates)
        anchor = (int(np.clip(center[0], x, x + width)), int(np.clip(center[1], y, y + height)))
        cv2.line(panel, tuple(center), anchor, color, 2, cv2.LINE_AA)
        cv2.rectangle(panel, (x, y), (x + width, y + height), (12, 18, 25), -1)
        cv2.putText(
            panel,
            identity,
            (x + 5, y + height - baseline - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            2,
            cv2.LINE_AA,
        )
        occupied.append((x, y, x + width, y + height))
