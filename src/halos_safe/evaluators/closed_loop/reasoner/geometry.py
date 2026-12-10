# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert logged simulator geometry into the checkpoint's BEV input format."""

import copy
import io
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from alpasim_utils.geometry import pose_from_grpc
from scipy.spatial.transform import Rotation
from trajdata.maps.vec_map_elements import Polyline

from halos_safe.evaluators.closed_loop.reasoner.bev import actor_polygon
from halos_safe.evaluators.closed_loop.reasoner.types import (
    ActorFootprint,
    ActorVisibility,
    MapLayers,
    MapProvenance,
    SceneContext,
)


def derive_motion(times_us, poses):
    """Differentiate actual XYZ/yaw trajectories using the same estimator for both sources."""
    times = (np.asarray(times_us) - times_us[0]) / 1e6
    poses = np.asarray(poses)
    if len(times) < 3 or np.any(np.diff(times) <= 0) or not np.isfinite(poses).all():
        raise ValueError("Need finite poses at three or more increasing timestamps")
    velocity = np.gradient(poses[:, :3], times, axis=0)
    yaw_rate = np.gradient(np.unwrap(poses[:, 3]), times)
    return [
        {
            "speed_m_s": round(float(np.linalg.norm(velocity[i])), 3),
            "yaw_rate_rad_s": round(float(yaw_rate[i]), 4),
        }
        for i in range(len(times))
    ]


def point(x, y):
    """Project forward/left meters onto the common BEV canvas."""
    return int(400 - y * 10), int(430 - x * 7)


def actor_class(name):
    """Map source classifications into categories available in both log formats."""
    if "PEDESTRIAN" in name or name == "pedestrian":
        return "pedestrian"
    if any(term in name.lower() for term in ("bicycle", "cyclist")):
        return "cyclist"
    if any(
        term in name.lower() for term in ("vehicle", "automobile", "truck", "motorcycle", "bus")
    ):
        return "vehicle"
    return "unknown"


def visible_in_bev(actor: ActorFootprint) -> bool:
    """Keep actors whose outline or identifier can appear on the original BEV canvas."""
    forward, left = actor["center"]
    if -10 < forward < 58 and abs(left) < 34:
        return True
    vertices = [point(*corner) for corner in actor["polygon"]]
    return any(
        cv2.clipLine((-2, -2, 804, 544), start, end)[0]
        for start, end in zip(vertices, vertices[1:] + vertices[:1])
    )


def vector_row(actor: ActorFootprint) -> list[str | float | bool | None]:
    """Serialize one actor with millimeter position/size and 0.0001-radian heading precision."""
    pixels = [point(*corner) for corner in actor["polygon"]]
    clipped = bool(pixels) and not all(
        0 <= horizontal < 800 and 0 <= vertical < 540 for horizontal, vertical in pixels
    )
    return [
        actor["actor_id"],
        actor["actor_class"],
        *[round(value, 3) for value in actor["center"]],
        round(actor["heading"], 4),
        round(actor["length"], 3) if actor["polygon"] else None,
        round(actor["width"], 3) if actor["polygon"] else None,
        clipped,
    ]


def read_map(path: Path) -> tuple[MapLayers, MapProvenance]:
    """Read only the USDZ parquet geometry needed for planar BEV rendering.

    Lane rails, their midpoint centers, road boundaries and crosswalks are retained.
    Empty crosswalk placeholders have no geometry and are omitted.
    Topology, signs and height snapping are not used. The simulator's polyline
    interpolator supplies its two-meter point spacing without loading a routing map.
    """
    layers: MapLayers = {"lanes": [], "boundaries": [], "crosswalks": []}
    with zipfile.ZipFile(path) as archive:
        source = next(
            (
                name
                for name in ("map_data", "clipgt", "fastmap")
                if f"{name}/lane.parquet" in archive.namelist()
            ),
            None,
        )
        if source is None:
            raise ValueError("Halos Safety Reasoner BEV requires a USDZ parquet map")

        def points(rows):
            """Validate and interpolate a logged XYZ polyline using simulator conventions."""
            values = np.asarray([[row[axis] for axis in ("x", "y", "z")] for row in rows])
            if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
                raise ValueError("Map polylines require at least two finite XYZ points")
            return values

        lanes = {}
        for row in pd.read_parquet(io.BytesIO(archive.read(f"{source}/lane.parquet"))).to_dict(
            "records"
        ):
            lane = row["lane"]
            left, right = points(lane["left_rail"]), points(lane["right_rail"])
            if left.shape != right.shape:
                raise ValueError("Logged lane rails must have matching point counts")
            lanes[row["key"]["map_id"]] = {
                "polylines_xyz_m": {
                    name: [Polyline(values).interpolate(max_dist=2.0).points[:, :3].tolist()]
                    for name, values in (
                        ("left", left),
                        ("right", right),
                        ("center", (left + right) / 2),
                    )
                }
            }
        layers["lanes"] = list(lanes.values())
        boundaries = {}
        for row in pd.read_parquet(
            io.BytesIO(archive.read(f"{source}/road_boundary.parquet"))
        ).to_dict("records"):
            identity = row["key"]["map_id"]
            if identity not in boundaries:
                polyline = points(row["road_boundary"]["location"])
                boundaries[identity] = {
                    "polylines_xyz_m": [
                        Polyline(polyline).interpolate(max_dist=2.0).points[:, :3].tolist()
                    ]
                }
        layers["boundaries"] = list(boundaries.values())
        for row in pd.read_parquet(io.BytesIO(archive.read(f"{source}/crosswalk.parquet"))).to_dict(
            "records"
        ):
            polygon_rows = row["crosswalk"]["location"]
            if len(polygon_rows) == 0:
                continue
            polygon = points(polygon_rows)
            if len(polygon) < 3:
                raise ValueError("Map crosswalks require at least three points")
            layers["crosswalks"].append({"polygon_xyz_m": polygon.tolist()})
    if not layers["lanes"]:
        raise ValueError("USDZ map contains no lanes")
    return layers, {
        "source": "USDZ " + source,
        "height_snapping": "omitted; planar XY view",
        "layer_counts": {name: len(items) for name, items in layers.items()},
        "registration": "unverified; static simulator map transformed using observed ego pose",
    }


def geometry_inputs(context: SceneContext, metadata, states: dict, layers: MapLayers) -> tuple:
    """Align sampled observations in rig coordinates and construct renderer/history inputs."""
    rig_to_box = pose_from_grpc(metadata.transform_ego_coords_rig_to_aabb)
    definitions = {a.actor_id: a for a in metadata.actor_definitions.actor_aabb}
    dimensions = definitions["EGO"].aabb
    rig_yaw = Rotation.from_quat(rig_to_box.quat).as_euler("xyz")[2]
    footprint = actor_polygon(
        rig_to_box.vec3[0], rig_to_box.vec3[1], rig_yaw, dimensions.size_x, dimensions.size_y
    ).tolist()
    ids = sorted(identity for identity in definitions if identity != "EGO")
    properties = [
        [
            actor_class(definitions[identity].actor_label),
            float(definitions[identity].aabb.size_x),
            float(definitions[identity].aabb.size_y),
        ]
        for identity in ids
    ]
    for item in properties:
        if item[0] == "cyclist":
            item[0] = "bike"
    actors = {
        "row_encoding": "zero_based_actor_index_and_property_index_v1",
        "columns": [
            "actor_index",
            "center_forward_m",
            "center_left_m",
            "heading_rad",
            "property_index",
            "clipped_in_original_bev",
        ],
        "property_columns": ["actor_class", "length_m", "width_m"],
        "actor_ids": ["S" + identity for identity in ids],
        "properties": properties,
        "frames": [],
    }
    times = sorted(states)
    rig_poses = {t: states[t]["EGO"] @ rig_to_box.inverse() for t in times}
    positions = [
        [*rig_poses[t].vec3, Rotation.from_quat(rig_poses[t].quat).as_euler("xyz")[2]]
        for t in times
    ]
    motion = dict(zip(times, derive_motion(times, positions), strict=True))
    origin_us = int(metadata.session_metadata.render_start_timestamp_us)
    map_frames, snapshots, measurements = [], {}, []
    for index, frame in enumerate(context["frames"]):
        time_us = origin_us + round(frame["video_time_s"] * 1e6)
        state_time = min(times, key=lambda t: abs(t - time_us))
        offset_ms = (state_time - time_us) / 1000
        if abs(offset_ms) > 180:
            raise ValueError("Camera and actor geometry are not synchronized")
        rig = rig_poses[state_time]
        frame["geometry_log_time_s"] = (state_time - origin_us) / 1e6
        frame["actor_snapshot_offset_ms"] = offset_ms
        rows = []
        for actor_index, identity in enumerate(ids):
            if identity not in states[state_time]:
                continue
            relative = rig.inverse() @ states[state_time][identity]
            forward, left = relative.vec3[:2]
            if not (-30 <= forward <= 100 and abs(left) <= 55):
                continue
            heading = Rotation.from_quat(relative.quat).as_euler("xyz")[2]
            rows.append(
                [
                    actor_index,
                    round(float(forward), 3),
                    round(float(left), 3),
                    round(float(heading), 4),
                    actor_index,
                    not (-10 <= forward <= 30 and abs(left) <= 20),
                ]
            )
        actors["frames"].append(
            {
                "id": frame["bev_id"],
                "video_time_s": frame["video_time_s"],
                "geometry_log_time_s": frame["geometry_log_time_s"],
                "actor_snapshot_offset_ms": 0.0,
                "synchronized": True,
                "actors": rows,
            }
        )
        # Source offsets are relative to geometry_log_time_s, which already names the ASL state.
        map_frame = {
            "camera_id": frame["front_id"],
            "actor_geometry_id": frame["bev_id"],
            "video_time_s": frame["video_time_s"],
            "geometry_log_time_s": frame["geometry_log_time_s"],
            "ego_position_relative_to_first_logged_position_m": (
                rig.vec3 - rig_poses[times[0]].vec3
            ).tolist(),
            "ego_rotation_local_xyzw": rig.quat.tolist(),
            "ego_pose_offset_ms": 0.0,
            "sources": {
                "laneGraphWorldModel/LANEGRAPH_SOURCE_MAP_PERCEPTION_FUSION/"
                "LANEGRAPH_FUSION_TYPE_PERCEPTION": {
                    "offset_ms": 0.0,
                    "snapshot_id": frame["bev_id"],
                }
            },
        }
        local_layers = copy.deepcopy(layers)
        rotation = Rotation.from_quat(rig.quat).as_matrix()

        def local(points):
            """Transform static map points into the same observed rig frame as actor boxes."""
            return ((np.asarray(points) - rig.vec3) @ rotation).tolist()

        for lane in local_layers["lanes"]:
            lane["polylines_xyz_m"] = {
                key: [local(piece) for piece in pieces]
                for key, pieces in lane["polylines_xyz_m"].items()
            }
        for boundary in local_layers["boundaries"]:
            boundary["polylines_xyz_m"] = [local(piece) for piece in boundary["polylines_xyz_m"]]
        for crossing in local_layers["crosswalks"]:
            crossing["polygon_xyz_m"] = local(crossing["polygon_xyz_m"])
        snapshots[frame["bev_id"]] = {
            "id": frame["bev_id"],
            "ego_footprint_xy_m": footprint,
            "geometry": local_layers,
        }
        map_frames.append(map_frame)
        measurements.append(
            dict(
                id=f"M{index:02}E",
                video_time_s=frame["video_time_s"],
                actor_id="ego",
                **motion[state_time],
            )
        )
        for number, actor in enumerate(sorted(rows, key=lambda a: math.hypot(a[1], a[2]))[:4]):
            measurements.append(
                {
                    "id": f"M{index:02}A{number}",
                    "video_time_s": frame["video_time_s"],
                    "actor_id": actors["actor_ids"][actor[0]],
                    "actor_class": properties[actor[4]][0],
                    "center_forward_m": actor[1],
                    "center_left_m": actor[2],
                    "center_distance_m": round(math.hypot(actor[1], actor[2]), 3),
                }
            )
    context["measurements"] = measurements
    context["cues"][1]["ego_reference_origin"] = "rig_origin"
    return actors, map_frames, snapshots


def apply_training_visibility(metadata, states: dict, actors: dict) -> ActorVisibility:
    """Apply the frozen training visibility/quantization functions to raw ASL actor poses."""
    origin = int(metadata.session_metadata.render_start_timestamp_us)
    rig_to_box = pose_from_grpc(metadata.transform_ego_coords_rig_to_aabb)
    definitions = {item.actor_id: item for item in metadata.actor_definitions.actor_aabb}
    before = after = 0
    for frame in actors["frames"]:
        timestamp = origin + round(frame["geometry_log_time_s"] * 1e6)
        observed = states[timestamp]
        rig = observed["EGO"] @ rig_to_box.inverse()
        kept = []
        for row in frame["actors"]:
            before += 1
            actor_index, _, _, _, property_index, _ = row
            identity = actors["actor_ids"][actor_index]
            pose = rig.inverse() @ observed[identity.removeprefix("S")]
            center = [float(value) for value in pose.vec3[:2]]
            heading = float(Rotation.from_quat(pose.quat).as_euler("xyz")[2])
            if [*[round(value, 3) for value in center], round(heading, 4)] != row[1:4]:
                raise ValueError("ASL actor visibility uses a different coordinate frame")
            shape = definitions[identity.removeprefix("S")].aabb
            length, width = float(shape.size_x), float(shape.size_y)
            polygon = (
                actor_polygon(*center, heading, length, width).tolist()
                if length > 0 and width > 0
                else []
            )
            source: ActorFootprint = {
                "actor_id": identity,
                "actor_class": actors["properties"][property_index][0],
                "center": center,
                "heading": heading,
                "length": length,
                "width": width,
                "polygon": polygon,
            }
            if visible_in_bev(source):
                serialized = vector_row(source)
                kept.append([actor_index, *serialized[2:5], property_index, serialized[-1]])
                actors["properties"][property_index] = [serialized[1], *serialized[5:7]]
                after += 1
        frame["actors"] = kept
    return {"source_observations": before, "retained_observations": after}
