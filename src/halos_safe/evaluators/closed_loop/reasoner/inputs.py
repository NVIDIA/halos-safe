# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read rollout evidence and build target-free multimodal conversations."""

import base64
import copy
import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
import polars as pl
from alpasim_grpc.v0.logging_pb2 import LogEntry, RolloutMetadata
from alpasim_utils.geometry import Pose, pose_from_grpc
from alpasim_utils.types import scene_from_proto
from PIL import Image, ImageOps

from halos_safe.evaluators.closed_loop.asl import recording_bounds
from halos_safe.evaluators.closed_loop.reasoner.types import (
    CameraObservation,
    ChatBlock,
    ChatMessage,
    JsonObject,
    PreparedRollout,
    ReasonerConversation,
    RolloutSource,
    SceneContext,
)


def response_schema() -> JsonObject:
    """Read the Halos Safety Reasoner's full annotation schema from its packaged asset."""
    return json.loads((Path(__file__).with_name("assets") / "response_schema.json").read_text())


def read_rollout(
    path: str, camera_id: str
) -> tuple[RolloutMetadata, dict[int, dict[str, Pose]], dict[int, CameraObservation]]:
    """Read actual actor poses and camera exposures from a complete framed ASL.

    Camera timestamps are exposure midpoints. Repeated identical observations are accepted;
    conflicting observations, session mismatches and malformed records are rejected.

    Args:
        path: Complete, length-delimited ASL log.
        camera_id: Logical camera ID whose encoded observations should be retained.

    Returns:
        Rollout metadata, actor poses indexed by timestamp then actor ID, and camera
        observations indexed by exposure midpoint. Timestamps are absolute microseconds;
        actor poses are in the simulator world frame.
    """
    metadata: RolloutMetadata | None = None
    states: dict[int, dict[str, Pose]] = {}
    cameras: dict[int, CameraObservation] = {}
    with Path(path).open("rb") as stream:
        while header := stream.read(4):
            if len(header) != 4:
                raise ValueError("Truncated ASL record header")
            size = struct.unpack(">I", header)[0]
            payload = stream.read(size)
            if len(payload) != size:
                raise ValueError("Truncated ASL record")
            entry: LogEntry = LogEntry.FromString(payload)
            kind = entry.WhichOneof("log_entry")
            if kind == "rollout_metadata":
                if metadata is not None:
                    raise ValueError("Repeated ASL metadata")
                metadata = entry.rollout_metadata
            elif kind == "actor_poses":
                frame = states.setdefault(int(entry.actor_poses.timestamp_us), {})
                for actor in entry.actor_poses.actor_poses:
                    pose = pose_from_grpc(actor.actor_pose)
                    if actor.actor_id in frame:
                        previous = frame[actor.actor_id]
                        if not (
                            np.array_equal(previous.vec3, pose.vec3)
                            and np.array_equal(previous.quat, pose.quat)
                        ):
                            raise ValueError("Conflicting actor poses")
                    frame[actor.actor_id] = pose
            elif kind == "driver_camera_image":
                image = entry.driver_camera_image.camera_image
                if image.logical_id != camera_id:
                    continue
                start, end = int(image.frame_start_us), int(image.frame_end_us)
                if end < start:
                    raise ValueError("Camera exposure ends before it starts")
                timestamp = (start + end) // 2
                observation = CameraObservation(
                    start,
                    end,
                    bytes(image.image_bytes),
                    entry.driver_camera_image.session_uuid,
                )
                if timestamp in cameras and cameras[timestamp] != observation:
                    raise ValueError("Conflicting camera observations")
                cameras[timestamp] = observation
    if metadata is None or len(states) < 3 or not cameras:
        raise ValueError("Require rollout metadata, three actor states and logged camera images")
    if any(
        image.session_uuid != metadata.session_metadata.session_uuid for image in cameras.values()
    ):
        raise ValueError("Camera session differs from rollout metadata")
    if any("EGO" not in frame for frame in states.values()):
        raise ValueError("Missing observed ego pose")
    return metadata, states, cameras


def screening_cues(
    path: str, scene_key: str, rollout_id: str, origin_us: int
) -> tuple[JsonObject, list[float]]:
    """Extract only collision/offroad screening, preserving unknown and invalid samples."""
    table = pl.read_parquet(
        path, columns=["scene_key", "rollout_id", "name", "timestamps_us", "values", "valid"]
    )
    if set(table["scene_key"]) != {scene_key} or set(table["rollout_id"]) != {rollout_id}:
        raise ValueError("Screening metrics belong to another rollout")
    # Subtract before converting to seconds so large Int128 timestamps retain precision.
    table = table.with_columns(
        time_s=(pl.col("timestamps_us") - pl.lit(origin_us, dtype=pl.Int128)).cast(pl.Float64) / 1e6
    )
    cue = {"id": "C0", "type": "fallible_screening"}
    events = []
    for source, target in (("collision_any", "collision"), ("offroad", "offroad")):
        samples = table.filter(pl.col("name") == source).sort("timestamps_us")
        if samples.is_empty():
            raise ValueError(f"Missing screening metric {source}")
        valid = samples["valid"].fill_null(False) & samples["values"].is_finite().fill_null(False)
        positive = samples.filter(valid & (samples["values"] > 0))
        times = positive["time_s"].to_list()
        cue[target] = True if times else (False if valid.all() else None)
        cue[f"{target}_invalid_times_s"] = samples.filter(~valid)["time_s"].to_list()
        if target == "collision":
            cue["candidate_collision_times_s"] = times
        else:
            cue["candidate_offroad_intervals_s"] = [[t, t] for t in times]
        events.extend(times)
    return cue, events


def selected_camera_times(
    times: list[int],
    events_s: list[float],
    origin_us: int,
    uniform_frames: int,
    max_frame_pairs: int,
) -> list[int]:
    """Select uniform coverage plus event-neighbor observations without exceeding the budget."""
    if not 2 <= uniform_frames <= max_frame_pairs <= 28 or not times:
        raise ValueError("Require 2 <= uniform_frames <= max_frame_pairs <= 28 and images")
    times = sorted(times)
    selected = {times[round(i)] for i in np.linspace(0, len(times) - 1, uniform_frames)}
    for event in sorted(set(events_s)):
        for offset in (-0.5, 0.0, 0.5):
            query = origin_us + round((event + offset) * 1e6)
            chosen = min(times, key=lambda t: (abs(t - query), t))
            if len(selected) < max_frame_pairs:
                selected.add(chosen)
    return sorted(selected)


def conversation(
    context: SceneContext,
    images: list[bytes],
    image_ids: list[str],
    inputs: JsonObject,
    prompts: JsonObject,
) -> ReasonerConversation:
    """Pad cameras and encode ordered camera/BEV pixels without answer supervision."""
    if not 1 <= len(images) <= 56 or len(images) != len(image_ids):
        raise ValueError("Evidence requires one to 56 ordered images")
    if context["image_order"] != image_ids:
        raise ValueError("Image order differs from scene context")
    content: list[ChatBlock] = []
    for identity, payload in zip(image_ids, images, strict=True):
        with Image.open(io.BytesIO(payload)) as image:
            if identity.startswith("G"):
                if image.size != (inputs["bev_size"], inputs["bev_size"]):
                    raise ValueError("BEV dimensions differ from the checkpoint recipe")
                pixels = image.convert("RGB")
            else:
                pixels = ImageOps.pad(
                    image.convert("RGB"),
                    tuple(inputs["camera_size"]),
                    method=Image.Resampling.LANCZOS,
                    color=(20, 20, 20),
                )
            encoded = io.BytesIO()
            pixels.save(encoded, format="PNG")
        png = encoded.getvalue()
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")
                },
            }
        )
    messages: list[ChatMessage] = [
        {"role": "system", "content": [{"type": "text", "text": prompts["system"]}]},
        {"role": "user", "content": content},
    ]
    return {
        "messages": messages,
        "case_id": context["case_id"],
        "context": context,
    }


def prepare_rollout(
    rollout: RolloutSource, inputs: JsonObject, prompts: JsonObject, usdz_dir: str
) -> PreparedRollout:
    """Build a training-representation scene from actual logged images, poses and USDZ map.

    Sampling uses uniform coverage and screening-event neighbors. Scene/session identities
    must agree across the source index, logged observations and screening metrics.

    Args:
        rollout: Completed session identity and its ASL and screening-metric paths.
        inputs: Camera selection, image sizes, sampling and history settings.
        prompts: Model-facing templates and evidence definitions.
        usdz_dir: Directory containing assets named after the ASL source UUIDs.

    Returns:
        Ordered camera/BEV chat inputs and the provenance needed for the metric record.
    """
    import cv2

    from halos_safe.evaluators.closed_loop.reasoner.bev import render_frame
    from halos_safe.evaluators.closed_loop.reasoner.geometry import (
        apply_training_visibility,
        geometry_inputs,
        read_map,
    )
    from halos_safe.evaluators.closed_loop.reasoner.history import observed_actor_history

    cv2.setNumThreads(1)

    # Read observations and confirm that the log belongs to the selected rollout.
    metadata, states, cameras = read_rollout(rollout["asl_path"], inputs["camera_id"])
    if metadata.session_metadata.session_uuid != rollout["rollout_id"]:
        raise ValueError("ASL session differs from source index")
    scene = scene_from_proto(metadata.session_metadata.scene)
    if scene.scene_key != rollout["scene_key"]:
        raise ValueError("ASL scene differs from source index")
    usdz_path = Path(usdz_dir).expanduser() / f"{scene.source.usdz_uuid}.usdz"

    recording_start, recording_end = recording_bounds(usdz_path, rollout["clip_id"])

    # Anchor evidence at render start and sample coverage plus screening-event neighbors.
    origin = int(metadata.session_metadata.render_start_timestamp_us)
    takeover = origin + int(metadata.force_gt_duration)
    cue, events = screening_cues(
        rollout["metrics_path"], rollout["scene_key"], rollout["rollout_id"], origin
    )
    times = selected_camera_times(
        [t for t in cameras if t >= origin],
        events,
        origin,
        inputs["uniform_frames"],
        inputs["max_frame_pairs"],
    )

    # Establish the case identity, timing cues and references for paired camera/BEV frames.
    case_id = (
        "C"
        + hashlib.sha256(
            json.dumps(
                [rollout["source_run_uuid"], rollout["scene_key"], rollout["rollout_id"]]
            ).encode()
        ).hexdigest()[:16]
    )
    duration = (times[-1] - origin) / 1e6
    context: SceneContext = {
        "case_id": case_id,
        "image_order": [],
        "frames": [],
        "measurements": [],
        "cues": [
            cue,
            {
                "id": "C1",
                "type": "timing_and_coverage",
                "video_duration_s": duration,
                "log_duration_s": (max(states) - origin) / 1e6,
                "video_log_duration_difference_s": (times[-1] - max(states)) / 1e6,
                "alignment": "ASL camera exposure midpoint and actor timestamps",
                "policy_control_start_s": (takeover - origin) / 1e6,
                "ego_reference_origin": "rig_origin",
            },
        ],
        "definitions": copy.deepcopy(prompts["definitions"]),
        "unavailable_or_unverified": list(prompts["unavailable_or_unverified"]),
        "bev_availability": [],
    }
    for index, timestamp in enumerate(times):
        camera = cameras[timestamp]
        context["frames"].append(
            {
                "front_id": f"F{index:02}",
                "bev_id": f"G{index:02}",
                "video_time_s": (timestamp - origin) / 1e6,
                "frame_number": index,
                "exposure_start_us": camera.exposure_start_us,
                "exposure_end_us": camera.exposure_end_us,
            }
        )

    # Align actors and map geometry in each sampled ego frame using the checkpoint recipe.
    layers, provenance = read_map(usdz_path)
    actors, poses, snapshots = geometry_inputs(context, metadata, states, layers)
    visibility = apply_training_visibility(metadata, states, actors)
    context["actor_ego_history"] = observed_actor_history(
        {**context, "actor_geometry": actors}, poses, **inputs["history_kwargs"]
    )
    # Render BEV observations and interleave them with the corresponding camera images.
    images, ids = [], []
    for index, timestamp in enumerate(times):
        pixels, available = render_frame(
            actors,
            poses,
            snapshots,
            index,
            inputs["bev_size"],
            inputs["bev_size"],
        )
        png = io.BytesIO()
        Image.fromarray(pixels).save(png, format="PNG")
        images.extend([cameras[timestamp].image_bytes, png.getvalue()])
        frame = context["frames"][index]
        ids.extend([frame["front_id"], frame["bev_id"]])
        available.update(
            map_source=provenance["source"],
            camera_state_offset_ms=frame["actor_snapshot_offset_ms"],
        )
        context["bev_availability"].append(available)
    context["image_order"] = ids

    # Package the target-free conversation and the metadata needed to save its evaluation.
    return {
        **conversation(context, images, ids, inputs, prompts),
        "identity": rollout,
        "usdz_uuid": scene.source.usdz_uuid,
        "recording_start_timestamp_us": recording_start,
        "recording_end_timestamp_us": recording_end,
        "takeover_timestamp_us": takeover,
        "render_start_timestamp_us": origin,
        "input_contract": inputs["input_contract"],
        "map_provenance": provenance,
        "actor_visibility": visibility,
    }
