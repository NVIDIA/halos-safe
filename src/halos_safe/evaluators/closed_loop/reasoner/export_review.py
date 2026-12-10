# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Turn indexed Halos Safety Reasoner records and their source observations into a portable review."""

import base64
import io
import json
import logging
import subprocess
import tempfile
import threading
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

from halos_safe.evaluators.closed_loop.reasoner.inputs import (
    prepare_rollout,
    read_rollout,
)
from halos_safe.runtime.sharded_artifacts import ShardedArtifactReader
from halos_safe.schema.closed_loop_eval import CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA

logger = logging.getLogger(__name__)


def write_video(path, cameras, origin_us):
    """Encode the logged camera stream at its exposure times on the Halos Safety Reasoner clock."""
    times = sorted(time for time in cameras if time >= origin_us)
    nominal_fps = (
        max(1, round((len(times) - 1) * 1e6 / (times[-1] - times[0])))
        if len(times) > 1
        else 1
    )
    with tempfile.TemporaryDirectory() as tmp:
        frames = Path(tmp)
        lines = ["ffconcat version 1.0"]
        for i, timestamp in enumerate(times):
            name = f"{i}.png"
            with Image.open(io.BytesIO(cameras[timestamp].image_bytes)) as image:
                image.thumbnail((960, 600))
                image.convert("RGB").save(frames / name)
            lines.extend([f"file {name}", "option framerate 1000000"])
            if i + 1 < len(times):
                lines.append(f"duration {(times[i + 1] - timestamp) / 1e6:.6f}")
        (frames / "timeline.txt").write_text("\n".join(lines) + "\n")
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                "timeline.txt",
                "-fps_mode",
                "vfr",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                # Signal the nominal acquisition rate separately from the microsecond PTS.
                "-x264-params",
                f"fps={nominal_fps}/1",
                # Keep decode and presentation order identical for frame-accurate browser seeks.
                "-bf",
                "0",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path.resolve()),
            ],
            cwd=frames,
            check=True,
        )
    return (times[0] - origin_us) / 1e6


def write_media(directory, source, metadata, details):
    """Rebuild the evaluator's exact model inputs from the same ASL, metrics and map."""
    evidence = prepare_rollout(
        source, metadata["inputs"], metadata["reasoner_prompt"], metadata["usdz_dir"]
    )
    context = details["context"]
    if evidence["context"] != context:
        raise ValueError(
            "Reconstructed scene context differs from the saved model input"
        )
    blocks = evidence["messages"][1]["content"]
    for identity, block in zip(context["image_order"], blocks, strict=True):
        url = block["image_url"]["url"]
        (directory / f"{identity}.png").write_bytes(
            base64.b64decode(url.split(",", 1)[1])
        )
    _, _, cameras = read_rollout(source["asl_path"], metadata["inputs"]["camera_id"])
    start = write_video(
        directory / "rollout.mp4", cameras, details["render_start_timestamp_us"]
    )
    frames = [
        {**frame, "front": frame["front_id"] + ".png", "bev": frame["bev_id"] + ".png"}
        for frame in context["frames"]
    ]
    return {"video_start_s": start, "frames": frames}


class Evaluation:
    """Prepare individual indexed results on first view, sharing the same exporter with the CLI."""

    def __init__(self, output, destination):
        self.metadata = json.loads((output / "evaluation_metadata.json").read_text())
        if self.metadata["workflow"] != "closed_loop_reasoner":
            raise ValueError("Expected a closed_loop_reasoner evaluation directory")
        self.reader = ShardedArtifactReader(output, CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA)
        self.destination = destination
        self.lock = threading.Lock()
        keys = self.reader.schema.identity_columns
        self.sources = {
            tuple(source[key] for key in keys): source
            for source in self.metadata["source_rollouts"]
        }
        self.cases = []
        for i, (_, row) in enumerate(self.reader.index.iterrows()):
            source = self.sources[tuple(row[key] for key in keys)]
            path = Path(source["asl_path"])
            run_dir = next(
                (p.parent.name for p in path.parents if p.name == "alpasim"), None
            )
            self.cases.append(
                {
                    "path": str(i),
                    "title": f"{run_dir or row.source_run_uuid} · {row.scene_key}",
                    "rollout_id": row.rollout_id,
                }
            )
        if not self.cases:
            raise ValueError("No completed rollouts in the result index")
        (destination / "review.json").write_text(
            json.dumps({"name": output.name, "cases": self.cases}), encoding="utf-8"
        )

    def prepare_case(self, number):
        """Publish one complete case with media, or expose the record and a missing-source message."""
        if not 0 <= number < len(self.cases):
            raise IndexError("Unknown rollout")
        with self.lock:
            final = self.destination / str(number)
            if final.exists():
                return
            index = self.reader.index.iloc[number]
            metric = self.reader.get(index)
            keys = self.reader.schema.identity_columns
            identity = {key: getattr(metric, key) for key in keys}
            if any(value != index[key] for key, value in identity.items()):
                raise ValueError(
                    f"Result index and metric record disagree for {identity}"
                )
            source = self.sources[tuple(index[key] for key in keys)]
            details = metric.extras["safety_reasoner"]
            print(
                f"Preparing {number + 1}/{len(self.cases)}: {metric.rollout_id}",
                flush=True,
            )
            with tempfile.TemporaryDirectory(dir=self.destination) as tmp:
                directory = Path(tmp) / "case"
                directory.mkdir()
                try:
                    media = write_media(directory, source, self.metadata, details)
                except Exception as error:
                    # A failed reconstruction must not hide the stored verdict or publish partial media.
                    logger.exception(
                        "Could not rebuild media for %s", metric.rollout_id
                    )
                    media = {"error": f"Media unavailable: {error}", "frames": []}
                    directory = Path(tmp) / "record-only"
                    directory.mkdir()
                # Only failed generations need their original completion text in the review.
                fields = ["decisions", "prediction", "label_revision_attempts"]
                if details["prediction"] is None:
                    fields.extend(["decision_text", "explanation_text", "parse_error"])
                record = {
                    **identity,
                    "extras": {
                        "safety_reasoner": {
                            k: details[k] for k in fields if k in details
                        }
                    },
                    "summaries": {
                        k: v
                        for k, v in metric.summaries.items()
                        if metric.summary_valid[k]
                    },
                }
                (directory / "case.json").write_text(
                    json.dumps({"record": record, "media": media}, allow_nan=False),
                    encoding="utf-8",
                )
                directory.rename(final)
