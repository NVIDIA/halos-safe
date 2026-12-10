# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the portable review server and timestamp-preserving video export."""

import io
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import imageio_ffmpeg
import pytest
from PIL import Image

from halos_safe.evaluators.closed_loop.reasoner.export_review import write_video
from halos_safe.evaluators.closed_loop.reasoner.types import CameraObservation


def presentation_times(path):
    probe = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-i",
            str(path),
            "-vf",
            "showinfo",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [float(t) for t in re.findall(r"\bpts_time:([\d.]+)", probe.stderr)]


def test_rollout_uses_exposure_spacing_and_render_relative_origin(tmp_path):
    image = io.BytesIO()
    Image.new("RGB", (32, 16)).save(image, format="PNG")
    origin = 1_000_000
    times = [origin + dt for dt in (-20_000, 30_000, 130_333, 480_667)]
    cameras = {t: CameraObservation(t, t, image.getvalue(), "session") for t in times}
    path = tmp_path / "rollout.mp4"
    assert write_video(path, cameras, origin) == 0.03
    assert presentation_times(path) == pytest.approx([0, 0.100333, 0.450667])


def test_portable_launcher_serves_seekable_video_with_only_standard_library(tmp_path):
    (tmp_path / "review.json").write_text('{"cases": []}')
    (tmp_path / "rollout.mp4").write_bytes(bytes(range(256)))
    launcher = Path(__file__).resolve().parents[2] / "dashboards/reasoner/launch.py"
    server = subprocess.Popen(
        [sys.executable, "-S", str(launcher), str(tmp_path), "--port", "0"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        url = server.stdout.readline().strip().removeprefix("Open ")
        with urlopen(url, timeout=5) as response:
            assert b"Rollout video" in response.read()
        request = Request(url + "data/rollout.mp4", headers={"Range": "bytes=90-129"})
        with urlopen(request, timeout=5) as response:
            assert response.status == 206
            assert response.headers["Content-Range"] == "bytes 90-129/256"
            assert response.read() == bytes(range(90, 130))
    finally:
        server.terminate()
        server.wait(timeout=5)
