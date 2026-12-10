# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Completed-run discovery, failure persistence, resume and final metric indexing."""

import asyncio
import io
import json
import os
import shlex
import zipfile
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path

import httpx
import pandas as pd
import pytest
from alpasim_grpc.v0.logging_pb2 import LogEntry
from omegaconf import OmegaConf
from PIL import Image
from test_asl_runner import _write_asl, _write_source
from test_reasoner import _annotation, _config

from halos_safe.evaluators.closed_loop.reasoner import runner
from halos_safe.evaluators.closed_loop.reasoner.export_review import Evaluation
from halos_safe.runtime.sharded_artifacts import ShardedArtifactReader
from halos_safe.schema.closed_loop_eval import CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA


@pytest.fixture
def reasoner_campaign(tmp_path, monkeypatch):
    """Prepare two on-disk rollouts with deterministic responses at the model boundary."""
    source, output = tmp_path / "source", tmp_path / "evaluation results"
    _write_source(source, "run", count=2)
    scene = "clipgt-test@t0=AUTO"
    for path in sorted(source.glob("alpasim/task-*/rollouts/*/*/*.asl")):
        session = path.parent.name
        entries = []
        for timestamp in (1000000, 1100000, 1200000, 1300000):
            image = io.BytesIO()
            Image.new("RGB", (20, 10)).save(image, format="PNG")
            entry = LogEntry()
            entry.driver_camera_image.session_uuid = session
            camera = entry.driver_camera_image.camera_image
            camera.logical_id = "camera_front_wide_120fov"
            camera.frame_start_us = camera.frame_end_us = timestamp
            camera.image_bytes = image.getvalue()
            entries.append(entry)
        _write_asl(path, session, extra_entries=entries)
        pd.DataFrame(
            [
                {
                    "name": name,
                    "values": 0.0,
                    "valid": True,
                    "timestamps_us": 1200000,
                    "scene_key": scene,
                    "rollout_id": session,
                }
                for name in ("collision_any", "offroad")
            ]
        ).to_parquet(path.with_name("metrics.parquet"))
    cache = tmp_path / "cache"
    asset_dir = cache / "scenesets/test"
    asset_dir.mkdir(parents=True)
    usdz = asset_dir / "artifact.usdz"
    left = [{"x": 0.0, "y": 2.0, "z": 0.0}, {"x": 4.0, "y": 2.0, "z": 0.0}]
    right = [{"x": 0.0, "y": -2.0, "z": 0.0}, {"x": 4.0, "y": -2.0, "z": 0.0}]
    with zipfile.ZipFile(usdz, "w") as archive:
        archive.writestr("metadata.yaml", json.dumps({"uuid": "artifact"}))
        archive.writestr(
            "clipgt/clip.parquet",
            pd.DataFrame(
                [
                    {
                        "key": {
                            "clip_id": "test",
                            "time_range": {"start_micros": 100000, "end_micros": 2000000},
                        }
                    }
                ]
            ).to_parquet(index=False),
        )
        for name, rows in (
            ("lane", [{"key": {"map_id": "L"}, "lane": {"left_rail": left, "right_rail": right}}]),
            ("road_boundary", [{"key": {"map_id": "B"}, "road_boundary": {"location": left}}]),
            ("crosswalk", [{"crosswalk": {"location": [left[0], left[1], right[1]]}}]),
        ):
            archive.writestr(f"fastmap/{name}.parquet", pd.DataFrame(rows).to_parquet())
    config = OmegaConf.merge(
        _config(),
        {
            "run_name": "test",
            "server": {"python": "test-python", "dtype": "bfloat16"},
            "launch": {"ranks_per_array_element": 1},
            "source_run_dirs": [str(source)],
            "usdz_dir": str(asset_dir),
            "output_dir": str(output),
            "inputs": {
                "camera_id": "camera_front_wide_120fov",
                "uniform_frames": 2,
                "max_frame_pairs": 2,
            },
            "loader": {"workers": 1, "prefetch_rollouts": 1},
            "requests": {"concurrent_rollouts": 1, "timeout_s": 1},
            "generation": {
                "classification_max_new_tokens": 64,
                "explanation_max_new_tokens": 4032,
                "seed": 42,
                "retries": 0,
            },
            "runtime": {"resume": False, "progress_interval_s": 60},
            "artifacts": {"records_per_shard": 8, "flush_interval_s": 300},
        },
    )
    state = {"fail": True, "cases": [], "completed": []}

    async def respond(request):
        payload = json.loads(request.content)
        context = json.loads(
            payload["messages"][1]["content"][-1]["text"].split("\nSCENE INPUT\n", 1)[1]
        )
        case = context["case_id"]
        if case not in state["cases"]:
            state["cases"].append(case)
        if state["fail"] and len(state["cases"]) > 1:
            return httpx.Response(503)
        await asyncio.sleep(0)
        if payload["continue_final_message"]:
            text = 'confirmed","offroad":"not_observed"}'
        else:
            annotation = _annotation()
            annotation["case_id"] = case
            text = json.dumps(annotation)
            state["completed"].append(case)
        return httpx.Response(
            200,
            json={
                "id": case,
                "model": payload["model"],
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            },
        )

    class InlinePool:
        """Execute the packaging boundary locally so CPU tests need no shared-memory allocation."""

        def __init__(self, **kwargs):
            """Accept the worker allocation selected by the runner."""

        def submit(self, function, *args):
            """Preserve executor result/error semantics with real packaging functions."""
            future = Future()
            try:
                future.set_result(function(*args))
            except Exception as error:  # noqa: BLE001 - preserve executor error semantics
                future.set_exception(error)
            return future

        def shutdown(self, **kwargs):
            """Finish the synchronous test executor."""

    @contextmanager
    def local_endpoint(*args):
        """Provide only the external serving boundary; lifecycle has separate process tests."""
        yield "http://localhost", "test-model"

    original_client = httpx.AsyncClient

    def client(**kwargs):
        """Use the real async client with a deterministic transport at the HTTP boundary."""
        return original_client(**kwargs, transport=httpx.MockTransport(respond))

    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(runner, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(runner, "local_server", local_endpoint)
    monkeypatch.setattr(runner.httpx, "AsyncClient", client)
    return config, state


def test_request_failure_flushes_results_and_resume_finishes_source_run(reasoner_campaign, caplog):
    """Persist real packaged rollouts across an endpoint failure without duplicate scoring."""
    config, state = reasoner_campaign
    output = Path(config.output_dir)
    config.output_dir = "~/" + os.path.relpath(output, Path.home().resolve())
    source = Path(config.source_run_dirs[0])
    usdz = Path(config.usdz_dir) / "artifact.usdz"
    caplog.set_level("INFO", logger=runner.__name__)
    with pytest.raises(ExceptionGroup):
        runner.run_closed_loop_reasoner(config)
    assert "Halos Safety Reasoner evaluation complete" not in caplog.text
    assert not (output / "result_index.parquet").exists()
    indices = pd.read_parquet(output / "rank=00000/result_index.parquet")
    assert len(indices) == 1
    config.runtime.resume = True
    state["fail"] = False
    runner.run_closed_loop_reasoner(config)
    assert "Halos Safety Reasoner evaluation complete. Results saved for 2 rollouts." in caplog.text
    dashboard_command = next(
        line for line in caplog.text.splitlines() if line.startswith("uv run --no-sync python")
    )
    assert Path(shlex.split(dashboard_command)[-1]).resolve() == output.resolve()
    reader = ShardedArtifactReader(output, CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA)
    records = [record for _, record in reader.iter_records()]
    assert {record.rollout_id for record in records} == {"session-0", "session-1"}
    assert all(record.usdz_uuid == "artifact" for record in records)
    assert all(
        (record.recording_start_timestamp_us, record.recording_end_timestamp_us)
        == (100000, 2000000)
        for record in records
    )
    assert len(state["completed"]) == 2
    assert all(
        record.summaries["safety_reasoner/at_fault_collision_confirmed"] == 1 for record in records
    )
    runner.run_closed_loop_reasoner(config)
    assert len(state["completed"]) == 2
    usdz.write_bytes(usdz.read_bytes() + b"changed")
    source_config = source / "halos.yaml"
    source_config.write_text(source_config.read_text() + "\n# Research notes\n")
    config.generation.retries = 2
    runner.run_closed_loop_reasoner(config)
    assert len(state["completed"]) == 2
    for section, key, value in (
        ("generation", "seed", 43),
        ("inputs", "max_frame_pairs", 3),
        ("server", "dtype", "float32"),
        ("server", "model_id", "test/other-model"),
        ("server", "revision", "a" * 40),
    ):
        original = config[section][key]
        config[section][key] = value
        with pytest.raises(ValueError, match="metadata differs"):
            runner.run_closed_loop_reasoner(config)
        config[section][key] = original

    for key in (
        "system",
        "rubric",
        "classification_template",
        "classification_prefill",
        "explanation_template",
    ):
        original = config.reasoner_prompt[key]
        config.reasoner_prompt[key] += "\nAdditional evaluation instruction."
        with pytest.raises(ValueError, match="metadata differs"):
            runner.run_closed_loop_reasoner(config)
        config.reasoner_prompt[key] = original


def test_review_pairs_prediction_with_its_rollout_even_if_media_is_unavailable(
    reasoner_campaign, tmp_path
):
    """Keep cases paired with their evidence and return saved decisions for a broken scene asset."""

    config, state = reasoner_campaign
    state["fail"] = False
    runner.run_closed_loop_reasoner(config)
    review = tmp_path / "review"
    review.mkdir()
    evaluation = Evaluation(Path(config.output_dir), review)
    for i, case in enumerate(evaluation.cases):
        if i == 1:
            (Path(config.usdz_dir) / "artifact.usdz").write_bytes(b"incomplete archive")
        evaluation.prepare_case(i)
        directory = review / case["path"]
        result = json.loads((directory / "case.json").read_text())
        record = result["record"]
        assessment = record["extras"]["safety_reasoner"]
        assert record["rollout_id"] == case["rollout_id"]
        assert assessment["prediction"]["case_id"] == state["cases"][i]
        assert assessment["decisions"]["at_fault_collision"] == "confirmed"
        assert assessment["label_revision_attempts"] == ["at_fault_collision"]
        if i == 0:
            assert (directory / "rollout.mp4").stat().st_size > 0
            assert [(f["front_id"], f["bev_id"]) for f in result["media"]["frames"]] == [
                ("F00", "G00"),
                ("F01", "G01"),
            ]
        else:
            assert result["media"]["error"]
            assert list(directory.iterdir()) == [directory / "case.json"]
