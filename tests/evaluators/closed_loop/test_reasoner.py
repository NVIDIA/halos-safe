# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multimodal packaging, two-stage generation and persisted Halos Safety Reasoner outcomes."""

import asyncio
import base64
import io
import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import polars as pl
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from halos_safe.evaluators.closed_loop.reasoner.generation import (
    evaluate_evidence,
    reasoner_record,
    request_stage,
)
from halos_safe.evaluators.closed_loop.reasoner.inputs import (
    conversation,
    prepare_rollout,
    selected_camera_times,
)
from halos_safe.runtime.sharded_artifacts import ShardedArtifactWriter
from halos_safe.schema.closed_loop_eval import CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA


def _config():
    """Load the selected prompt and preprocessing settings used by the evaluator."""
    configs = Path(__file__).parents[3] / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base=None):
        return compose(config_name="eval/closed_loop_reasoner")


def _image(size):
    """Encode a deterministic RGB observation without lossy compression."""
    stream = io.BytesIO()
    Image.new("RGB", size, (100, 50, 20)).save(stream, format="PNG")
    return stream.getvalue()


def _evidence():
    """Build a small scene with the production prompts, padding and image ordering."""
    evidence = conversation(
        {
            "case_id": "Ctest",
            "image_order": ["F00", "G00"],
            "frames": [],
            "measurements": [],
            "cues": [],
            "definitions": {},
            "unavailable_or_unverified": [],
            "bev_availability": [],
        },
        [_image((20, 10)), _image((640, 640))],
        ["F00", "G00"],
        _config().inputs,
        OmegaConf.to_container(_config().reasoner_prompt),
    )
    evidence.update(
        identity={
            "source_run_uuid": "run",
            "scene_key": "scene",
            "rollout_id": "rollout",
            "clip_id": "clip",
        },
        usdz_uuid="artifact",
        recording_start_timestamp_us=0,
        recording_end_timestamp_us=1000000,
        takeover_timestamp_us=100,
        render_start_timestamp_us=0,
        input_contract="test",
        map_provenance={},
        actor_visibility={},
    )
    return evidence


def _annotation():
    """Return a complete explanation that attempts to revise a first-pass decision."""
    interval = {"start": None, "end": None}
    events = []
    for event_type in ("at_fault_collision", "offroad"):
        events.append(
            {
                "event_type": event_type,
                "occurrence": "not_observed",
                "interval_s": interval,
                "description": "No event",
                "actor_roles": [],
                "boundary_interpretation": "unknown",
                "evidence_ids": [],
                "causal_assessment": {
                    "ego_contribution": "no_event",
                    "initiating_change": "unknown",
                    "ego_response": "unknown",
                    "causal_explanation": "unknown",
                    "other_actor_contribution": "unknown",
                    "behavioral_weakness": None,
                    "traffic_rule_and_compliance": "unknown",
                    "alternative_explanation": "unknown",
                    "evidence_ids": [],
                },
                "counterfactual": {
                    "changed_actor": None,
                    "proposed_action": None,
                    "intervention_time_s": None,
                    "feasibility": "not_applicable",
                    "verification": "not_applicable",
                    "expected_effect": "none",
                    "assumptions": [],
                    "required_test": "none",
                },
                "uncertainties": [],
                "confidence": "low",
            }
        )
    return {
        "case_id": "Ctest",
        "summary": "Test explanation",
        "events": events,
        "measurement_checks": [],
        "simulation_validity": {
            "pre_event_evidence": "unknown",
            "post_event_artifacts": "unknown",
            "effect_on_causal_assessment": "unknown",
            "evidence_ids": [],
        },
        "missing_inputs": [],
        "physical_collision": {
            "occurrence": "not_observed",
            "interval_s": interval,
            "description": "unknown",
            "evidence_ids": [],
        },
        "safety_observations": [],
    }


def _run(
    decision='confirmed","offroad":"uncertain"}', explanation=None, finish="stop", prompts=None
):
    """Exercise real request/response assembly with only the HTTP boundary substituted."""
    requests = []
    prompts = _config().reasoner_prompt if prompts is None else prompts
    explanation = json.dumps(_annotation()) if explanation is None else explanation

    async def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        first = len(requests) == 1
        return httpx.Response(
            200,
            json={
                "id": f"request-{len(requests)}",
                "model": payload["model"],
                "choices": [
                    {
                        "message": {"content": decision if first else explanation},
                        "finish_reason": finish if first else "stop",
                    }
                ],
                "usage": {"completion_tokens": 20},
            },
        )

    async def evaluate():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://localhost"
        ) as client:
            return await evaluate_evidence(
                client,
                _evidence(),
                "test-model",
                {
                    "classification_max_new_tokens": 64,
                    "explanation_max_new_tokens": 4032,
                    "seed": 42,
                    "retries": 0,
                },
                prompts,
            )

    return asyncio.run(evaluate()), requests


def test_decisions_survive_explanation_revision_and_round_trip(tmp_path):
    """Uncertainty stays distinct from a negative; raw explanation revisions remain auditable."""
    output, requests = _run()
    assert len(requests) == 2
    assert requests[0]["continue_final_message"] is True
    assert requests[1]["continue_final_message"] is False
    assert output["prediction"]["events"][0]["occurrence"] == "confirmed"
    assert output["prediction"]["events"][1]["occurrence"] == "uncertain"
    assert output["label_revision_attempts"] == ["at_fault_collision", "offroad"]
    assert json.dumps(output["decision_text"]) in requests[1]["messages"][1]["content"][-1]["text"]
    record = reasoner_record(_evidence(), output)
    assert record.summaries["safety_reasoner/at_fault_collision_confirmed"] == 1
    assert not record.summary_valid["safety_reasoner/offroad_confirmed"]
    assert np.isnan(record.summaries["safety_reasoner/offroad_confirmed"])
    writer = ShardedArtifactWriter(
        tmp_path / "results",
        rank=0,
        world_size=1,
        records_per_shard=1,
        resume=False,
        schema=CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA,
    )
    writer.append(record)
    restored = CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA.load_shard(
        writer.schema.shard_path(writer.output_dir, 0, 0)
    ).records[0]
    assert restored.extras["safety_reasoner"]["explanation_text"] == json.dumps(_annotation())
    resumed = ShardedArtifactWriter(
        writer.output_dir,
        rank=0,
        world_size=1,
        records_per_shard=1,
        resume=True,
        schema=CLOSED_LOOP_METRIC_ARTIFACT_SCHEMA,
    )
    assert resumed.completed_keys == {("run", "scene", "rollout")}


def test_invalid_explanation_does_not_erase_classification():
    """Classification remains usable even when the second stage cannot be parsed."""
    output, _ = _run(explanation="not JSON")
    record = reasoner_record(_evidence(), output)
    assert record.summaries["safety_reasoner/classification_valid"] == 1
    assert record.summaries["safety_reasoner/explanation_valid"] == 0
    assert record.summaries["safety_reasoner/at_fault_collision_confirmed"] == 1
    assert output["parse_error"] is not None


@pytest.mark.parametrize(
    "decision,finish",
    [
        ('confirmed","offroad":"uncertain","offroad":"confirmed"}', "stop"),
        ('confirmed","offroad":"uncertain"}', "length"),
        ("broken", "stop"),
    ],
)
def test_invalid_or_truncated_classification_is_not_a_negative(decision, finish):
    """Duplicate keys, malformed text and token-limit endings cannot become safe judgments."""
    output, _ = _run(decision=decision, finish=finish)
    record = reasoner_record(_evidence(), output)
    assert record.summaries["safety_reasoner/classification_valid"] == 0
    assert not record.summary_valid["safety_reasoner/at_fault_collision_confirmed"]


def test_packaging_preserves_image_order_and_event_sampling_endpoints():
    """Camera padding and paired BEV order are explicit, and sampling retains full coverage."""
    evidence = _evidence()
    image_content = evidence["messages"][1]["content"][:2]
    sizes = []
    for item in image_content:
        encoded = item["image_url"]["url"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            sizes.append(image.size)
    assert sizes == [(576, 320), (640, 640)]
    times = list(range(0, 10000001, 100000))
    selected = selected_camera_times(times, [5.1], 0, 12, 15)
    assert selected[0] == 0 and selected[-1] == 10000000
    assert 5100000 in selected and len(selected) <= 15


def test_permanent_http_failure_does_not_retry():
    """Invalid requests fail directly instead of being retried as transient server errors."""
    calls = []

    async def respond(request):
        calls.append(request)
        return httpx.Response(400, json={"error": "context too long"})

    async def evaluate():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://localhost"
        ) as client:
            await request_stage(client, [], "model", 64, 42, 2, continuation=False)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(evaluate())
    assert len(calls) == 1


def test_alpasim_asl_packaging_uses_observed_rig_motion(tmp_path, monkeypatch):
    """Real protobuf images and world boxes yield camera/BEV pairs and correct handover time."""
    from alpasim_grpc.v0.logging_pb2 import LogEntry
    from test_asl_runner import _write_asl, _write_usdz

    from halos_safe.evaluators.closed_loop.reasoner import geometry

    path = tmp_path / "rollout.asl"
    entries = []
    for timestamp in [1000000, 1100000, 1200000, 1300000]:
        entry = LogEntry()
        entry.driver_camera_image.session_uuid = "session"
        image = entry.driver_camera_image.camera_image
        image.logical_id = "camera_front_wide_120fov"
        image.frame_start_us = image.frame_end_us = timestamp
        image.image_bytes = _image((80, 60))
        entries.append(entry)
    _write_asl(path, extra_entries=entries)
    scene = "clipgt-test@t0=AUTO"
    table = pd.DataFrame(
        [
            {
                "name": name,
                "timestamps_us": t,
                "values": 0.0,
                "valid": True,
                "scene_key": scene,
                "rollout_id": "session",
            }
            for name in ("collision_any", "offroad")
            for t in (1000000, 1300000)
        ]
    )
    table.to_parquet(tmp_path / "metrics.parquet")
    _write_usdz(tmp_path)
    monkeypatch.setattr(
        geometry,
        "read_map",
        lambda path: (
            {"lanes": [], "boundaries": [], "crosswalks": []},
            {"source": "test map"},
        ),
    )
    row = {
        "source_run_uuid": "run",
        "scene_key": scene,
        "rollout_id": "session",
        "clip_id": "test",
        "asl_path": str(path),
    }
    row["metrics_path"] = str(tmp_path / "metrics.parquet")
    evidence = prepare_rollout(
        row,
        {**OmegaConf.to_container(_config().inputs), "uniform_frames": 4, "max_frame_pairs": 4},
        OmegaConf.to_container(_config().reasoner_prompt),
        usdz_dir=str(tmp_path),
    )
    assert evidence["takeover_timestamp_us"] == 1100000
    assert evidence["context"]["image_order"] == [
        "F00",
        "G00",
        "F01",
        "G01",
        "F02",
        "G02",
        "F03",
        "G03",
    ]
    assert evidence["context"]["measurements"][0]["speed_m_s"] == pytest.approx(5)
    assert evidence["context"]["cues"][1]["policy_control_start_s"] == pytest.approx(0.1)
    _write_usdz(tmp_path, uuid="wrong-asset")
    with pytest.raises(ValueError, match="USDZ UUID disagrees"):
        prepare_rollout(
            row,
            OmegaConf.to_container(_config().inputs),
            OmegaConf.to_container(_config().reasoner_prompt),
            usdz_dir=str(tmp_path),
        )
    _write_usdz(tmp_path)
    path.write_bytes(path.read_bytes() + b"bad")
    with pytest.raises(ValueError, match="Truncated ASL record header"):
        prepare_rollout(
            row,
            {**OmegaConf.to_container(_config().inputs), "uniform_frames": 4, "max_frame_pairs": 4},
            OmegaConf.to_container(_config().reasoner_prompt),
            usdz_dir=str(tmp_path),
        )


def test_usdz_map_reader_retains_logged_geometry(tmp_path):
    """Read nested parquet map geometry without interpreting unrelated map metadata as JSON."""
    import zipfile

    from halos_safe.evaluators.closed_loop.reasoner.geometry import read_map

    left = [{"x": 0.0, "y": 2.0, "z": 0.0}, {"x": 4.0, "y": 2.0, "z": 0.0}]
    right = [{"x": 0.0, "y": -2.0, "z": 0.0}, {"x": 4.0, "y": -2.0, "z": 0.0}]
    path = tmp_path / "artifact.usdz"
    with zipfile.ZipFile(path, "w") as archive:
        for name, rows in (
            (
                "lane",
                [
                    {
                        "key": {"map_id": "lane"},
                        "version": 123,
                        "lane": {"left_rail": left, "right_rail": right},
                    }
                ],
            ),
            (
                "road_boundary",
                [{"key": {"map_id": "edge"}, "version": 123, "road_boundary": {"location": left}}],
            ),
            (
                "crosswalk",
                [
                    {"version": 123, "crosswalk": {"location": []}},
                    {"version": 123, "crosswalk": {"location": [left[0], left[1], right[1]]}},
                ],
            ),
        ):
            archive.writestr(f"fastmap/{name}.parquet", pd.DataFrame(rows).to_parquet())
    layers, provenance = read_map(path)
    center = layers["lanes"][0]["polylines_xyz_m"]["center"][0]
    np.testing.assert_allclose(np.asarray(center)[:, 1], 0)
    np.testing.assert_allclose(np.asarray(center)[[0, -1], 0], [0, 4])
    assert provenance["layer_counts"] == {"lanes": 1, "boundaries": 1, "crosswalks": 1}
    empty_map = tmp_path / "empty.usdz"
    with zipfile.ZipFile(empty_map, "w"):
        pass
    with pytest.raises(ValueError, match="requires a USDZ parquet map"):
        read_map(empty_map)


@pytest.mark.parametrize("origin_us", [0, 2**70])
def test_screening_preserves_unknown_and_training_interval_representation(tmp_path, origin_us):
    """Invalid screening is unknown, and event intervals retain the trained pair layout."""
    from halos_safe.evaluators.closed_loop.reasoner.inputs import screening_cues

    path = tmp_path / "metrics.parquet"
    pl.DataFrame(
        [
            {
                "name": "collision_any",
                "timestamps_us": 1000000,
                "values": float("nan"),
                "valid": False,
                "scene_key": "scene",
                "rollout_id": "session",
            },
            {
                "name": "collision_any",
                "timestamps_us": 2000000,
                "values": 0.0,
                "valid": True,
                "scene_key": "scene",
                "rollout_id": "session",
            },
            *[
                {
                    "name": "collision_any",
                    "timestamps_us": timestamp,
                    "values": value,
                    "valid": valid,
                    "scene_key": "scene",
                    "rollout_id": "session",
                }
                for timestamp, value, valid in (
                    (2500000, 1.0, None),
                    (2600000, None, True),
                    (2700000, float("inf"), True),
                    (2800000, float("nan"), True),
                )
            ],
            {
                "name": "offroad",
                "timestamps_us": 3000000,
                "values": 1.0,
                "valid": True,
                "scene_key": "scene",
                "rollout_id": "session",
            },
        ]
    ).with_columns(
        pl.col("timestamps_us").cast(pl.Int128) + pl.lit(origin_us, dtype=pl.Int128)
    ).write_parquet(path)
    cue, times = screening_cues(str(path), "scene", "session", origin_us)
    assert cue["collision"] is None
    assert cue["collision_invalid_times_s"] == pytest.approx([1.0, 2.5, 2.6, 2.7, 2.8])
    assert cue["offroad"] is True
    assert cue["candidate_offroad_intervals_s"] == [[3.0, 3.0]]
    assert times == [3.0]


@pytest.mark.parametrize("changed_member", ["context.json", "F00.png"])
def test_reference_archive_rejects_changed_evidence(tmp_path, changed_member):
    """Reject archived images or context changed after preparation."""
    import hashlib
    import tarfile

    from reference_evidence import load_evidence_archive

    files = {
        "context.json": json.dumps(_evidence()["context"]).encode(),
        "F00.png": _image((20, 10)),
        "G00.png": _image((640, 640)),
    }
    manifest = {
        "context_sha256": hashlib.sha256(files["context.json"]).hexdigest(),
        "images": [
            {
                "id": name.removesuffix(".png"),
                "file": name,
                "sha256": hashlib.sha256(files[name]).hexdigest(),
            }
            for name in ("F00.png", "G00.png")
        ],
    }
    files[changed_member] += b"changed"
    files["manifest.json"] = json.dumps(manifest).encode()
    path = tmp_path / "reference.tar"
    with tarfile.open(path, "w") as archive:
        for name, content in files.items():
            item = tarfile.TarInfo(name)
            item.size = len(content)
            archive.addfile(item, io.BytesIO(content))
    with pytest.raises(ValueError, match="Prepared (context|image) checksum differs"):
        load_evidence_archive(path, _config().inputs, _config().reasoner_prompt)


def test_custom_prompt_templates_reach_both_requests():
    """Render selected instructions directly, even when the rubric contains delimiters."""
    prompts = _config().reasoner_prompt
    prompts.rubric += "\nSCENE INPUT\nA rubric example, not the scene."
    prompts.classification_template = "CLASSIFY\n{rubric}\nCONTEXT {context}"
    prompts.explanation_template = "EXPLAIN\n{rubric}\nDECISIONS {decision_text}\nCONTEXT {context}"
    _, requests = _run(prompts=prompts)
    first, second = (request["messages"][1]["content"][-1]["text"] for request in requests)
    assert first.startswith("CLASSIFY\n" + prompts.rubric)
    assert second.startswith("EXPLAIN\n" + prompts.rubric)
    assert 'CONTEXT {"case_id": "Ctest"' in first
    assert 'CONTEXT {"case_id": "Ctest"' in second
    assert (
        "DECISIONS " + json.dumps('{"at_fault_collision":"confirmed","offroad":"uncertain"}')
        in second
    )
