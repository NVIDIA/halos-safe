# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Issue bounded two-stage chat requests and create summary-only metric records."""

import asyncio
import json
import logging
import time

import httpx
import jsonschema
import torch

from halos_safe.evaluators.closed_loop.reasoner.decisions import (
    assemble_annotation,
    decision_messages,
    explanation_messages,
)
from halos_safe.evaluators.closed_loop.reasoner.inputs import response_schema
from halos_safe.evaluators.closed_loop.reasoner.types import (
    ChatMessage,
    CompletionResponse,
    EventType,
    GenerationStage,
    JsonObject,
    PreparedRollout,
    ReasonerConversation,
    ReasonerOutput,
)
from halos_safe.schema.closed_loop_eval import ClosedLoopMetricRecord

logger = logging.getLogger(__name__)


async def request_stage(  # noqa: PLR0917 - explicit generation and retry contract
    client: httpx.AsyncClient,
    messages: list[ChatMessage],
    model: str,
    max_tokens: int,
    seed: int,
    retries: int,
    continuation: bool,
) -> GenerationStage:
    """Generate one stage, retrying transient transport/server failures with bounded backoff."""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "n": 1,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
        "add_generation_prompt": not continuation,
        "continue_final_message": continuation,
    }
    errors = []
    started = time.monotonic()
    for attempt in range(retries + 1):
        try:
            response = await client.post("/v1/chat/completions", json=payload)
            if response.status_code not in (429, 500, 502, 503, 504):
                response.raise_for_status()
                output: CompletionResponse = response.json()
                if output["model"] != model:
                    raise ValueError("Chat response belongs to a different served model")
                (choice,) = output["choices"]
                text = choice["message"]["content"]
                if not isinstance(text, str):
                    raise ValueError("Chat endpoint returned no textual completion")
                return {
                    "text": text,
                    "finish_reason": choice["finish_reason"],
                    "usage": output.get("usage", {}),
                    "request_id": output["id"],
                    "seconds": time.monotonic() - started,
                    "retry_errors": errors,
                }
            errors.append(f"HTTP {response.status_code}")
        except (httpx.TimeoutException, httpx.NetworkError) as error:
            errors.append(f"{type(error).__name__}: {error}")
        if attempt < retries:
            logger.warning("Retrying Halos Safety Reasoner stage: %s", errors[-1])
            await asyncio.sleep(min(2**attempt, 10))
    raise RuntimeError(f"Halos Safety Reasoner endpoint failed after {retries + 1} attempts: {errors}")


async def evaluate_evidence(
    client: httpx.AsyncClient,
    evidence: ReasonerConversation,
    model: str,
    generation: JsonObject,
    prompts: JsonObject,
) -> ReasonerOutput:
    """Classify one scene, explain its own decisions, and preserve both raw responses."""
    schema = response_schema()
    classification = decision_messages(evidence, prompts)
    first = await request_stage(
        client,
        classification,
        model,
        generation["classification_max_new_tokens"],
        generation["seed"],
        generation["retries"],
        continuation=True,
    )
    decision_text = prompts["classification_prefill"] + first["text"]
    explanation = explanation_messages(evidence, prompts, decision_text, schema)
    second = await request_stage(
        client,
        explanation,
        model,
        generation["explanation_max_new_tokens"],
        generation["seed"],
        generation["retries"],
        continuation=False,
    )
    assembled = assemble_annotation(decision_text, second["text"], schema)
    annotation: JsonObject | None = None
    parse_error: str | None = None
    try:
        if not assembled["decision_valid"]:
            raise ValueError("Invalid first-pass decisions")
        annotation = json.loads(assembled["generated_text"])
        jsonschema.validate(annotation, schema)
        if annotation["case_id"] != evidence["case_id"]:
            raise ValueError("Annotation case ID differs from the supplied scene")
    except (ValueError, KeyError, TypeError, jsonschema.ValidationError) as error:
        annotation = None
        parse_error = str(error)[:1200]
    return {
        **assembled,
        "prediction": annotation,
        "parse_error": parse_error,
        "stages": [first, second],
    }


def reasoner_record(evidence: PreparedRollout, output: ReasonerOutput) -> ClosedLoopMetricRecord:
    """Keep uncertain classifications separate from malformed or truncated responses."""
    rollout = evidence["identity"]
    first, second = output["stages"]
    classification_valid = bool(output["decision_valid"] and first["finish_reason"] == "stop")
    explanation_valid = output["prediction"] is not None and second["finish_reason"] == "stop"
    summaries = {
        "safety_reasoner/classification_valid": float(classification_valid),
        "safety_reasoner/explanation_valid": float(explanation_valid),
    }
    validity = dict.fromkeys(summaries, True)
    event: EventType
    for event in ("at_fault_collision", "offroad"):
        decisions = output.get("decisions")
        decision = decisions[event] if decisions is not None else None
        valid = classification_valid and decision != "uncertain"
        name = f"safety_reasoner/{event}_confirmed"
        summaries[name] = float(decision == "confirmed") if valid else float("nan")
        validity[name] = valid
    details = {
        **output,
        "input_contract": evidence["input_contract"],
        "context": evidence["context"],
        "render_start_timestamp_us": evidence["render_start_timestamp_us"],
        "interval_time_origin": "render_start_timestamp_us",
        "map_provenance": evidence["map_provenance"],
        "actor_visibility": evidence["actor_visibility"],
    }
    record = ClosedLoopMetricRecord(
        source_run_uuid=rollout["source_run_uuid"],
        scene_key=rollout["scene_key"],
        rollout_id=rollout["rollout_id"],
        clip_id=rollout["clip_id"],
        usdz_uuid=evidence["usdz_uuid"],
        recording_start_timestamp_us=evidence["recording_start_timestamp_us"],
        recording_end_timestamp_us=evidence["recording_end_timestamp_us"],
        takeover_timestamp_us=evidence["takeover_timestamp_us"],
        timestamps_us=torch.empty(0, dtype=torch.int64),
        metrics={},
        valid={},
        summaries=summaries,
        summary_valid=validity,
        extras={"safety_reasoner": details},
    )
    record.validate()
    return record
