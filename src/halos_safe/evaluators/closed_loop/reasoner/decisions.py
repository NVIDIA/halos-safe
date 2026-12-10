# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preserve the checkpoint's decision-first prompts and annotation assembly."""

import json

import jsonschema

from halos_safe.evaluators.closed_loop.reasoner.types import (
    AnnotationAssembly,
    ChatMessage,
    EventDecisions,
    JsonObject,
    ReasonerConversation,
)


def event_group_for(labels: EventDecisions) -> str:
    """Group a case by confirmed events, remaining uncertainty, or no observed event."""
    if set(labels) != {"at_fault_collision", "offroad"} or not set(labels.values()) <= {
        "confirmed",
        "uncertain",
        "not_observed",
    }:
        raise ValueError("Invalid NuRec event labels")
    if "confirmed" in labels.values():
        return "confirmed"
    return "uncertain" if "uncertain" in labels.values() else "not_observed"


def _unique_object(pairs):
    """Reject duplicate JSON keys instead of silently accepting the final value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def decision_messages(evidence: ReasonerConversation, prompts: JsonObject) -> list[ChatMessage]:
    """Append classification instructions to the scene images and add the assistant prefill."""
    return [
        evidence["messages"][0],
        {
            "role": "user",
            "content": [
                *evidence["messages"][1]["content"],
                {
                    "type": "text",
                    "text": prompts["classification_template"].format(
                        rubric=prompts["rubric"],
                        context=json.dumps(
                            evidence["context"], ensure_ascii=False, allow_nan=False
                        ),
                    ),
                },
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": prompts["classification_prefill"]}],
        },
    ]


def parse_decisions(text: str) -> EventDecisions:
    """Accept exactly the two original label keys without duplicate keys or defaults."""
    labels: EventDecisions = json.loads(text, object_pairs_hook=_unique_object)
    if not isinstance(labels, dict):
        raise ValueError("CLE decisions must be a JSON object")
    event_group_for(labels)
    return labels


def explanation_messages(
    evidence: ReasonerConversation, prompts: JsonObject, decision_text: str, schema: JsonObject
) -> list[ChatMessage]:
    """Append full annotation instructions conditioned on the model's first-pass response."""
    return [
        evidence["messages"][0],
        {
            "role": "user",
            "content": [
                *evidence["messages"][1]["content"],
                {
                    "type": "text",
                    "text": prompts["explanation_template"].format(
                        rubric=prompts["rubric"],
                        schema=json.dumps(schema),
                        decision_text=json.dumps(decision_text, ensure_ascii=False),
                        context=json.dumps(
                            evidence["context"], ensure_ascii=False, allow_nan=False
                        ),
                    ),
                },
            ],
        },
    ]


def assemble_annotation(
    decision_text: str, explanation_text: str, schema: JsonObject
) -> AnnotationAssembly:
    """Lock model decisions while preserving raw explanations and explicit invalidity.

    Invalid output is never repaired with reference labels or fabricated explanation fields.
    Full-schema validity is diagnostic; the existing label scorer applies its own requirements.
    """
    result: AnnotationAssembly = {
        "decision_text": decision_text,
        "explanation_text": explanation_text,
        "decision_valid": False,
        "explanation_schema_valid": None,
        "label_revision_attempts": [],
        "generated_text": "",
    }
    try:
        decisions = parse_decisions(decision_text)
    except (ValueError, TypeError):
        return result
    result["decision_valid"] = True
    result["decisions"] = decisions
    result["explanation_schema_valid"] = False
    text = explanation_text.strip()
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text[8:-4]
    try:
        annotation = json.loads(text, object_pairs_hook=_unique_object)
        json.dumps(annotation, allow_nan=False)
    except (ValueError, TypeError):
        return result
    validator = jsonschema.Draft202012Validator(schema)
    if not isinstance(annotation, dict):
        return result
    events = annotation.get("events")
    if (
        not isinstance(events, list)
        or len(events) != 2
        or any(not isinstance(event, dict) for event in events)
        or any(not isinstance(event.get("event_type"), str) for event in events)
        or {event.get("event_type") for event in events} != set(decisions)
        or any(
            event.get("occurrence") not in ("confirmed", "uncertain", "not_observed")
            for event in events
        )
    ):
        return result
    result["explanation_schema_valid"] = validator.is_valid(annotation)
    for event in events:
        event_type = event["event_type"]
        if event["occurrence"] != decisions[event_type]:
            result["label_revision_attempts"].append(event_type)
        event["occurrence"] = decisions[event_type]
    result["assembled_schema_valid"] = validator.is_valid(annotation)
    result["generated_text"] = json.dumps(annotation, ensure_ascii=False, separators=(",", ":"))
    return result
