# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed records exchanged by rollout preparation, model serving and result assembly.

Typed dictionaries preserve the JSON and multiprocessing representations. ``JsonObject``
marks extensible JSON Schema documents, schema-validated model annotations and nested
training-helper payloads. The records passed between pipeline stages have explicit fields.
"""

from typing import Any, Literal, NamedTuple, NotRequired, TypedDict

type JsonObject = dict[str, Any]
type EventType = Literal["at_fault_collision", "offroad"]
type EventOccurrence = Literal["confirmed", "uncertain", "not_observed"]


class RolloutSource(TypedDict):
    """Completed session identity and the source files needed to prepare its evidence."""

    source_run_uuid: str
    scene_key: str
    clip_id: str
    rollout_id: str
    asl_path: str
    metrics_path: str


class CameraObservation(NamedTuple):
    """One logged camera exposure, encoded pixels and source session identity."""

    exposure_start_us: int
    exposure_end_us: int
    image_bytes: bytes
    session_uuid: str


class ActorFootprint(TypedDict):
    """Observed actor geometry before visibility filtering and numeric serialization."""

    actor_id: str
    actor_class: str
    center: list[float]
    heading: float
    length: float
    width: float
    polygon: list[list[float]]


class LaneGeometry(TypedDict):
    """Lane center and rail polylines in world or observed ego coordinates."""

    polylines_xyz_m: dict[str, list[list[list[float]]]]


class RoadBoundaryGeometry(TypedDict):
    """Logged road-boundary polylines."""

    polylines_xyz_m: list[list[list[float]]]


class CrosswalkGeometry(TypedDict):
    """Logged crosswalk polygon vertices."""

    polygon_xyz_m: list[list[float]]


class MapLayers(TypedDict):
    """The three map geometry layers consumed by Halos Safety Reasoner BEV rendering."""

    lanes: list[LaneGeometry]
    boundaries: list[RoadBoundaryGeometry]
    crosswalks: list[CrosswalkGeometry]


class TextBlock(TypedDict):
    """A textual block in a multimodal chat message."""

    type: Literal["text"]
    text: str


class ImageURL(TypedDict):
    """An encoded image or image location understood by the serving endpoint."""

    url: str


class ImageBlock(TypedDict):
    """An ordered image block in a multimodal chat message."""

    type: Literal["image_url"]
    image_url: ImageURL


type ChatBlock = TextBlock | ImageBlock


class ChatMessage(TypedDict):
    """The message roles and content representation used by Halos Safety Reasoner requests."""

    role: Literal["system", "user", "assistant"]
    content: list[ChatBlock]


class SceneFrame(TypedDict):
    """Camera/BEV pairing with logged exposure times and geometry alignment."""

    front_id: str
    bev_id: str
    video_time_s: float
    frame_number: int
    exposure_start_us: NotRequired[int]
    exposure_end_us: NotRequired[int]
    geometry_log_time_s: NotRequired[float]
    actor_snapshot_offset_ms: NotRequired[float]


class SceneContext(TypedDict):
    """Scene input supplied to the model, retaining the training helpers' nested JSON payloads."""

    case_id: str
    image_order: list[str]
    frames: list[SceneFrame]
    measurements: list[JsonObject]
    cues: list[JsonObject]
    definitions: dict[str, str]
    unavailable_or_unverified: list[str]
    bev_availability: list[JsonObject]
    actor_ego_history: NotRequired[JsonObject]


class ReasonerConversation(TypedDict):
    """System message, ordered image content and scene context shared by both inference passes."""

    messages: list[ChatMessage]
    case_id: str
    context: SceneContext


class MapProvenance(TypedDict):
    """Origin and limitations of the map geometry used in BEV images."""

    source: str
    height_snapping: str
    layer_counts: dict[str, int]
    registration: str


class ActorVisibility(TypedDict):
    """Observed actor counts before and after applying the training visibility recipe."""

    source_observations: int
    retained_observations: int


class PreparedRollout(ReasonerConversation):
    """Complete loader-to-consumer queue message for one uniquely identified rollout."""

    identity: RolloutSource
    usdz_uuid: str
    recording_start_timestamp_us: int
    recording_end_timestamp_us: int
    takeover_timestamp_us: int
    render_start_timestamp_us: int
    input_contract: str
    map_provenance: MapProvenance
    actor_visibility: ActorVisibility


class EventDecisions(TypedDict):
    """Both categorical decisions required from the first generation pass."""

    at_fault_collision: EventOccurrence
    offroad: EventOccurrence


class GenerationStage(TypedDict):
    """Raw completion and execution diagnostics for one model request."""

    text: str
    finish_reason: str
    usage: JsonObject
    request_id: str
    seconds: float
    retry_errors: list[str]


class AnnotationAssembly(TypedDict):
    """Decision-first assembly, including diagnostics for incomplete or invalid stages."""

    decision_text: str
    explanation_text: str
    decision_valid: bool
    explanation_schema_valid: bool | None
    label_revision_attempts: list[EventType]
    generated_text: str
    decisions: NotRequired[EventDecisions]
    assembled_schema_valid: NotRequired[bool]


class ReasonerOutput(AnnotationAssembly):
    """Assembled rollout result before conversion into the shared metric artifact."""

    prediction: JsonObject | None
    parse_error: str | None
    stages: list[GenerationStage]


class CompletionMessage(TypedDict):
    """Text completion body returned by the external chat endpoint."""

    content: str | None


class CompletionChoice(TypedDict):
    """The completion choice fields consumed by the Halos Safety Reasoner client."""

    message: CompletionMessage
    finish_reason: str


class CompletionResponse(TypedDict):
    """External chat response fields consumed by stage execution."""

    id: str
    model: str
    choices: list[CompletionChoice]
    usage: NotRequired[JsonObject]


class ServingRuntime(TypedDict):
    """Serving package versions recorded for information in the server execution log."""

    vllm: str
    transformers: str
    torch: str
