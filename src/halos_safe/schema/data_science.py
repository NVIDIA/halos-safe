# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned per-policy snapshots of paired, untransformed evaluation measurements."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal, Self

import numpy as np
import pandas as pd

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]


@dataclass
class MetricDefinitions:
    """Evaluator configurations grouped by the workflow that produced measurements."""

    open_loop: dict[str, dict[str, JsonValue]]
    closed_loop: dict[str, dict[str, JsonValue]]

    def validate(self) -> None:
        """Require named evaluator configuration mappings in both workflows."""
        for definitions in (self.open_loop, self.closed_loop):
            if not isinstance(definitions, dict) or any(
                not isinstance(name, str) or not name or not isinstance(config, dict)
                for name, config in definitions.items()
            ):
                raise ValueError("Metric definitions must map evaluator names to configurations")

    def to_dict(self) -> dict[str, JsonValue]:
        """Serialize workflow definitions using the persisted JSON structure."""
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, JsonValue]) -> Self:
        """Decode and validate workflow definitions at the JSON boundary."""
        definitions = cls(**payload)
        definitions.validate()
        return definitions


@dataclass
class AlpaSimMetricSource:
    """AlpaSim campaign snapshots and aggregate results used by one metric evaluation."""

    # The native_* field names are part of the persisted dataset schema.
    run_uuid: str
    config_path: str
    config_sha256: str
    alpasim_config_yaml: str
    native_config_path: str
    native_config_sha256: str
    summary_path: str
    summary_sha256: str
    summary_schema_version: int

    def validate(self) -> None:
        """Require source identities, AlpaSim settings, supported format and content hashes."""
        for value in (
            self.run_uuid,
            self.config_path,
            self.alpasim_config_yaml,
            self.native_config_path,
            self.summary_path,
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(
                    "AlpaSim metric provenance requires paths, settings and run identity"
                )
        for value in (self.config_sha256, self.native_config_sha256, self.summary_sha256):
            _validate_sha256(value)
        if type(self.summary_schema_version) is not int or self.summary_schema_version != 1:
            raise ValueError("Unsupported AlpaSim summary schema version")


@dataclass
class EvaluationSource:
    """A source metric directory and the evaluation metadata copied into the snapshot."""

    kind: Literal["open_loop", "closed_loop"]
    directory: str
    evaluation_metadata: dict[str, JsonValue]
    index_sha256: str
    native_metrics: list[AlpaSimMetricSource] = field(default_factory=list)

    def validate(self) -> None:
        """Require a supported workflow, source directory, metadata mapping, and index hash."""
        if self.kind not in {"open_loop", "closed_loop"}:
            raise ValueError("Unknown evaluation source kind")
        if not isinstance(self.directory, str) or not self.directory:
            raise ValueError("Evaluation source directory must be non-empty")
        if not isinstance(self.evaluation_metadata, dict):
            raise ValueError("Evaluation source metadata must be a JSON mapping")
        _validate_sha256(self.index_sha256)
        for source in self.native_metrics:
            source.validate()
        if self.native_metrics:
            if self.kind != "closed_loop":
                raise ValueError("Only closed-loop sources can declare AlpaSim metrics")
            runs = [source.run_uuid for source in self.native_metrics]
            expected = {source["run_uuid"] for source in self.evaluation_metadata["source_runs"]}
            if len(set(runs)) != len(runs) or set(runs) != expected:
                raise ValueError("AlpaSim provenance must cover each source run exactly once")

    def to_dict(self) -> dict[str, JsonValue]:
        """Serialize the source using the persisted JSON structure."""
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, JsonValue]) -> Self:
        """Decode and validate a source at the JSON boundary."""
        source = cls(
            **{
                **payload,
                "native_metrics": [
                    AlpaSimMetricSource(**item) for item in payload["native_metrics"]
                ],
            }
        )
        source.validate()
        return source


@dataclass
class DatasetMetadata:
    """Policy identity, measurement ordering, definitions, and snapshot fingerprints.

    Fingerprints are unset while collecting measurements. The writer finalizes a
    copy; published JSON binds both Parquet files and the metadata itself.
    """

    checkpoint_id: str
    checkpoint_path: str
    metric_names: list[str]
    summary_names: list[str]
    metric_definitions: MetricDefinitions
    sources: list[EvaluationSource]
    schema_name: str = "halos_safe.data_science.pairs"
    schema_version: int = 3
    pairs_sha256: str | None = None
    unpaired_sha256: str | None = None
    dataset_sha256: str | None = None

    def validate(self) -> None:
        """Validate metadata independently of the number or contents of paired rows."""
        if self.schema_name != "halos_safe.data_science.pairs":
            raise ValueError("Unexpected paired dataset schema")
        if type(self.schema_version) is not int or self.schema_version != 3:
            raise ValueError("Unsupported paired dataset schema version")
        if any(
            not isinstance(value, str) or not value
            for value in (self.checkpoint_id, self.checkpoint_path)
        ):
            raise ValueError("Require checkpoint identity in policy dataset metadata")
        for names in (self.metric_names, self.summary_names):
            if (
                not isinstance(names, list)
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError("Measurement names must be lists of unique non-empty strings")
        if not self.metric_names:
            raise ValueError("Require at least one input metric")
        self.metric_definitions.validate()
        if not isinstance(self.sources, list):
            raise ValueError("Evaluation sources must be a list")
        for source in self.sources:
            source.validate()
        for value in (self.pairs_sha256, self.unpaired_sha256, self.dataset_sha256):
            if value is not None:
                _validate_sha256(value)

    def to_dict(self) -> dict[str, JsonValue]:
        """Convert typed metadata and its nested dataclasses to the existing JSON layout."""
        self.validate()
        payload: dict[str, JsonValue] = asdict(self)
        return {
            "schema_name": payload.pop("schema_name"),
            "schema_version": payload.pop("schema_version"),
            **payload,
        }

    def fingerprint(self) -> str:
        """Hash canonical metadata JSON, excluding the metadata fingerprint itself."""
        identity = self.to_dict()
        del identity["dataset_sha256"]
        return hashlib.sha256(
            json.dumps(identity, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    @classmethod
    def from_dict(cls, payload: dict[str, JsonValue]) -> Self:
        """Decode a published snapshot, validating its nested schema and fingerprint."""
        if any(
            payload[name] is None for name in ("pairs_sha256", "unpaired_sha256", "dataset_sha256")
        ):
            raise ValueError("Published metadata requires all snapshot fingerprints")
        metadata = cls(
            **{
                **payload,
                "metric_definitions": MetricDefinitions.from_dict(payload["metric_definitions"]),
                "sources": [EvaluationSource.from_dict(source) for source in payload["sources"]],
            }
        )
        metadata.validate()
        if metadata.fingerprint() != metadata.dataset_sha256:
            raise ValueError("Paired dataset metadata differs from its snapshot fingerprint")
        return metadata


def _validate_sha256(value: str) -> None:
    """Require a complete lowercase hexadecimal SHA-256 digest."""
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("Invalid SHA-256 fingerprint")


def validate_dataset(
    pairs: pd.DataFrame, unpaired: pd.DataFrame, metadata: DatasetMetadata
) -> None:
    """Validate both measurement tables and disjoint observation membership.

    Repeated rollouts may share OL observations. Unpaired observations may share
    a clip with paired rows, but never the same clip-relative timestamp.
    """
    metadata.validate()
    if pairs.pair_id.duplicated().any():
        raise ValueError("Require pairs with unique identities")
    if not pairs.empty and not metadata.summary_names:
        raise ValueError("Paired rollouts require named summaries")
    if pairs.duplicated(["source_run_uuid", "scene_key", "rollout_id"]).any():
        raise ValueError("Duplicate closed-loop rollout")
    paired_times: dict[str, set[int]] = {}
    for row in pairs.itertuples(index=False):
        if any(
            not isinstance(value, str) or not value
            for value in (
                row.pair_id,
                row.scene_window_id,
                row.clip_id,
                row.scenario_asset_id,
                row.source_run_uuid,
                row.scene_key,
                row.rollout_id,
            )
        ):
            raise ValueError("Paired rows require nonempty identity strings")
        times = np.asarray(row.metric_timestamps_us)
        values = np.stack(row.metric_values)
        summaries = np.asarray(row.summary_values)
        if values.dtype.kind not in "fiu" or summaries.dtype.kind not in "fiu":
            raise ValueError("Paired measurements and summaries must be numeric")
        if (
            times.ndim != 1
            or times.dtype.kind not in "iu"
            or row.start_us < 0
            or row.end_us <= row.start_us
            or not len(times)
            or np.any(times[1:] <= times[:-1])
            or times[0] < row.start_us
            or times[-1] > row.end_us
            or values.shape != (len(times), len(metadata.metric_names))
            or not row.start_us <= row.scored_start_us <= row.scored_end_us <= row.end_us
        ):
            raise ValueError(f"Invalid measurement sequence or scored interval: {row.pair_id}")
        if summaries.shape != (len(metadata.summary_names),):
            raise ValueError(f"Summary values do not match their names: {row.pair_id}")
        paired_times.setdefault(row.clip_id, set()).update(times)
    for _, group in pairs.groupby("scene_window_id"):
        reference = group.iloc[0]
        for row in group.iloc[1:].itertuples(index=False):
            if any(
                getattr(row, field) != reference[field]
                for field in ["clip_id", "scenario_asset_id", "start_us", "end_us"]
            ):
                raise ValueError("Scene window identity refers to different recorded contexts")
            if not np.array_equal(row.metric_timestamps_us, reference.metric_timestamps_us) or (
                not np.array_equal(
                    np.stack(row.metric_values), np.stack(reference.metric_values), equal_nan=True
                )
            ):
                raise ValueError("Repeated rollouts must share the same open-loop observations")

    if unpaired.clip_id.duplicated().any():
        raise ValueError("Unpaired observations must be grouped once per clip")
    if unpaired[["scene_window_id", "scenario_asset_id", "start_us", "end_us"]].notna().any().any():
        raise ValueError("Unpaired observations cannot declare a recorded scene window")
    for row in unpaired.itertuples(index=False):
        times = np.asarray(row.metric_timestamps_us)
        values = np.stack(row.metric_values)
        if values.dtype.kind not in "fiu":
            raise ValueError("Unpaired measurements must be numeric")
        if (
            not isinstance(row.clip_id, str)
            or not row.clip_id
            or times.ndim != 1
            or times.dtype.kind not in "iu"
            or not len(times)
            or times[0] < 0
            or np.any(times[1:] <= times[:-1])
            or values.shape != (len(times), len(metadata.metric_names))
        ):
            raise ValueError("Invalid unpaired measurement identity, times or shape")
        if paired_times.get(row.clip_id, set()).intersection(times):
            raise ValueError("Unpaired observations overlap paired observations")


def write_dataset(
    output_dir: str | Path,
    pairs: pd.DataFrame,
    metadata: DatasetMetadata,
    report: dict,
    unpaired_open_loop: pd.DataFrame,
) -> None:
    """Validate and publish both measurement tables to a fresh directory."""
    validate_dataset(pairs, unpaired_open_loop, metadata)
    if pairs.empty and unpaired_open_loop.empty:
        raise ValueError("Require paired or unmatched open-loop observations")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    pairs.to_parquet(root / "pairs.parquet", index=False)
    unpaired_open_loop.to_parquet(root / "unpaired_open_loop.parquet", index=False)
    hashes = {}
    for name in ("pairs", "unpaired_open_loop"):
        with (root / f"{name}.parquet").open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    finalized = replace(
        metadata,
        pairs_sha256=hashes["pairs"],
        unpaired_sha256=hashes["unpaired_open_loop"],
        dataset_sha256=None,
    )
    finalized = replace(finalized, dataset_sha256=finalized.fingerprint())
    (root / "metadata.json").write_text(
        json.dumps(finalized.to_dict(), indent=2, allow_nan=False) + "\n"
    )
    (root / "pairing_report.json").write_text(json.dumps(report, indent=2) + "\n")


def read_dataset(dataset_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, DatasetMetadata]:
    """Read both tables, verifying their fingerprints, metadata and observation membership."""
    root = Path(dataset_dir)
    payload: dict[str, JsonValue] = json.loads((root / "metadata.json").read_text())
    metadata = DatasetMetadata.from_dict(payload)
    for filename, expected in (
        ("pairs.parquet", metadata.pairs_sha256),
        ("unpaired_open_loop.parquet", metadata.unpaired_sha256),
    ):
        with (root / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Dataset artifact fingerprint differs from metadata: {filename}")
    pairs = pd.read_parquet(root / "pairs.parquet")
    unpaired = pd.read_parquet(root / "unpaired_open_loop.parquet")
    validate_dataset(pairs, unpaired, metadata)
    return pairs, unpaired, metadata
