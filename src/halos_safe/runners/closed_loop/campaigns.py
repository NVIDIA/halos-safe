# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan closed-loop campaigns and discover their output directories."""

import csv
import json
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from omegaconf import DictConfig


CAMPAIGN_MANIFEST = "campaigns.json"


@dataclass
class SuiteRows:
    index: int  # Index into the composed scenes.suite_configs, including its timing settings.
    filename: str
    rows: list[dict[str, str]]

    def write(self, directory: Path) -> None:
        with (directory / self.filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)


def partition_suites(scenes: DictConfig, alpasim_root: Path) -> list[list[SuiteRows]]:
    """Return replacement suites per campaign, or an empty list to use the original selection."""
    suites = []
    pins = defaultdict(set)
    filenames = set()
    for index, suite in enumerate(scenes.suite_configs):
        path = alpasim_root / suite.csv_path
        if path.name in filenames:
            raise ValueError(f"Duplicate scene suite filename: {path.name}")
        filenames.add(path.name)
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"clip_id", "uuid", "event_t0_us"}.issubset(reader.fieldnames or ()):
                raise ValueError(f"Expected clip_id, uuid and event_t0_us columns in {path}")
            rows = list(reader)
        for row in rows:
            pins[row["clip_id"].strip()].add(row["uuid"].strip())
        suites.append(SuiteRows(index, path.name, rows))
    if all(len(uuids) == 1 for uuids in pins.values()):
        return []

    excluded = set(scenes.exclude_clip_ids)
    if missing := excluded.difference(pins):
        raise ValueError(f"Cannot exclude clips that are not selected: {sorted(missing)}")
    if excluded == pins.keys():
        raise ValueError("Clip exclusions removed every selected clip")

    # Count distinct executable windows in authored order, before assigning campaigns.
    limit = scenes.limit_to_first_n
    selected = set()
    part_by_pin = defaultdict(dict)
    parts: list[dict[int, SuiteRows]] = []
    for suite in suites:
        offset = scenes.suite_configs[suite.index].get("t0_offset_us", 0)
        for row in suite.rows:
            clip, uuid = row["clip_id"].strip(), row["uuid"].strip()
            if clip in excluded:
                continue
            if limit > 0:
                start = row["event_t0_us"].strip()
                key = (clip, uuid, start if start == "AUTO" else int(start) + offset)
                if len(selected) >= limit and key not in selected:
                    continue
                selected.add(key)
            # The nth distinct artifact of each clip goes into the nth campaign.
            variants = part_by_pin[clip]
            part = variants.setdefault(uuid, len(variants))
            if part == len(parts):
                parts.append({})
            if suite.index not in parts[part]:
                parts[part][suite.index] = replace(suite, rows=[])
            parts[part][suite.index].rows.append(row)
    return [list(part.values()) for part in parts]


def campaign_dirs(sources: Sequence[str]) -> Iterator[Path]:
    """Expand split campaigns in manifest order and keep ordinary run directories as leaves."""
    for source in sources:
        root = Path(source).expanduser().resolve()
        manifest = root / CAMPAIGN_MANIFEST
        if manifest.is_file():
            parts = json.loads(manifest.read_text())["parts"]
            if not parts:
                raise ValueError(f"Empty campaign manifest: {manifest}")
            for part in parts:
                yield root / part
        else:
            yield root
