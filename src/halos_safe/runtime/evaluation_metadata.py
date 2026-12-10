# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persist the model and configuration associated with evaluation artifacts."""

import json
from pathlib import Path
from typing import Any


def write_evaluation_metadata(output_dir: Path, metadata: dict[str, Any], rank: int) -> None:
    """Publish or validate provenance before a rank writes evaluation artifacts.

    Args:
        output_dir: Artifact directory already initialized by the sharded writer.
        metadata: JSON-compatible model, data, and evaluation settings.
        rank: Writer rank, used to name its temporary publication file.
    """
    path = output_dir / "evaluation_metadata.json"
    if not path.exists():
        temporary = path.with_name(f".{path.name}.rank={rank:05d}.tmp")
        temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        try:
            # A hard link publishes the complete file without replacing another rank's identity.
            path.hardlink_to(temporary)
        except FileExistsError:
            pass
        finally:
            temporary.unlink()
    if json.loads(path.read_text()) != metadata:
        raise ValueError(f"Existing evaluation metadata differs at {path}")
