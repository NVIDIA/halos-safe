# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load prepared evidence archives for serving-conversation integrity checks."""

import hashlib
import json
import tarfile
from pathlib import Path
from typing import TypedDict

from halos_safe.evaluators.closed_loop.reasoner.inputs import conversation
from halos_safe.evaluators.closed_loop.reasoner.types import (
    JsonObject,
    ReasonerConversation,
    SceneContext,
)


class EvidenceImage(TypedDict):
    """Identity, archive member and checksum of one prepared reference image."""

    id: str
    file: str
    sha256: str


class EvidenceManifest(TypedDict):
    """Reference-archive fields consumed when reconstructing a serving conversation."""

    context_sha256: str
    images: list[EvidenceImage]


def load_evidence_archive(
    path: str | Path, inputs: JsonObject, prompts: JsonObject
) -> ReasonerConversation:
    """Load a verified prepared reference archive using the same serving conversation path."""
    with tarfile.open(path) as archive:
        manifest: EvidenceManifest = json.load(archive.extractfile("manifest.json"))
        context_bytes = archive.extractfile("context.json").read()
        if hashlib.sha256(context_bytes).hexdigest() != manifest["context_sha256"]:
            raise ValueError("Prepared context checksum differs")
        images, ids = [], []
        for item in manifest["images"]:
            payload = archive.extractfile(item["file"]).read()
            if hashlib.sha256(payload).hexdigest() != item["sha256"]:
                raise ValueError("Prepared image checksum differs")
            images.append(payload)
            ids.append(item["id"])
    context: SceneContext = json.loads(context_bytes)
    return conversation(context, images, ids, inputs, prompts)
