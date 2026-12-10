# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resume cannot mix artifacts from different evaluation settings."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from halos_safe.runtime.evaluation_metadata import write_evaluation_metadata


def test_ranks_can_publish_one_provenance_record_concurrently(tmp_path):
    """Concurrent ranks agree on one complete, readable metadata file."""
    settings = {"checkpoint": "public-a2e", "manifest_sha256": "abc", "seed": 123}
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda rank: write_evaluation_metadata(tmp_path, settings, rank), range(4)))
    assert json.loads((tmp_path / "evaluation_metadata.json").read_text()) == settings
    assert not list(tmp_path.glob("*.tmp"))
    write_evaluation_metadata(tmp_path, settings, rank=0)
    with pytest.raises(ValueError, match="differs"):
        write_evaluation_metadata(tmp_path, {**settings, "seed": 456}, rank=0)
    assert json.loads((tmp_path / "evaluation_metadata.json").read_text()) == settings
