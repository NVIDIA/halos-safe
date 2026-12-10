# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Released navigation uses causal instruction holds on the PAI clip clock."""

import pandas as pd
import pytest

from halos_safe.data_utils.navigation import DEFAULT_NAVIGATION_TEXT, ClipNavigation


@pytest.fixture
def navigation_path(tmp_path):
    """Provide two clips whose navigation changes at different times."""
    path = tmp_path / "navigation.parquet"
    pd.DataFrame(
        {
            "clip_id": ["a", "a", "b"],
            "timestamp": [0, 2000000, 0],
            "nav_text": ["Continue straight", "Turn left in 42m", "Turn right"],
        }
    ).to_parquet(path)
    return path


@pytest.mark.parametrize(
    "timestamp,text",
    [
        (-100000, "Continue straight"),
        (1999999, "Continue straight"),
        (2000000, "Turn left in 42m"),
        (30000000, "Turn left in 42m"),
    ],
)
def test_instruction_holds_until_next_change(navigation_path, timestamp, text):
    """Lookups never read a later label and hold beyond the last instruction."""
    assert ClipNavigation.read(navigation_path, "a").at(timestamp) == text
    assert ClipNavigation.read(navigation_path, "b").at(timestamp) == "Turn right"


def test_missing_clip_and_blank_text_use_nonempty_default(navigation_path):
    """An uncovered clip or blank label still satisfies the public Edge input contract."""
    assert ClipNavigation.read(navigation_path, "missing").at(3000000) == DEFAULT_NAVIGATION_TEXT
    pd.DataFrame(
        {"clip_id": ["a", "a"], "timestamp": [0, 100], "nav_text": [None, " "]}
    ).to_parquet(navigation_path)
    navigation = ClipNavigation.read(navigation_path, "a")
    assert navigation.at(0) == navigation.at(100) == DEFAULT_NAVIGATION_TEXT


@pytest.mark.parametrize("timestamps", [[100], [0, 0]])
def test_invalid_change_point_clock_is_rejected(tmp_path, timestamps):
    """Malformed timelines must not silently choose ambiguous labels."""
    path = tmp_path / "navigation.parquet"
    pd.DataFrame(
        {"clip_id": ["a"] * len(timestamps), "timestamp": timestamps, "nav_text": "Turn left"}
    ).to_parquet(path)
    with pytest.raises(ValueError, match="start at zero and increase strictly"):
        ClipNavigation.read(path, "a")
