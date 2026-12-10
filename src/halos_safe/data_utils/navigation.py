# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read released PAI navigation instruction change points."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

DEFAULT_NAVIGATION_TEXT = "Follow the road."
NAVIGATION_RELATIVE_PATH = Path("navigation/navigation.parquet")


@dataclass(frozen=True)
class ClipNavigation:
    """Instruction change points on the PAI clip-relative microsecond clock."""

    timestamps_us: npt.NDArray[np.int64]
    texts: tuple[str, ...]

    @classmethod
    def read(cls, path: str | Path, clip_id: str) -> ClipNavigation:
        """Read one clip; uncovered clips use the default instruction."""
        frame = pd.read_parquet(
            path,
            columns=["timestamp", "nav_text"],
            filters=[("clip_id", "==", clip_id)],
        ).sort_values("timestamp")
        timestamps = frame["timestamp"].to_numpy(dtype=np.int64)
        if len(timestamps) and (timestamps[0] != 0 or np.any(np.diff(timestamps) <= 0)):
            raise ValueError(f"Navigation for {clip_id} must start at zero and increase strictly")
        texts = tuple(
            text.strip() if isinstance(text, str) and text.strip() else DEFAULT_NAVIGATION_TEXT
            for text in frame["nav_text"]
        )
        return cls(timestamps, texts)

    def at(self, timestamp_us: int) -> str:
        """Hold the last instruction at or before t, clamping pre-zero queries to zero."""
        if not len(self.timestamps_us):
            return DEFAULT_NAVIGATION_TEXT
        index = max(0, int(np.searchsorted(self.timestamps_us, timestamp_us, side="right")) - 1)
        return self.texts[index]
