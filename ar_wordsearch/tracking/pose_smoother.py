"""T5: remove the small shaking of the tracked pose without making it lag.

Each frame moves the smoothed corners a part ``gain`` of the way to the measured
ones. The gain grows with the distance: sub-pixel noise on a still paper is
mostly ignored, and a real movement of ``follow_px`` or more is taken as it is.
The lag of any corner can therefore never exceed ``(1 - min_gain) * follow_px / 4``.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.grid.perspective import destination_rect


class PoseSmoother:
    def __init__(self, min_gain: float = 0.15, follow_px: float = 3.0) -> None:
        if not 0 < min_gain <= 1:
            raise ValueError("min_gain must be in (0, 1]")
        if follow_px <= 0:
            raise ValueError("follow_px must be > 0")
        self.min_gain = min_gain
        self.follow_px = follow_px
        self.corners: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.corners = None

    def update(self, grid: GridResult) -> np.ndarray:
        """Smoothed warp -> image homography for this frame."""
        measured = np.asarray(grid.corners, np.float64)
        if self.corners is None:
            self.corners = measured
        else:
            step = measured - self.corners
            distance = np.linalg.norm(step, axis=1).max()
            gain = min(1.0, self.min_gain + (1 - self.min_gain) * distance / self.follow_px)
            self.corners = self.corners + gain * step
        cs = grid.cell_size
        rect = destination_rect(grid.cols * cs, grid.rows * cs)
        return cv2.getPerspectiveTransform(np.float32(rect), np.float32(self.corners))
