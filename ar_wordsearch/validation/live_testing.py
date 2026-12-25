"""Sharpness gate and snapshot helpers for T1 live testing."""

from __future__ import annotations

import os
from collections import deque
from typing import Tuple

import cv2
import numpy as np


class QualityGate:
    """Accept a frame when Laplacian sharpness is at least ``ratio`` of the recent median.

    Sharpness depends on the scene as well as on blur. After ``n`` rejections in
    a row the scene itself has changed, so those frames become the new reference
    instead of every later frame being called blurry.
    """

    def __init__(self, n: int = 15, ratio: float = 0.6):
        self.history = deque(maxlen=n)
        self.rejected = deque(maxlen=n)
        self.ratio = ratio

    def calculate_sharpness(self, gray: np.ndarray) -> float:
        height, width = gray.shape
        y1, y2 = int(height * 0.2), int(height * 0.8)
        x1, x2 = int(width * 0.2), int(width * 0.8)
        roi = gray[y1:y2, x1:x2]
        # Same value as a float Laplacian with numpy's var(), four times as fast.
        _, std = cv2.meanStdDev(cv2.Laplacian(roi, cv2.CV_16S))
        return float(std[0, 0] ** 2)

    def update(self, gray: np.ndarray) -> Tuple[bool, float]:
        score = self.calculate_sharpness(gray)
        if len(self.history) == 0:
            self.history.append(score)
            return True, score
        good = self._is_sharp(score)
        if not good:
            self.rejected.append(score)
            if len(self.rejected) < self.rejected.maxlen:
                return False, score
            self.history = self.rejected.copy()
            good = self._is_sharp(score)
        self.rejected.clear()
        if good:
            self.history.append(score)
        return good, score

    def _is_sharp(self, score: float) -> bool:
        return bool(score >= self.ratio * float(np.median(self.history)))


def save_t1_snapshots(
    directory: str,
    timestamp: int,
    original: np.ndarray,
    enhanced: np.ndarray,
    binary: np.ndarray,
) -> Tuple[str, str, str]:
    """Write original / enhanced / binary snapshots. Returns the three paths."""
    os.makedirs(directory, exist_ok=True)
    original_path = os.path.join(directory, f"original_{timestamp}.jpg")
    enhanced_path = os.path.join(directory, f"enhanced_{timestamp}.jpg")
    binary_path = os.path.join(directory, f"binary_{timestamp}.jpg")
    cv2.imwrite(original_path, original)
    cv2.imwrite(enhanced_path, enhanced)
    cv2.imwrite(binary_path, binary)
    return original_path, enhanced_path, binary_path
