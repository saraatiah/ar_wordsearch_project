"""Ink binarization used to build row/column projection profiles."""

from __future__ import annotations

import cv2
import numpy as np

from ar_wordsearch.grid.frame import odd_kernel


def binarize_ink(gray: np.ndarray) -> np.ndarray:
    """Ink (dark strokes) = 255. Local threshold, robust to uneven light."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    block = min(odd_kernel(min(gray.shape) // 8, 15), 41)
    return cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 8
    )


def projection_profiles(binary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean ink along columns (x) and rows (y)."""
    ink = binary.astype(np.float64)
    col_profile = ink.mean(axis=0)
    row_profile = ink.mean(axis=1)
    return col_profile, row_profile
