"""Otsu and adaptive thresholding. Ink is white (BINARY_INV)."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _odd_block_size(gray: np.ndarray) -> int:
    block_size = min(31, min(gray.shape))
    if block_size % 2 == 0:
        block_size -= 1
    return max(3, block_size)


def adaptive_threshold(gray: np.ndarray, method: str = "gaussian") -> np.ndarray:
    block_size = _odd_block_size(gray)
    adaptive_kind = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if method == "gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )
    return cv2.adaptiveThreshold(
        gray,
        255,
        adaptive_kind,
        cv2.THRESH_BINARY_INV,
        block_size,
        10,
    )


def otsu_threshold(gray: np.ndarray) -> Tuple[np.ndarray, float]:
    threshold_value, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    return binary, float(threshold_value)


def apply_threshold(gray: np.ndarray, method: str = "otsu", verbose: bool = False) -> np.ndarray:
    """
    ``otsu`` with a sanity check: if the ink ratio is implausible, fall back
    to adaptive Gaussian (same behaviour as the group T1 pipeline).
    """
    if method == "otsu":
        binary, _ = otsu_threshold(gray)
        foreground_ratio = cv2.countNonZero(binary) / binary.size
        if foreground_ratio < 0.02 or foreground_ratio > 0.40:
            if verbose:
                print("Otsu fallback: using Adaptive Threshold")
            return adaptive_threshold(gray, method="gaussian")
        return binary

    if method in ("adaptive", "adaptive_gaussian"):
        return adaptive_threshold(gray, method="gaussian")

    if method in ("adaptive_mean", "mean"):
        return adaptive_threshold(gray, method="mean")

    raise ValueError(f"Unknown threshold method: {method}")
