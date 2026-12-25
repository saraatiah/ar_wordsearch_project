"""Downscaled frames for detection; full-resolution frames for letter reading."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

DEFAULT_DETECT_SCALE = 0.5


def downscale_for_detection(
    image: np.ndarray,
    scale: float = DEFAULT_DETECT_SCALE,
) -> np.ndarray:
    """Resize for grid detection. Nearest-neighbour is used for binary images."""
    if scale <= 0 or scale >= 1:
        return image.copy()
    height, width = image.shape[:2]
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_NEAREST if image.dtype == np.uint8 and _looks_binary(image) else cv2.INTER_AREA
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)


def _looks_binary(image: np.ndarray) -> bool:
    if image.ndim != 2:
        return False
    unique = np.unique(image)
    return unique.size <= 3 and set(unique.tolist()).issubset({0, 1, 255})


def make_detection_pair(
    gray: np.ndarray,
    binary: np.ndarray,
    scale: float = DEFAULT_DETECT_SCALE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (small_gray, small_binary) for the detection path."""
    height, width = gray.shape[:2]
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    small_gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    small_binary = cv2.resize(binary, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return small_gray, small_binary
