"""Run T1 to T3 on one image with different preprocessing choices."""

from __future__ import annotations

import cv2
import numpy as np

from ar_wordsearch.preprocessing import preprocess_image, to_grayscale
from ar_wordsearch.preprocessing.thresholding import adaptive_threshold, otsu_threshold

THRESHOLDS = {
    "otsu": lambda gray: otsu_threshold(gray)[0],
    "adaptive_gaussian": lambda gray: adaptive_threshold(gray, "gaussian"),
    "adaptive_mean": lambda gray: adaptive_threshold(gray, "mean"),
}


def detect(image: np.ndarray, detector, denoise: str = "gaussian"):
    """Grid found by the application's own T1 and T2, or None."""
    prepared = preprocess_image(image, denoise_method=denoise)
    return detector.detect(prepared["gray_enhanced"], prepared["small_gray"])


def read_image(image: np.ndarray, detector, reader, words=(), denoise: str = "gaussian"):
    """(grid, recognition) as the application reads one image, or (None, None)."""
    grid = detect(image, detector, denoise)
    return (None, None) if grid is None else (grid, reader.read_grid(grid, words))


def read_thresholded(image: np.ndarray, grid, reader, method: str, words=()):
    """Read the letters from a black and white image made with one threshold.

    The grid position is given, so only the threshold can change the result.
    """
    binary = THRESHOLDS[method](to_grayscale(image))
    warped = grid.warp_gray(cv2.bitwise_not(binary))
    flat = type(grid)(**{**grid.__dict__, "warped": warped})
    return reader.read_grid(flat, words)
