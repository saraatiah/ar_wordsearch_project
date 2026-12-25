"""T1 preprocessing pipeline: denoise, enhance, threshold, dual-resolution."""

from __future__ import annotations

import time
from typing import Dict

import numpy as np

from ar_wordsearch.preprocessing.filters import (
    add_gaussian_noise,
    apply_clahe,
    apply_motion_blur,
    denoise_image,
    normalize_illumination,
    sharpen_image,
    stretch_contrast,
    to_grayscale,
)
from ar_wordsearch.preprocessing.thresholding import apply_threshold
from ar_wordsearch.video.dual_resolution import DEFAULT_DETECT_SCALE, make_detection_pair

__all__ = [
    "add_gaussian_noise",
    "apply_clahe",
    "apply_motion_blur",
    "apply_threshold",
    "denoise_image",
    "normalize_illumination",
    "preprocess_image",
    "sharpen_image",
    "stretch_contrast",
    "to_grayscale",
]


def preprocess_image(
    image: np.ndarray,
    denoise_method: str = "gaussian",
    threshold_method: str = "otsu",
    use_normalization: bool = True,
    use_clahe: bool = True,
    use_sharpening: bool = True,
    detect_scale: float = DEFAULT_DETECT_SCALE,
    verbose: bool = False,
) -> Dict[str, object]:
    """
    Full T1 pipeline.

    Returns a dict with:
      gray, gray_enhanced, binary, small_gray, small_binary, timings
    The downscaled pair is for grid detection; the full-resolution images
    are kept for letter reading.
    """
    timings: Dict[str, float] = {}

    start = time.perf_counter()
    gray = to_grayscale(image)
    timings["grayscale"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    denoised = denoise_image(gray, method=denoise_method)
    timings["denoising"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    normalized = normalize_illumination(denoised) if use_normalization else denoised.copy()
    timings["normalization"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    enhanced = stretch_contrast(normalized)
    timings["contrast"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    if use_clahe:
        enhanced = apply_clahe(enhanced)
    timings["clahe"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    if use_sharpening:
        enhanced = sharpen_image(enhanced)
    timings["sharpening"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    binary = apply_threshold(enhanced, method=threshold_method, verbose=verbose)
    timings["threshold"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    small_gray, small_binary = make_detection_pair(enhanced, binary, scale=detect_scale)
    timings["downscale"] = (time.perf_counter() - start) * 1000

    timings["total"] = sum(timings.values())

    return {
        "gray": gray,
        "gray_enhanced": enhanced,
        "binary": binary,
        "small_gray": small_gray,
        "small_binary": small_binary,
        "timings": timings,
    }
