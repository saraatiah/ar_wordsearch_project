"""Timing and image-quality metrics for T1 comparisons."""

from __future__ import annotations

import time
from typing import Callable, Dict

import numpy as np


def measure_time(function: Callable, image, repetitions: int = 30) -> Dict[str, object]:
    function(image)
    function(image)

    times = []
    result = None
    for _ in range(repetitions):
        start = time.perf_counter()
        result = function(image)
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

    return {
        "result": result,
        "average": float(np.mean(times)),
        "median": float(np.median(times)),
        "std": float(np.std(times)),
    }


def psnr(original: np.ndarray, processed: np.ndarray, peak: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB. Identical images return +inf."""
    a = original.astype(np.float64)
    b = processed.astype(np.float64)
    if a.shape != b.shape:
        raise ValueError(f"PSNR shape mismatch: {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(20.0 * np.log10(peak / np.sqrt(mse)))


def median_fps(frame_times_s: np.ndarray) -> float:
    if len(frame_times_s) == 0:
        return 0.0
    positive = np.asarray(frame_times_s, dtype=np.float64)
    positive = positive[positive > 0]
    if positive.size == 0:
        return 0.0
    return float(np.median(1.0 / positive))
