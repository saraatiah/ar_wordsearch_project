"""Otsu vs adaptive on a real sample image."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.preprocessing import preprocess_image, to_grayscale
from ar_wordsearch.preprocessing.thresholding import apply_threshold

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


@pytest.mark.parametrize("method", ["otsu", "adaptive", "adaptive_mean"])
def test_real_sample_threshold(method):
    path = next(SAMPLES.glob("*.png"))
    image = cv2.imread(str(path))
    gray = to_grayscale(image)
    binary = apply_threshold(gray, method=method)
    assert set(np.unique(binary)).issubset({0, 255})
    ratio = cv2.countNonZero(binary) / binary.size
    assert 0.0 < ratio < 0.95


def test_full_pipeline_on_sample():
    path = next(SAMPLES.glob("*.png"))
    image = cv2.imread(str(path))
    result = preprocess_image(image)
    assert result["gray_enhanced"].shape[:2] == to_grayscale(image).shape
    assert result["small_gray"].shape[0] < result["gray_enhanced"].shape[0]
