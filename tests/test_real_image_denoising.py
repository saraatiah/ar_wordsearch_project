"""Run the three denoisers on a real sample image."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from ar_wordsearch.metrics import psnr
from ar_wordsearch.preprocessing.filters import denoise_image, to_grayscale

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


@pytest.mark.parametrize("method", ["gaussian", "median", "bilateral"])
def test_real_sample_denoise(method):
    path = next(SAMPLES.glob("*.png"))
    image = cv2.imread(str(path))
    assert image is not None
    gray = to_grayscale(image)
    out = denoise_image(gray, method=method)
    assert out.shape == gray.shape
    score = psnr(gray, out)
    assert score > 20
