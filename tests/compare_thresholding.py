"""Compare Otsu vs adaptive threshold on uneven lighting."""

from __future__ import annotations

import numpy as np

from ar_wordsearch.preprocessing.filters import stretch_contrast
from ar_wordsearch.preprocessing.thresholding import apply_threshold


def _uneven_letter() -> np.ndarray:
    img = np.full((120, 120), 200, np.uint8)
    img[30:90, 50:70] = 40
    gradient = np.linspace(0.4, 1.2, 120, dtype=np.float32)[None, :]
    return np.clip(img.astype(np.float32) * gradient, 0, 255).astype(np.uint8)


def test_otsu_and_adaptive_both_mark_ink():
    gray = stretch_contrast(_uneven_letter())
    otsu = apply_threshold(gray, method="otsu")
    adaptive = apply_threshold(gray, method="adaptive")
    # letter stem around columns 50-70 should contain ink (white in BINARY_INV)
    assert otsu[40:80, 52:68].mean() > 0
    assert adaptive[40:80, 52:68].mean() > 0
