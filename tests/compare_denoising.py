"""Compare Gaussian / Median / Bilateral denoise (PSNR and time)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from ar_wordsearch.metrics import psnr
from ar_wordsearch.preprocessing.filters import add_gaussian_noise, denoise_image


def _clean() -> np.ndarray:
    img = np.full((160, 160), 230, np.uint8)
    img[40:120, 70:90] = 20
    img[100:120, 70:130] = 20
    return img


@pytest.mark.parametrize("method", ["gaussian", "median", "bilateral"])
def test_each_denoiser_recovers_psnr(method):
    clean = _clean()
    noisy = add_gaussian_noise(clean, sigma=18, rng=np.random.default_rng(0))
    start = time.perf_counter()
    restored = denoise_image(noisy, method=method)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert restored.shape == clean.shape
    assert psnr(clean, restored) >= psnr(clean, noisy)
    assert elapsed_ms < 200
