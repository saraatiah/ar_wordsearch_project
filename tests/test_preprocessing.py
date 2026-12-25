"""T1 preprocessing: denoise, threshold, pipeline shape, and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from ar_wordsearch.metrics import measure_time, psnr
from ar_wordsearch.preprocessing import (
    apply_clahe,
    apply_motion_blur,
    apply_threshold,
    denoise_image,
    preprocess_image,
    to_grayscale,
)
from ar_wordsearch.preprocessing.filters import (
    _percentiles_u8,
    add_gaussian_noise,
    stretch_contrast,
)


def _letter_image(size: int = 128) -> np.ndarray:
    img = np.full((size, size), 220, np.uint8)
    img[30:100, 55:75] = 25
    img[70:90, 55:100] = 25
    return img


def test_grayscale_from_bgr():
    bgr = np.zeros((10, 12, 3), np.uint8)
    bgr[:] = (0, 0, 255)
    gray = to_grayscale(bgr)
    assert gray.shape == (10, 12)
    assert gray.dtype == np.uint8


def test_denoise_methods_preserve_shape():
    gray = _letter_image()
    noisy = add_gaussian_noise(gray, sigma=20, rng=np.random.default_rng(1))
    for method in ("gaussian", "median", "bilateral", "none"):
        out = denoise_image(noisy, method=method)
        assert out.shape == gray.shape
        assert out.dtype == np.uint8


def test_psnr_identity_is_infinite():
    gray = _letter_image()
    assert psnr(gray, gray) == float("inf")


def test_denoise_improves_psnr_on_noise():
    gray = _letter_image()
    noisy = add_gaussian_noise(gray, sigma=25, rng=np.random.default_rng(2))
    denoised = denoise_image(noisy, method="gaussian")
    assert psnr(gray, denoised) > psnr(gray, noisy)


def test_motion_blur_lowers_psnr():
    gray = _letter_image()
    blurred = apply_motion_blur(gray, kernel_size=15, angle_deg=15)
    assert psnr(gray, blurred) < 40


def test_threshold_is_binary():
    gray = apply_clahe(_letter_image())
    for method in ("otsu", "adaptive", "adaptive_mean"):
        binary = apply_threshold(gray, method=method)
        assert set(np.unique(binary)).issubset({0, 255})


def test_pipeline_keys_and_timings():
    bgr = np.dstack([_letter_image()] * 3)
    result = preprocess_image(bgr)
    for key in ("gray", "gray_enhanced", "binary", "small_gray", "small_binary", "timings"):
        assert key in result
    assert result["timings"]["total"] > 0
    measured = measure_time(lambda img: preprocess_image(img), bgr, repetitions=3)
    assert measured["median"] > 0
    assert measured["result"]["binary"].shape == result["binary"].shape


@pytest.mark.parametrize("shape", [(128, 128), (37, 53), (3, 5)])
def test_histogram_percentiles_equal_numpy(shape):
    gray = np.random.default_rng(3).normal(150, 30, shape).clip(0, 255).astype(np.uint8)
    q = (0, 1, 37.5, 99, 100)
    np.testing.assert_allclose(_percentiles_u8(gray, q), np.percentile(gray, q))


def test_stretch_contrast_uses_full_range_and_skips_flat_images():
    out = stretch_contrast(np.tile(np.arange(100, 150, dtype=np.uint8), (50, 1)))
    assert out.min() == 0 and out.max() == 255
    flat = np.full((20, 20), 90, np.uint8)
    assert np.array_equal(stretch_contrast(flat), flat)
