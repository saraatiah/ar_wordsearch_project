"""Denoising, illumination, contrast, sharpening, and synthetic motion blur."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


def denoise_image(gray: np.ndarray, method: str = "gaussian") -> np.ndarray:
    """Gaussian, median, or bilateral denoise. ``none`` returns a copy."""
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (3, 3), 0.8)
    if method == "median":
        return cv2.medianBlur(gray, 3)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)
    if method == "none":
        return gray.copy()
    raise ValueError(f"Unknown denoising method: {method}")


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape
    small = cv2.resize(
        gray,
        (max(1, width // 4), max(1, height // 4)),
        interpolation=cv2.INTER_AREA,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), 5)
    background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, background, scale=255)


def stretch_contrast(gray: np.ndarray, low: float = 1, high: float = 99) -> np.ndarray:
    """Stretch the ``low``..``high`` percentiles of a uint8 image to 0..255."""
    a, b = _percentiles_u8(gray, (low, high))
    if b - a < 10:
        return gray.copy()
    levels = np.arange(256, dtype=np.float32)
    table = np.clip((levels - a) * 255.0 / (b - a), 0, 255).astype(np.uint8)
    return cv2.LUT(gray, table)


def _percentiles_u8(gray: np.ndarray, q) -> np.ndarray:
    """Same values as ``np.percentile``, from a histogram instead of a sort."""
    counts = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    cumulative = np.cumsum(counts.astype(np.int64))
    rank = (gray.size - 1) * np.asarray(q, np.float64) / 100.0
    below = np.floor(rank)
    lo = np.searchsorted(cumulative, below, side="right")
    hi = np.searchsorted(cumulative, np.ceil(rank), side="right")
    return lo + (hi - lo) * (rank - below)


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return clahe.apply(gray)


def sharpen_image(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.0)
    return cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)


def apply_motion_blur(
    image: np.ndarray,
    kernel_size: int = 15,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Synthetic linear motion blur (T1 comparison requirement)."""
    if kernel_size < 1:
        return image.copy()
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.zeros((kernel_size, kernel_size), np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    center = (kernel_size / 2.0 - 0.5, kernel_size / 2.0 - 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (kernel_size, kernel_size))
    total = float(kernel.sum())
    if total <= 0:
        return image.copy()
    kernel /= total
    return cv2.filter2D(image, -1, kernel)


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float = 15.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Additive Gaussian noise for filter comparisons."""
    rng = rng or np.random.default_rng(0)
    noise = rng.normal(0.0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
