"""Synthetic motion blur: PSNR drop and sharpness drop."""

from __future__ import annotations

import cv2
import numpy as np

from ar_wordsearch.metrics import psnr
from ar_wordsearch.preprocessing.filters import apply_motion_blur
from ar_wordsearch.validation.live_testing import QualityGate


def test_motion_blur_degrades_psnr_and_sharpness():
    img = np.full((180, 180), 220, np.uint8)
    img[40:140, 80:100] = 15
    blurred = apply_motion_blur(img, kernel_size=21, angle_deg=20)
    gate = QualityGate()
    sharp_clean = gate.calculate_sharpness(img)
    sharp_blur = gate.calculate_sharpness(blurred)
    assert psnr(img, blurred) < psnr(img, img)
    assert sharp_blur < sharp_clean
    assert cv2.Laplacian(blurred, cv2.CV_32F).var() < cv2.Laplacian(img, cv2.CV_32F).var()
