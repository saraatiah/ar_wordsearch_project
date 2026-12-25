"""T1: detection uses a downscaled copy; the full frame is kept for letters."""

from __future__ import annotations

import numpy as np

from ar_wordsearch.preprocessing import preprocess_image
from ar_wordsearch.video.dual_resolution import downscale_for_detection, make_detection_pair


def test_downscale_halves_gray():
    gray = np.zeros((720, 1280), np.uint8)
    small = downscale_for_detection(gray, scale=0.5)
    assert small.shape == (360, 640)


def test_binary_uses_nearest_neighbour():
    binary = np.zeros((100, 100), np.uint8)
    binary[10:20, 10:20] = 255
    small = downscale_for_detection(binary, scale=0.5)
    assert small.shape == (50, 50)
    assert set(np.unique(small)).issubset({0, 255})


def test_preprocess_keeps_full_and_small():
    frame = np.full((200, 320, 3), 200, np.uint8)
    frame[40:160, 80:240] = 20
    result = preprocess_image(frame)
    enhanced = result["gray_enhanced"]
    binary = result["binary"]
    small_gray, small_binary = result["small_gray"], result["small_binary"]
    assert enhanced.shape == (200, 320)
    assert binary.shape == (200, 320)
    assert small_gray.shape[0] == 100
    assert small_gray.shape[1] == 160
    assert small_binary.shape == small_gray.shape
    pair = make_detection_pair(enhanced, binary, scale=0.5)
    assert pair[0].shape == small_gray.shape
