"""Ink binarization for projection profiles."""

from __future__ import annotations

import numpy as np

from ar_wordsearch.grid.line_detection import binarize_ink, projection_profiles


def test_binarize_marks_dark_strokes():
    gray = np.full((80, 80), 220, np.uint8)
    gray[:, 20:24] = 10
    gray[20:24, :] = 10
    binary = binarize_ink(gray)
    assert binary[40, 22] == 255
    assert binary[40, 50] == 0
    cols, rows = projection_profiles(binary)
    assert cols[22] > cols[50]
    assert rows[22] > rows[50]
