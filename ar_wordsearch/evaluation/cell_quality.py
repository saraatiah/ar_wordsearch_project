"""How well the cells of a detected grid sit on the printed letters."""

from __future__ import annotations

import cv2
import numpy as np


def letter_offsets(warped: np.ndarray, rows: int, cols: int, cell_size: int) -> np.ndarray:
    """(rows, cols, 2) distance in cells from each cell centre to its letter.

    A letter belongs to the cell that holds the centre of its bounding box.
    Cells without a letter are NaN.
    """
    smooth = cv2.GaussianBlur(warped, (3, 3), 0)
    ink = cv2.adaptiveThreshold(
        smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, cell_size | 1, 20
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    offsets = np.full((rows, cols, 2), np.nan)
    biggest = np.zeros((rows, cols))
    for x, y, w, h, area in stats[1:count]:
        if not 0.22 * cell_size <= max(w, h) <= 1.25 * cell_size:
            continue
        cx, cy = (x + w / 2) / cell_size, (y + h / 2) / cell_size
        r, c = int(cy), int(cx)
        if r < rows and c < cols and area > biggest[r, c]:
            biggest[r, c] = area
            offsets[r, c] = cx - c - 0.5, cy - r - 0.5
    return offsets


def alignment(warped: np.ndarray, rows: int, cols: int, cell_size: int) -> dict:
    """Median and largest letter offset (in cells), and cells without a letter."""
    distance = np.linalg.norm(letter_offsets(warped, rows, cols, cell_size), axis=2)
    empty = np.isnan(distance)
    if empty.all():
        return {"median_offset": float("nan"), "max_offset": float("nan"), "empty_cells": empty.size}
    return {
        "median_offset": float(np.nanmedian(distance)),
        "max_offset": float(np.nanmax(distance)),
        "empty_cells": int(empty.sum()),
    }
