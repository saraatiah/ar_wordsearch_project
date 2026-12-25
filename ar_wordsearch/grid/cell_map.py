"""Cell map: (row, col), centre in the original image, and eight neighbours."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

# 8 search directions as (d_row, d_col): N, NE, E, SE, S, SW, W, NW
DIRECTIONS: List[Tuple[int, int]] = [
    (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1),
]


def build_neighbor_map(rows: int, cols: int) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
    """(r, c) -> list of the (up to 8) in-bounds neighbours, in DIRECTIONS order."""
    neighbors = {}
    for r in range(rows):
        for c in range(cols):
            neighbors[(r, c)] = [
                (r + dr, c + dc)
                for dr, dc in DIRECTIONS
                if 0 <= r + dr < rows and 0 <= c + dc < cols
            ]
    return neighbors


def cell_map_records(centers: np.ndarray, neighbors: dict) -> List[dict]:
    rows, cols = centers.shape[:2]
    out = []
    for r in range(rows):
        for c in range(cols):
            x, y = centers[r, c]
            out.append({
                "row": r,
                "col": c,
                "center_x": round(float(x), 2),
                "center_y": round(float(y), 2),
                "neighbors": [list(n) for n in neighbors[(r, c)]],
            })
    return out
