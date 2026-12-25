"""The true letters of the printed sample, and how a read compares with them."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_LETTERS = ROOT / "data" / "samples" / "example_1_letters.txt"


def load_letters(path=SAMPLE_LETTERS) -> np.ndarray:
    """Letter matrix from a text file with one row per line."""
    rows = Path(path).read_text(encoding="utf-8-sig").split()
    if len({len(row) for row in rows}) != 1:
        raise ValueError(f"Rows of different length in {path}")
    return np.array([list(row.upper()) for row in rows])


def snapshot_paths() -> List[Path]:
    """The ten camera snapshots of the printed sample, in shooting order."""
    return sorted((ROOT / "snapshots").glob("snapshot_*.jpg"))


def letter_accuracy(rec, truth: np.ndarray) -> float:
    """Share of cells read correctly. A missing or wrongly sized grid scores 0."""
    if rec is None or rec.matrix.shape != truth.shape:
        return 0.0
    return float((rec.matrix == truth).mean())
