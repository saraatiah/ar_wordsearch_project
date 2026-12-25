"""Confidence scores, top-3 candidates, and a second shape feature for confusable letters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from ar_wordsearch.recognition.templates import LETTERS

CONFUSABLE_GROUPS = ["OQDC", "IL", "UV", "EF", "CG", "BR", "PR", "MN", "VY", "KX", "HN", "ZN"]
FEATURE_NAMES = ["holes", "aspect", "left_stem", "top_width", "bottom_width", "tail_br", "mid_right"]
FEATURE_WEIGHTS = np.array([0.10, 0.22, 0.10, 0.05, 0.08, 0.30, 0.15], np.float32)


@dataclass
class CellReading:
    row: int
    col: int
    letter: str
    confidence: float
    margin: float
    candidates: List[Tuple[str, float]]
    blank: bool = False
    feature_used: bool = False

    def top3_text(self) -> str:
        return " ".join(f"{l}:{s:.2f}" for l, s in self.candidates)


def shape_features(crop: np.ndarray) -> np.ndarray:
    b = (crop > 0).astype(np.uint8)
    h, w = b.shape
    padded = cv2.copyMakeBorder(b * 255, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cnts, hier = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    if hier is not None:
        for c, hh in zip(cnts, hier[0]):
            if hh[3] != -1 and cv2.contourArea(c) >= max(3.0, 0.01 * h * w):
                holes += 1

    def extent(rows: slice) -> float:
        cols = np.where(b[rows].any(axis=0))[0]
        return 0.0 if cols.size == 0 else (cols.max() - cols.min() + 1) / w

    nr, nc = max(2, int(round(0.15 * h))), max(2, int(round(0.12 * w)))
    left = b[:, :nc].mean(axis=0).max() if w >= 1 else 0.0
    br = b[int(0.70 * h):, int(0.55 * w):].mean()
    mid = b[int(0.40 * h):int(0.62 * h), int(0.60 * w):].mean()
    return np.array(
        [holes, w / float(h), left, extent(slice(0, nr)), extent(slice(h - nr, h)), br, mid],
        np.float32,
    )


def confusion_matrix(truth: Sequence[str], pred: Sequence[str]) -> np.ndarray:
    cm = np.zeros((26, 26), np.int32)
    for t, p in zip(truth, pred):
        if t in LETTERS and p in LETTERS:
            cm[LETTERS.index(t), LETTERS.index(p)] += 1
    return cm


def top_confusions(cm: np.ndarray, k: int = 10) -> List[Tuple[str, str, int]]:
    off = cm.copy()
    np.fill_diagonal(off, 0)
    idx = np.dstack(np.unravel_index(np.argsort(-off, axis=None), off.shape))[0][:k]
    return [(LETTERS[i], LETTERS[j], int(off[i, j])) for i, j in idx if off[i, j] > 0]


def confusion_png(cm: np.ndarray, path: str, cell: int = 26) -> None:
    n, m = 26, 40
    img = np.full((n * cell + m, n * cell + m, 3), 255, np.uint8)
    mx = max(1, cm.max())
    for i in range(n):
        for j in range(n):
            v = cm[i, j]
            if v:
                shade = int(255 - 200 * v / mx)
                col = (shade, 255, shade) if i == j else (255, shade, shade)
                cv2.rectangle(
                    img,
                    (m + j * cell, m + i * cell),
                    (m + (j + 1) * cell - 1, m + (i + 1) * cell - 1),
                    col,
                    -1,
                )
                cv2.putText(img, str(v), (m + j * cell + 3, m + i * cell + cell - 8), cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 0, 0), 1)
    for i in range(n):
        cv2.putText(img, LETTERS[i], (m + i * cell + 7, m - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.putText(img, LETTERS[i], (8, m + i * cell + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(img, "true (rows) / predicted (cols)", (m, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
    cv2.imwrite(path, img)
