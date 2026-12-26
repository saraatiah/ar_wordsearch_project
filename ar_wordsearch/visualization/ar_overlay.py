"""T5 overlay layer: word lines drawn once on the flat grid, then projected.

The lines live on a canvas in the coordinates of ``GridResult.warped``. Moving
the paper only changes the homography that carries the canvas into the frame,
so the canvas is redrawn only when the words, the grid, or the hidden cells
change.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ar_wordsearch.grid.curvature import unbend_points
from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.recognition.letter_reader import RecognitionResult
from ar_wordsearch.search.word_search import WordResult

# One BGR colour per word, for up to ten words. Bright enough for the status bar.
WORD_COLORS = [
    (80, 80, 255), (80, 210, 80), (255, 150, 60), (0, 200, 255), (230, 90, 220),
    (220, 220, 40), (0, 130, 255), (180, 130, 255), (120, 255, 190), (200, 160, 130),
]
_LINE_ALPHA = 0.5
_LINE_WIDTH = 0.62  # Of a cell.
# Bent paper reaches outside the plain homography square by up to a cell.
_BEND_MARGIN = 1.5
_NODE_PX = 16

Cell = Tuple[int, int]
# A word line: colour, first cell, last cell (cells of the warped grid).
Stroke = Tuple[Tuple[int, int, int], Cell, Cell]


def word_colors(words: Sequence[WordResult]) -> Dict[str, Tuple[int, int, int]]:
    """A fixed colour for every word, by its position in the word list."""
    names = list(dict.fromkeys(w.word for w in words))
    return {name: WORD_COLORS[i % len(WORD_COLORS)] for i, name in enumerate(names)}


def word_strokes(rec: RecognitionResult, words: Sequence[WordResult]) -> List[Stroke]:
    """Lines of all found words, moved from upright cells to warped-grid cells."""
    colors = word_colors(words)
    strokes = []
    for word in {w.word: w for w in words}.values():
        for placement in word.placements if word.found else ():
            first, last = (
                tuple(int(v) for v in rec.warped_index[cell])
                for cell in (placement.cells[0], placement.cells[-1])
            )
            strokes.append((colors[word.word], first, last))
    return strokes


class OverlayLayer:
    """The canvas with the word lines, and its projection onto a frame."""

    def __init__(self) -> None:
        self.n_redraws = 0
        self._key = None
        self._lines_key = None
        self._lines: Optional[np.ndarray] = None
        self._canvas: Optional[np.ndarray] = None
        self._margin = 0

    def update(
        self, grid: GridResult, strokes: Sequence[Stroke], hidden: Optional[np.ndarray] = None
    ) -> None:
        """Redraw the canvas if anything on it changed. ``hidden`` is per cell."""
        bend = None if grid.bend is None else grid.bend.tobytes()
        mask = None if hidden is None or not hidden.any() else hidden.tobytes()
        key = (grid.rows, grid.cols, grid.cell_size, bend, tuple(strokes), mask)
        if key == self._key:
            return
        self._key = key
        self.n_redraws += 1
        self._margin = 0
        self._canvas = None
        if not strokes:
            return
        # Drawing the lines is the slow part, and covered cells change far more
        # often than words, so the complete lines are kept and only cut again.
        lines_key = (grid.rows, grid.cols, grid.cell_size, tuple(strokes))
        if lines_key != self._lines_key:
            self._lines_key = lines_key
            self._lines = _draw_strokes(grid, strokes)
        canvas = self._lines.copy()
        if mask is not None:
            cs = grid.cell_size
            for r, c in np.argwhere(hidden):
                canvas[r * cs:(r + 1) * cs, c * cs:(c + 1) * cs] = 0
        if grid.bend is not None:
            self._margin = int(_BEND_MARGIN * grid.cell_size)
            canvas = _bend_canvas(canvas, grid, self._margin)
        self._canvas = canvas

    def project(self, frame: np.ndarray, h_inv: np.ndarray) -> np.ndarray:
        """Blend the canvas into ``frame`` in place, through warp -> image ``h_inv``."""
        if self._canvas is None:
            return frame
        m = self._margin
        to_image = h_inv @ np.array([[1, 0, -m], [0, 1, -m], [0, 0, 1]], np.float64)
        height, width = self._canvas.shape[:2]
        rect = np.float64([[[0, 0], [width, 0], [width, height], [0, height]]])
        corners = cv2.perspectiveTransform(rect, to_image)[0]
        if not np.isfinite(corners).all():
            return frame
        # Only the part of the frame around the paper is touched.
        x0, y0 = np.maximum(np.floor(corners.min(axis=0)), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(corners.max(axis=0)) + 1, frame.shape[1::-1]).astype(int)
        if x1 <= x0 or y1 <= y0:
            return frame
        shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        layer = cv2.warpPerspective(self._canvas, shift @ to_image, (int(x1 - x0), int(y1 - y0)))
        roi = frame[y0:y1, x0:x1]
        keep = cv2.cvtColor(255 - layer[..., 3], cv2.COLOR_GRAY2BGR)
        color = cv2.cvtColor(layer, cv2.COLOR_BGRA2BGR)  # A slice would be copied slowly.
        roi[:] = cv2.add(cv2.multiply(roi, keep, scale=1 / 255), color)
        return frame


def _draw_strokes(grid: GridResult, strokes: Sequence[Stroke]) -> np.ndarray:
    """BGRA canvas, colour already multiplied by alpha."""
    cs = grid.cell_size
    shape = (grid.rows * cs, grid.cols * cs)
    canvas = np.zeros((*shape, 4), np.float32)
    for color, first, last in strokes:
        a, b = (tuple(int((v + 0.5) * cs) for v in cell[::-1]) for cell in (first, last))
        # Thick OpenCV lines have round ends.
        line = cv2.line(np.zeros(shape, np.uint8), a, b, 255, int(_LINE_WIDTH * cs), cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(line)
        alpha = line[y:y + h, x:x + w, None].astype(np.float32) * (_LINE_ALPHA / 255)
        part = canvas[y:y + h, x:x + w]
        # Where words cross, both colours stay visible.
        part[:] = part * (1 - alpha) + alpha * np.float32([*color, 255])
    return np.round(canvas).astype(np.uint8)


def _bend_canvas(canvas: np.ndarray, grid: GridResult, margin: int) -> np.ndarray:
    """Put the paper's bend into the canvas, so one homography can project it."""
    height, width = canvas.shape[0] + 2 * margin, canvas.shape[1] + 2 * margin
    xs = np.arange(0, width + _NODE_PX, _NODE_PX, dtype=np.float64)
    ys = np.arange(0, height + _NODE_PX, _NODE_PX, dtype=np.float64)
    nodes = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2) - margin
    flat = unbend_points(nodes, grid.bend, grid.rows, grid.cols, grid.cell_size)
    flat = np.nan_to_num(flat, nan=-1e4, posinf=1e4, neginf=-1e4).clip(-1e4, 1e4)
    flat = flat.reshape(len(ys), len(xs), 2).astype(np.float32)
    # Sample the coarse map exactly at its nodes (no half-pixel shift).
    px, py = np.meshgrid(
        np.arange(width, dtype=np.float32) / _NODE_PX, np.arange(height, dtype=np.float32) / _NODE_PX
    )
    dense = cv2.remap(flat, px, py, cv2.INTER_LINEAR)
    return cv2.remap(canvas, dense, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
