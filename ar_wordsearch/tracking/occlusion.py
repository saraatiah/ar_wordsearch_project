"""T5: which cells are covered by a hand or a pen in the current frame.

Every cell of the current warp is compared (normalized cross-correlation) with
the same cell on a remembered view of the paper. NCC ignores brightness, so a
shadow does not count as a cover. Motion blur lowers the score of all cells
together, so the limit follows the median cell, which is an uncovered one as
long as less than half of the grid is covered.

Hand-held paper keeps changing its bend, which moves letters inside their cells
although nothing covers them. A cell that fails at its own place is therefore
searched for a short distance around it before it counts as covered.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.recognition.letter_reader import LetterReader, RecognitionResult
from ar_wordsearch.recognition.templates import inverse_transform
from ar_wordsearch.tracking.pose_refiner import cell_patches

# A cell is covered below this share of the median score.
_COVERED_SHARE = 0.75
# Below this median the pose does not fit the paper at all: show nothing.
_MIN_MEDIAN = 0.35
# How far a letter may have moved inside its cell, as a share of the cell.
_MAX_SHIFT = 0.3
# Frames a cell must look uncovered before its line comes back.
_SHOW_AFTER = 3
# A cell hidden this long is read once, in case the remembered view was the
# covered one (for example a thumb on the paper during the first read).
_RECHECK_AFTER = 15
_RECHECK_CONFIDENCE = 0.85


class OcclusionDetector:
    def __init__(self, reader: Optional[LetterReader] = None) -> None:
        self.reader = reader
        self.reset()

    def reset(self) -> None:
        self._layout = None
        self._letters: Optional[np.ndarray] = None
        self._reference: Optional[np.ndarray] = None
        self._clear_frames: Optional[np.ndarray] = None
        self._hidden_frames: Optional[np.ndarray] = None

    def update(
        self, grid: GridResult, warped: np.ndarray, rec: RecognitionResult
    ) -> np.ndarray:
        """Boolean (rows, cols) map of covered cells, in warped-grid layout.

        ``warped`` is the current frame seen through ``grid``.
        """
        patches = cell_patches(warped, grid.rows, grid.cols)
        letters = _letters_in_warp(rec, grid)
        layout = (grid.rows, grid.cols, rec.k, rec.mirrored)
        if layout != self._layout:
            self._layout = layout
            self._reference = patches
            self._clear_frames = np.full(len(patches), _SHOW_AFTER)
            self._hidden_frames = np.zeros(len(patches), int)
        else:
            # The vote corrected a letter, so the cell was remembered badly.
            changed = letters != self._letters
            self._reference[changed] = patches[changed]
        self._letters = letters

        score = _ncc(self._reference, patches)
        median = float(np.median(score))
        limit = max(_COVERED_SHARE * median, _MIN_MEDIAN)
        covered = score < limit
        if median < _MIN_MEDIAN:
            covered[:] = True
        else:
            moved = np.flatnonzero(covered)
            covered[moved] = _shifted_ncc(self._reference, patches, grid, moved) < limit
        self._clear_frames = np.where(covered, 0, self._clear_frames + 1)
        hidden = self._clear_frames < _SHOW_AFTER
        self._hidden_frames = np.where(hidden, self._hidden_frames + 1, 0)
        if median >= _MIN_MEDIAN:
            hidden &= ~self._recheck(grid, warped, patches, rec)
        return hidden.reshape(grid.rows, grid.cols)

    def _recheck(self, grid, warped, patches, rec) -> np.ndarray:
        """Cells that show their letter clearly although they differ from the reference."""
        fine = np.zeros(len(patches), bool)
        due = np.flatnonzero(
            (self._hidden_frames > 0) & (self._hidden_frames % _RECHECK_AFTER == 0)
        )
        if self.reader is None or len(due) == 0:
            return fine
        cs = grid.cell_size
        cells = []
        for i in due:
            r, c = divmod(int(i), grid.cols)
            cell = warped[r * cs:(r + 1) * cs, c * cs:(c + 1) * cs]
            cells.append(np.ascontiguousarray(inverse_transform(cell, rec.k, rec.mirrored)))
        for i, reading in zip(due, self.reader.classify_cells(cells)):
            if reading.letter == self._letters[i] and reading.confidence >= _RECHECK_CONFIDENCE:
                fine[i] = True
        self._reference[fine] = patches[fine]
        self._clear_frames[fine] = _SHOW_AFTER
        self._hidden_frames[fine] = 0
        return fine


def _letters_in_warp(rec: RecognitionResult, grid: GridResult) -> np.ndarray:
    letters = np.empty((grid.rows, grid.cols), dtype="<U1")
    letters[rec.warped_index[..., 0], rec.warped_index[..., 1]] = rec.matrix
    return letters.ravel()


def _ncc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return (a * b).sum(axis=1) / np.maximum(norm, 1e-6)


def _shifted_ncc(
    reference: np.ndarray, patches: np.ndarray, grid: GridResult, cells: np.ndarray
) -> np.ndarray:
    """Best score of each of ``cells`` over small shifts of the current view."""
    cs = int(round(np.sqrt(patches.shape[1])))
    reach = int(round(_MAX_SHIFT * cs))
    view = patches.reshape(grid.rows, grid.cols, cs, cs).swapaxes(1, 2)
    view = view.reshape(grid.rows * cs, grid.cols * cs)
    view = cv2.copyMakeBorder(view, reach, reach, reach, reach, cv2.BORDER_REPLICATE)
    best = np.empty(len(cells), np.float32)
    for n, i in enumerate(cells):
        r, c = divmod(int(i), grid.cols)
        area = view[r * cs:(r + 1) * cs + 2 * reach, c * cs:(c + 1) * cs + 2 * reach]
        template = reference[i].reshape(cs, cs)
        best[n] = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED).max()
    return best
