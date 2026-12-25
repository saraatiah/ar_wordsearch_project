"""Task 0 tracking interfaces: models, cyclic corner alignment, grid rebuild, orientation lock."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.cell_map import build_neighbor_map
from ar_wordsearch.grid.detection import GridDetector, GridResult
from ar_wordsearch.grid.perspective import destination_rect
from ar_wordsearch.preprocessing import preprocess_image
from ar_wordsearch.recognition.letter_reader import LetterReader
from ar_wordsearch.search.word_search import search_words
from ar_wordsearch.tracking import (
    MotionResult,
    TrackedPoints,
    TrackingState,
    TrackingStats,
    ValidationDecision,
    ValidationResult,
    VoteSnapshot,
    align_corners,
    rebuild_grid_from_corners,
)
from tests.synthetic import render_scene

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def _signed_area(quad: np.ndarray) -> float:
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _detect(frame, det=None):
    prepared = preprocess_image(frame)
    det = det or GridDetector()
    return det.detect(prepared["gray_enhanced"], prepared["small_gray"]), prepared


def _stub_grid(rows=8, cols=8, cell_size=64) -> GridResult:
    cs = cell_size
    corners = np.float32([[20, 20], [220, 25], [215, 215], [18, 210]])
    identity = np.eye(3, dtype=np.float64)
    return GridResult(
        rows=rows,
        cols=cols,
        corners=corners,
        outer_corners=corners + np.float32([[-8, -8], [8, -8], [8, 8], [-8, 8]]),
        H=identity,
        H_inv=identity.copy(),
        cell_size=cs,
        warped=np.zeros((rows * cs, cols * cs), np.uint8),
        centers=np.zeros((rows, cols, 2), np.float32),
        neighbors=build_neighbor_map(rows, cols),
        confidence=0.5,
        coverage=0.9,
    )


class FakeGrid:
    def __init__(self, warped, cs=64):
        self.warped, self.cell_size = warped, cs
        self.rows, self.cols = warped.shape[0] // cs, warped.shape[1] // cs

    def cell_image(self, r, c, margin=0.0):
        cs = self.cell_size
        return self.warped[r * cs:(r + 1) * cs, c * cs:(c + 1) * cs]


def _word_tiles():
    words = ["CAMERA", "PIXEL", "KERNEL", "FILTER"]
    rows, cols = 6, 8
    grid_letters = np.full((rows, cols), "X")
    for i, w in enumerate(words):
        for k, ch in enumerate(w):
            grid_letters[i, k] = ch
    cs = 64
    tiles = np.vstack([
        np.hstack([_neat_cell(grid_letters[r, c], cs) for c in range(cols)])
        for r in range(rows)
    ])
    return words, FakeGrid(np.ascontiguousarray(np.rot90(tiles, 1)))


def _neat_cell(ch: str, cs: int = 64) -> np.ndarray:
    img = np.full((cs, cs), 255, np.uint8)
    scale = cs / 42.0
    (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(img, ch, ((cs - tw) // 2, (cs + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, 2, cv2.LINE_AA)
    return img


def test_public_types_export_and_defaults():
    assert list(TrackingState) == [
        TrackingState.SEARCH,
        TrackingState.LOCK,
        TrackingState.READ,
        TrackingState.TRACK,
        TrackingState.LOST,
    ]
    assert TrackingState.TRACK.value == "TRACK"
    points = TrackedPoints()
    assert points.prev.shape == (0, 2)
    motion = MotionResult()
    assert motion.grid is None and motion.H_delta.shape == (3, 3)
    assert ValidationResult().decision is ValidationDecision.FAIL
    snap = VoteSnapshot()
    assert snap.n_frames == 0 and snap.changed is False
    stats = TrackingStats()
    assert stats.n_frames == 0 and stats.of_ms == 0.0


@pytest.mark.parametrize("shift", [0, 1, 2, 3])
def test_align_corners_recovers_cyclic_shift(shift):
    previous = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
    detected = np.roll(previous, -shift, axis=0) + 0.3
    aligned = align_corners(previous, detected)
    assert np.allclose(aligned, previous + 0.3, atol=1e-5)
    assert _signed_area(aligned) > 0


def test_align_corners_identity_and_does_not_reverse_winding():
    previous = np.float32([[0, 0], [100, 0], [100, 80], [0, 80]])
    assert np.allclose(align_corners(previous, previous), previous)
    reversed_winding = previous[[0, 3, 2, 1]]
    aligned = align_corners(previous, reversed_winding)
    assert np.sign(_signed_area(aligned)) == np.sign(_signed_area(reversed_winding))
    assert np.sign(_signed_area(aligned)) != np.sign(_signed_area(previous))
    rolled = [np.roll(reversed_winding, -k, axis=0) for k in range(4)]
    assert any(np.allclose(aligned, cand) for cand in rolled)


@pytest.mark.parametrize(
    "bad",
    [
        np.float32([[0, 0], [1, 0], [1, 1]]),
        np.full((4, 2), np.nan, np.float32),
        np.full((4, 2), np.inf, np.float32),
        np.zeros((4, 3), np.float32),
        np.zeros((2, 2), np.float32),
    ],
)
def test_align_corners_rejects_invalid_inputs(bad):
    previous = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
    with pytest.raises(ValueError):
        align_corners(previous, bad)
    with pytest.raises(ValueError):
        align_corners(bad, previous)


def test_rebuild_preserves_rows_cols_cell_size_neighbors():
    frame, _ = render_scene(n=10, angle=25, tilt=0.3, seed=4)
    res, prepared = _detect(frame)
    assert res is not None
    rebuilt = rebuild_grid_from_corners(prepared["gray_enhanced"], res.corners, res)
    assert rebuilt is not None
    assert (rebuilt.rows, rebuilt.cols, rebuilt.cell_size) == (res.rows, res.cols, res.cell_size)
    assert rebuilt.neighbors == res.neighbors
    assert rebuilt.neighbors is res.neighbors
    assert rebuilt.confidence == res.confidence
    assert rebuilt.coverage == res.coverage
    assert np.allclose(rebuilt.corners, res.corners)


def test_rebuild_homography_inverse_and_cell_centers():
    frame, _ = render_scene(n=10, angle=25, tilt=0.3, seed=4)
    res, prepared = _detect(frame)
    assert res is not None
    rebuilt = rebuild_grid_from_corners(prepared["gray_enhanced"], res.corners, res)
    assert rebuilt is not None
    cs = rebuilt.cell_size
    assert np.allclose(rebuilt.H @ rebuilt.H_inv, np.eye(3), atol=1e-6)
    dest = destination_rect(rebuilt.cols * cs, rebuilt.rows * cs)
    assert np.allclose(rebuilt.image_to_warp(rebuilt.corners), dest, atol=1e-2)
    p = rebuilt.warp_to_image([[(3 + 0.5) * cs - 0.5, (7 + 0.5) * cs - 0.5]])[0]
    assert np.allclose(p, rebuilt.cell_center(7, 3), atol=1e-3)
    assert np.allclose(rebuilt.centers, res.centers, atol=1e-2)
    assert rebuilt.cell_image(2, 2).shape == (cs, cs)


def test_rebuild_from_aligned_cyclic_shift():
    frame, _ = render_scene(n=10, angle=17, tilt=0.2, seed=5)
    res, prepared = _detect(frame)
    assert res is not None
    shifted = np.roll(res.corners, -2, axis=0)
    aligned = align_corners(res.corners, shifted)
    rebuilt = rebuild_grid_from_corners(prepared["gray_enhanced"], aligned, res)
    assert rebuilt is not None
    assert (rebuilt.rows, rebuilt.cols) == (res.rows, res.cols)
    assert np.allclose(rebuilt.centers, res.centers, atol=1e-2)


def test_rebuild_does_not_call_detect(monkeypatch):
    frame, _ = render_scene(n=10, angle=10, tilt=0.15, seed=6)
    res, prepared = _detect(frame)
    assert res is not None

    def boom(*_args, **_kwargs):
        raise AssertionError("GridDetector.detect() must not be called")

    monkeypatch.setattr(GridDetector, "detect", boom)
    rebuilt = rebuild_grid_from_corners(prepared["gray_enhanced"], res.corners, res)
    assert rebuilt is not None
    assert rebuilt.rows == res.rows


@pytest.mark.parametrize(
    "corners",
    [
        np.float32([[0, 0], [10, 0], [20, 0], [30, 0]]),
        np.float32([[0, 0], [100, 100], [100, 0], [0, 100]]),
        np.float32([[0, 0], [0.05, 0], [0.05, 0.05], [0, 0.05]]),
        np.full((4, 2), np.nan, np.float32),
    ],
)
def test_rebuild_rejects_degenerate_quadrilaterals(corners):
    gray = np.full((240, 240), 180, np.uint8)
    previous = _stub_grid()
    assert rebuild_grid_from_corners(gray, corners, previous) is None


def test_rebuild_example_1_roundtrip():
    path = SAMPLES / "example_1.png"
    image = cv2.imread(str(path))
    if image is None:
        pytest.skip("example_1.png not available")
    res, prepared = _detect(image)
    assert res is not None
    rebuilt = rebuild_grid_from_corners(prepared["gray_enhanced"], res.corners, res)
    assert rebuilt is not None
    assert (rebuilt.rows, rebuilt.cols, rebuilt.cell_size) == (res.rows, res.cols, res.cell_size)
    assert np.allclose(rebuilt.H @ rebuilt.H_inv, np.eye(3), atol=1e-6)
    mean_err = float(np.linalg.norm(rebuilt.centers - res.centers, axis=2).mean())
    assert mean_err < 1.0


def test_read_grid_orientation_none_matches_default():
    words, grid = _word_tiles()
    reader = LetterReader(ttf_fonts=(), use_features=True)
    rec_default = reader.read_grid(grid, words)
    rec_none = reader.read_grid(grid, words, orientation=None)
    assert rec_default.rotation_deg == 90
    assert rec_none.rotation_deg == rec_default.rotation_deg
    assert rec_none.mirrored == rec_default.mirrored
    assert rec_none.letters == rec_default.letters
    assert rec_none.orientation_info == rec_default.orientation_info
    assert rec_none.k == rec_default.k


def test_read_grid_orientation_lock():
    words, grid = _word_tiles()
    reader = LetterReader(ttf_fonts=(), use_features=True)
    rec_search = reader.read_grid(grid, words)
    rec_lock = reader.read_grid(grid, words, orientation=(rec_search.k, rec_search.mirrored))
    assert rec_lock.rotation_deg == rec_search.rotation_deg
    assert rec_lock.mirrored == rec_search.mirrored
    assert rec_lock.letters == rec_search.letters
    assert rec_lock.k == rec_search.k
    found = sum(1 for x in search_words(words, rec_lock) if x.found)
    assert found >= 3
    rec_wrong = reader.read_grid(grid, words, orientation=(0, False))
    assert rec_wrong.rotation_deg == 0
    assert rec_wrong.mirrored is False
    assert all(item["rotation_deg"] == 0 for item in rec_wrong.orientation_info)
    assert rec_wrong.letters != rec_search.letters
