"""T2 on bent paper and damaged frames, and T4 tracking of bent paper."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.curvature import warp_bent
from ar_wordsearch.grid.detection import GridDetector, refit_bend
from ar_wordsearch.grid.letter_lattice import find_lattice
from ar_wordsearch.preprocessing import preprocess_image
from ar_wordsearch.recognition.letter_reader import LetterReader
from ar_wordsearch.tracking import Tracker, TrackingState
from tests.synthetic import centers_error, render_scene

SNAPSHOTS = Path(__file__).resolve().parent.parent / "snapshots"
PUZZLE = [
    "ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
    "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC",
]


def _detect(frame):
    prepared = preprocess_image(frame)
    return GridDetector().detect(prepared["gray_enhanced"], prepared["small_gray"])


@lru_cache(maxsize=1)
def _reader():
    return LetterReader()


def _bend_down(frame, centers, sag_px):
    """Push the image down by a parabola that peaks at the grid's middle."""
    h, w = frame.shape[:2]
    middle = float(centers[..., 0].mean())
    half = float(np.ptp(centers[..., 0])) / 2

    def sag(x):
        return sag_px * (1 - ((x - middle) / half) ** 2)

    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    bent = cv2.remap(frame, xs, (ys - sag(xs)).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    moved = centers.copy()
    moved[..., 1] += sag(centers[..., 0])
    return bent, moved


# --- detection ---


@pytest.mark.parametrize("n", [8, 10, 12, 16])
@pytest.mark.parametrize("sag_cells", [0.4, 0.8])
def test_bent_paper_centres_are_accurate(n, sag_cells):
    frame, truth = render_scene(n=n, seed=n, scale=0.9)
    frame, centers = _bend_down(frame, truth["centers"], sag_cells * truth["cell_px"])
    grid = _detect(frame)
    assert grid is not None and (grid.rows, grid.cols) == (n, n)
    assert grid.bend is not None
    assert centers_error(grid.centers, centers)[1] < 0.15 * truth["cell_px"]


def test_flat_paper_has_no_bend():
    grid = _detect(render_scene(n=12, angle=20, tilt=0.3, seed=2)[0])
    assert grid.bend is None


@pytest.mark.parametrize("side", [0, 1, 2, 3])
def test_finger_across_the_frame(side):
    frame, truth = render_scene(n=10, seed=5, scale=0.9)
    quad = truth["inner_quad"]
    a, b = quad[side], quad[(side + 1) % 4]
    edge = (a + b) / 2
    outward = (edge - quad.mean(axis=0)) / np.linalg.norm(edge - quad.mean(axis=0))
    tip = edge + outward * 0.35 * truth["cell_px"]
    cv2.line(frame, np.int32(tip).tolist(), np.int32(tip + outward * 400).tolist(), (110, 140, 190), 34)
    grid = _detect(frame)
    assert grid is not None and (grid.rows, grid.cols) == (10, 10)
    assert centers_error(grid.centers, truth["centers"])[1] < 0.15 * truth["cell_px"]


def test_letters_without_a_frame_are_not_a_grid():
    page = np.full((720, 1280, 3), 240, np.uint8)
    rng = np.random.default_rng(1)
    for r in range(10):
        for c in range(10):
            cv2.putText(page, chr(65 + rng.integers(26)), (400 + 45 * c, 130 + 45 * r),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (20, 20, 20), 2, cv2.LINE_AA)
    assert _detect(page) is None


def test_lattice_needs_enough_letters():
    assert find_lattice(np.zeros((0, 3))) is None
    scattered = np.random.default_rng(0).uniform(10, 700, (300, 3))
    scattered[:, 2] = 12
    assert find_lattice(scattered) is None


@pytest.mark.parametrize("path", sorted(SNAPSHOTS.glob("snapshot_*.jpg")), ids=lambda p: p.stem[-6:])
def test_real_snapshots_are_read(path):
    grid = _detect(cv2.imread(str(path)))
    assert grid is not None and (grid.rows, grid.cols) == (10, 10)
    letters = _reader().read_grid(grid, ["CAMERA", "PIXEL", "KERNEL", "CORNER"]).matrix
    assert (letters == np.array([list(row) for row in PUZZLE])).mean() >= 0.85


# --- geometry contract ---


def test_warp_bent_with_zero_bend_equals_plain_warp():
    grid = _detect(render_scene(n=8, tilt=0.3, seed=2)[0])
    gray = preprocess_image(render_scene(n=8, tilt=0.3, seed=2)[0])["gray_enhanced"]
    plain = cv2.warpPerspective(gray, grid.H, grid.warped.shape[::-1], flags=cv2.INTER_CUBIC)
    zero = warp_bent(gray, grid.H_inv, np.zeros((10, 2)), 8, 8, grid.cell_size)
    assert np.abs(plain.astype(int) - zero).mean() < 1.0


def test_point_mapping_follows_the_bend_both_ways():
    frame, truth = render_scene(n=10, seed=3)
    grid = _detect(_bend_down(frame, truth["centers"], 0.7 * truth["cell_px"])[0])
    cs = grid.cell_size
    p = [[(3 + 0.5) * cs - 0.5, (7 + 0.5) * cs - 0.5]]
    assert np.allclose(grid.warp_to_image(p)[0], grid.cell_center(7, 3), atol=1e-2)
    assert np.allclose(grid.image_to_warp(grid.warp_to_image(p)), p, atol=0.1)


# --- T4 keeps the bend ---


def test_bent_paper_is_tracked_with_its_bend():
    frame, truth = render_scene(n=10, seed=3, scale=0.8)
    frame, centers = _bend_down(frame, truth["centers"], 0.7 * truth["cell_px"])
    middle = tuple(float(v) for v in centers.reshape(-1, 2).mean(axis=0))
    tracker = Tracker(GridDetector(), _reader())
    for i in range(25):
        k = max(0, i - 5)
        m = cv2.getRotationMatrix2D(middle, 1.5 * k, 1 - 0.01 * k)
        m[:, 2] += (3 * k, -k)
        view = cv2.warpAffine(frame, m, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
        prepared = preprocess_image(view)
        result = tracker.update(prepared["gray_enhanced"], prepared["small_gray"], True)
        if i >= 5:
            assert result.state is TrackingState.TRACK, result.reason
            assert result.grid.bend is not None
            now = cv2.transform(centers.reshape(1, -1, 2).astype(np.float64), m).reshape(10, 10, 2)
            assert centers_error(result.grid.centers, now)[1] < 0.15 * truth["cell_px"]


def test_tracking_follows_a_changing_bend():
    frame, truth = render_scene(n=10, seed=3, scale=0.8)
    tracker = Tracker(GridDetector(), _reader())
    for i in range(35):
        sag = 0.8 * truth["cell_px"] * np.clip((i - 5) / 20, 0, 1)
        view, centers = _bend_down(frame, truth["centers"], sag)
        prepared = preprocess_image(view)
        result = tracker.update(prepared["gray_enhanced"], prepared["small_gray"], True)
        if i >= 5:
            assert result.state is TrackingState.TRACK, result.reason
            assert centers_error(result.grid.centers, centers)[1] < 0.2 * truth["cell_px"]


def test_bend_is_kept_when_the_letters_are_in_place_or_covered():
    frame, truth = render_scene(n=10, seed=3, scale=0.8)
    gray = preprocess_image(frame)["gray_enhanced"]
    grid = _detect(frame)
    assert refit_bend(grid, gray) is grid
    bent, centers = _bend_down(frame, truth["centers"], 0.4 * truth["cell_px"])
    assert refit_bend(grid, preprocess_image(bent)["gray_enhanced"]).bend is not None
    a, b = np.int32(centers[0, 0]) - 20, np.int32(centers[9, 2]) + 20
    cv2.rectangle(bent, a.tolist(), b.tolist(), (110, 140, 190), -1)
    assert refit_bend(grid, preprocess_image(bent)["gray_enhanced"]) is grid


def test_hand_over_flat_paper_does_not_bend_it():
    frame, truth = render_scene(n=12, seed=0, scale=0.8)
    grid = _detect(frame)
    tl, tr, br, bl = truth["inner_quad"]
    rng = np.random.default_rng(0)
    for cover in np.linspace(0.02, 0.14, 13):
        area = np.array([tl, tl + cover * (tr - tl), bl + cover * (br - bl), bl])
        mask = cv2.fillConvexPoly(np.zeros(frame.shape[:2], np.uint8), np.int32(area), 255) > 0
        skin = cv2.GaussianBlur(rng.normal(0, 1, frame.shape), (0, 0), 3) * 280 + (110, 140, 190)
        view = frame.copy()
        view[mask] = np.clip(skin, 0, 255).astype(np.uint8)[mask]
        assert refit_bend(grid, preprocess_image(view)["gray_enhanced"]) is grid, cover
