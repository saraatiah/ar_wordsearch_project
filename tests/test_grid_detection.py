"""Unit tests for T2 grid detection (adapted from the group tests)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.cell_map import DIRECTIONS, build_neighbor_map
from ar_wordsearch.grid.detection import GridDetector
from ar_wordsearch.grid.frame import order_corners
from ar_wordsearch.preprocessing import preprocess_image
from tests.synthetic import centers_error, make_background, render_scene

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def _detect(frame, det=None):
    prepared = preprocess_image(frame)
    det = det or GridDetector()
    return det.detect(prepared["gray_enhanced"], prepared["small_gray"]), det


@pytest.mark.parametrize("angle", [0, 20, 45, 90, 135, 180, 225, 300])
def test_order_corners_is_clockwise_for_any_rotation(angle):
    base = np.float32([[0, 0], [100, 0], [100, 80], [0, 80]]) - [50, 40]
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = (base @ R.T + [300, 200]).astype(np.float32)
    rng = np.random.default_rng(angle)
    out = order_corners(pts[rng.permutation(4)])
    x, y = out[:, 0], out[:, 1]
    assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
    assert out.sum(axis=1).argmin() == 0
    assert np.allclose(np.sort(out, axis=0), np.sort(pts, axis=0))


def test_neighbor_map():
    nb = build_neighbor_map(12, 12)
    assert len(nb[(5, 5)]) == 8 and len(nb[(0, 0)]) == 3 and len(nb[(0, 5)]) == 5
    assert (6, 6) in nb[(5, 5)] and (4, 4) in nb[(5, 5)]
    assert len(DIRECTIONS) == 8


@pytest.mark.parametrize("n", [8, 10, 12, 16])
def test_all_grid_sizes_are_counted(n):
    frame, gt = render_scene(n=n, angle=17, tilt=0.25, seed=n)
    res, _ = _detect(frame)
    assert res is not None, "grid not detected"
    assert (res.rows, res.cols) == (n, n)


@pytest.mark.parametrize("angle", [0, 45, 90, 180, 270])
def test_any_rotation_and_cell_centres_are_accurate(angle):
    frame, gt = render_scene(n=12, angle=angle, tilt=0.3, seed=angle)
    res, _ = _detect(frame)
    assert res is not None and (res.rows, res.cols) == (12, 12)
    mean_err, max_err = centers_error(res.centers, gt["centers"])
    assert max_err < 0.12 * gt["cell_px"]
    assert mean_err < 1.5


def test_robust_to_noise_blur_and_uneven_light():
    frame, gt = render_scene(n=12, angle=60, tilt=0.4, noise=10, blur=1.3,
                             light_gradient=0.3, scale=0.7, seed=3)
    res, _ = _detect(frame)
    assert res is not None and (res.rows, res.cols) == (12, 12)
    assert centers_error(res.centers, gt["centers"])[1] < 0.15 * gt["cell_px"]


def test_paper_edge_is_not_chosen_instead_of_the_grid():
    frame, gt = render_scene(n=12, angle=10, tilt=0.2, seed=1, with_title=True)
    res, _ = _detect(frame)
    assert res is not None
    area = cv2.contourArea(res.corners)
    gt_area = cv2.contourArea(gt["inner_quad"].astype(np.float32))
    assert 0.9 < area / gt_area < 1.1


def test_homography_roundtrip_and_warp_geometry():
    frame, gt = render_scene(n=10, angle=25, tilt=0.3, seed=4)
    res, _ = _detect(frame)
    assert res is not None
    cs = res.cell_size
    assert res.warped.shape == (10 * cs, 10 * cs)
    assert np.allclose(res.H @ res.H_inv, np.eye(3), atol=1e-6)
    w = res.image_to_warp(res.corners)
    assert np.allclose(
        w,
        [[-0.5, -0.5], [10 * cs - 0.5, -0.5], [10 * cs - 0.5, 10 * cs - 0.5], [-0.5, 10 * cs - 0.5]],
        atol=1e-2,
    )
    p = res.warp_to_image([[(3 + 0.5) * cs - 0.5, (7 + 0.5) * cs - 0.5]])[0]
    assert np.allclose(p, res.cell_center(7, 3), atol=1e-3)
    assert res.cell_image(2, 2).shape == (cs, cs)


def test_rejects_blank_wood_text_and_lined_table():
    rng = np.random.default_rng(0)
    assert _detect(np.full((720, 1280, 3), 240, np.uint8))[0] is None
    assert _detect(make_background(720, 1280, rng))[0] is None
    assert _detect(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))[0] is None
    txt = np.full((720, 1280, 3), 240, np.uint8)
    for i in range(18):
        cv2.putText(
            txt,
            "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG %d" % i,
            (40, 50 + i * 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (10, 10, 10),
            2,
            cv2.LINE_AA,
        )
    assert _detect(txt)[0] is None
    cv2.rectangle(txt, (30, 20), (1250, 700), (0, 0, 0), 4)
    assert _detect(txt)[0] is None
    tbl = np.full((720, 1280, 3), 240, np.uint8)
    for i in range(11):
        cv2.line(tbl, (200, 100 + i * 50), (1000, 100 + i * 50), (0, 0, 0), 2)
        cv2.line(tbl, (200 + i * 80, 100), (200 + i * 80, 600), (0, 0, 0), 2)
    assert _detect(tbl)[0] is None


@pytest.mark.parametrize("n", [8, 10, 14, 15, 16])
def test_rejects_an_empty_table_of_any_size(n):
    page = np.full((720, 1280, 3), 240, np.uint8)
    step = 600 // n
    end = n * step
    for i in range(n + 1):
        cv2.line(page, (300, 60 + i * step), (300 + end, 60 + i * step), (0, 0, 0), 1)
        cv2.line(page, (300 + i * step, 60), (300 + i * step, 60 + end), (0, 0, 0), 1)
    assert _detect(page)[0] is None


def test_t1_t2_on_printed_sample():
    path = SAMPLES / "example_1.png"
    image = cv2.imread(str(path))
    assert image is not None
    res, det = _detect(image)
    assert res is not None, det.last_reject_reason
    assert MIN_GRID_RANGE(res.rows) and MIN_GRID_RANGE(res.cols)
    assert res.H_inv.shape == (3, 3)
    assert len(res.neighbors[(0, 0)]) == 3


def MIN_GRID_RANGE(n: int) -> bool:
    return 8 <= n <= 16
