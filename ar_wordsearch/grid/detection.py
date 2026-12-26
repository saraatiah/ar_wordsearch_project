"""T2 orchestration: pick the periodic grid frame, warp it, build the cell map."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ar_wordsearch.grid.cell_map import build_neighbor_map, cell_map_records
from ar_wordsearch.grid.curvature import (
    bend_offsets,
    bend_points,
    fit_bend,
    unbend_points,
    warp_bent,
)
from ar_wordsearch.grid.equal_spacing import (
    MAX_GRID,
    MIN_GRID,
    estimate_count,
    lattice_extents,
    trim_spread,
)
from ar_wordsearch.grid.frame import find_quad_candidates, inner_letter_bounds, order_corners, side_lengths
from ar_wordsearch.grid.letter_lattice import Lattice, find_lattice, find_letters
from ar_wordsearch.grid.line_detection import binarize_ink
from ar_wordsearch.grid.perspective import invert_homography, refine_corners, warp_quad


# Letters this close to the flat pose (in cells) need no bend correction.
_FLAT_OFFSET = 0.12
# A real sheet bends smoothly: what the bend leaves unexplained must be small.
_MAX_BEND_RMS = 0.06
_BEND_OUTLIER = 0.2
# A tracked bend is measured again only from nearly all letters, because under a
# hand it would be a guess. Measured: bending paper shows at least 99% of them,
# and a hand that caused a wrong bend left at most 96%. A quick bend can move
# some letters out of reach, but then many others have moved too (17%, against
# at most 4% with a hand), and fewer letters are enough.
_REBEND_LETTERS = 0.97
_MIN_REBEND_LETTERS = 0.85
_REBEND_MOVED = 0.10
# A letter belongs to a cell when it is this close to the expected centre.
_REBEND_REACH = 0.45
# Letters are searched this far around a detected frame, relative to its size.
_SEARCH_GROWTH = 1.25
# Cells of a framed grid that must hold a separate letter. Measured: at least 78%
# in real grids, even under a hand or motion blur, and none in an empty table.
_MIN_LETTER_CELLS = 0.4


@dataclass
class GridResult:
    rows: int
    cols: int
    corners: np.ndarray
    outer_corners: np.ndarray
    H: np.ndarray
    H_inv: np.ndarray
    cell_size: int
    warped: np.ndarray
    centers: np.ndarray
    neighbors: Dict[Tuple[int, int], List[Tuple[int, int]]]
    confidence: float
    coverage: float
    timings: dict = field(default_factory=dict)
    # Offset of bent paper from the homography, see ``grid.curvature``.
    bend: Optional[np.ndarray] = None

    def cell_center(self, r: int, c: int) -> np.ndarray:
        return self.centers[r, c]

    def cell_image(self, r: int, c: int, margin: float = 0.0) -> np.ndarray:
        cs, m = self.cell_size, int(round(margin * self.cell_size))
        return self.warped[r * cs + m:(r + 1) * cs - m, c * cs + m:(c + 1) * cs - m]

    def warp_to_image(self, pts) -> np.ndarray:
        p = bend_points(pts, self.bend, self.rows, self.cols, self.cell_size)
        p = np.asarray(p, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.H_inv).reshape(-1, 2)

    def image_to_warp(self, pts) -> np.ndarray:
        p = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        p = cv2.perspectiveTransform(p, self.H).reshape(-1, 2)
        p = unbend_points(p, self.bend, self.rows, self.cols, self.cell_size)
        return np.asarray(p, np.float32)

    def warp_gray(self, gray: np.ndarray) -> np.ndarray:
        if self.bend is not None:
            return warp_bent(gray, self.H_inv, self.bend, self.rows, self.cols, self.cell_size)
        height, width = self.warped.shape
        return cv2.warpPerspective(gray, self.H, (width, height), flags=cv2.INTER_CUBIC)


def _analyze_quad(
    gray: np.ndarray,
    quad: np.ndarray,
    cap: int = 640,
    assume_square: bool = True,
) -> Optional[dict]:
    top, right, bottom, left = side_lengths(quad)
    width = int(np.clip(max(top, bottom), 200, cap))
    height = int(np.clip(max(left, right), 200, cap))
    warp, homography = warp_quad(gray, quad, width, height)
    binary = binarize_ink(warp)
    x0, x1, y0, y1, trims = inner_letter_bounds(binary)
    if x1 - x0 < 0.5 * width or y1 - y0 < 0.5 * height:
        return None
    inner = binary[y0:y1, x0:x1]
    ink = float(inner.mean() / 255.0)
    if not (0.03 <= ink <= 0.5):
        return None
    n_cols, score_c, margin_c = estimate_count(inner.mean(axis=0))
    n_rows, score_r, margin_r = estimate_count(inner.mean(axis=1))
    if n_cols == 0 or n_rows == 0:
        return None
    if assume_square:
        if abs(n_cols - n_rows) >= 2:
            return None
        if n_cols != n_rows:
            n = n_cols if score_c >= score_r else n_rows
            n_cols = n_rows = n
    score = min(score_c, score_r)
    return dict(
        score=score,
        rows=n_rows,
        cols=n_cols,
        bounds=(x0, x1, y0, y1),
        trims=trims,
        H=homography,
        size=(width, height),
        ink=ink,
        margin=min(margin_c, margin_r),
    )


def cell_centers(
    h_inv: np.ndarray, rows: int, cols: int, cell_size: int, bend: Optional[np.ndarray] = None
) -> np.ndarray:
    """(rows, cols, 2) cell centres in the original image."""
    gx = (np.arange(cols) + 0.5) * cell_size - 0.5
    gy = (np.arange(rows) + 0.5) * cell_size - 0.5
    pts = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
    pts = bend_points(pts, bend, rows, cols, cell_size).reshape(-1, 1, 2).astype(np.float32)
    return cv2.perspectiveTransform(pts, h_inv).reshape(rows, cols, 2)


def _cell_quality(binary: np.ndarray, rows: int, cols: int, cs: int) -> Tuple[float, float]:
    """Fraction of cells with ink in the middle only, and median ink at the rim."""
    m0, m1 = int(0.20 * cs), int(0.80 * cs)
    ring = max(2, int(0.08 * cs))
    cells4 = (binary > 0).reshape(rows, cs, cols, cs)
    center = cells4[:, m0:m1, :, m0:m1].mean(axis=(1, 3))
    inner_mask = np.zeros((cs, cs), bool)
    inner_mask[ring:cs - ring, ring:cs - ring] = True
    ring_ink = (cells4 & ~inner_mask[None, :, None, :]).sum(axis=(1, 3)) / float((~inner_mask).sum())
    good = (center > 0.03) & (ring_ink < 0.20)
    return float(good.mean()), float(np.median(ring_ink))


def _in_cells(points: np.ndarray, homography: np.ndarray, cell_size: int) -> np.ndarray:
    warped = cv2.perspectiveTransform(np.float64(points)[None], homography)[0]
    return (warped + 0.5) / cell_size


def _max_offset(grid: GridResult, lattice: Lattice) -> float:
    """Largest distance in cells between a letter and its cell centre."""
    found = _in_cells(lattice.points, grid.H, grid.cell_size)
    return float(np.linalg.norm(found - lattice.cells - 0.5, axis=1).max())


def _letter_share(grid: GridResult, letters: np.ndarray) -> float:
    """Share of the cells that hold a separate letter. Table lines are not letters."""
    if len(letters) == 0:
        return 0.0
    cells = np.floor(_in_cells(letters[:, :2], grid.H, grid.cell_size))
    inside = ((cells >= 0) & (cells < (grid.cols, grid.rows))).all(axis=1)
    return len(np.unique(cells[inside], axis=0)) / (grid.rows * grid.cols)


def _has_frame(gray: np.ndarray, grid: GridResult) -> bool:
    """True when a printed line runs along at least three sides of the letters."""
    n = 60
    cs, width, height = grid.cell_size, grid.cols * grid.cell_size, grid.rows * grid.cell_size
    along = np.linspace(0.05, 0.95, n)
    away = np.linspace(0.0, 1.0, 24) * cs
    s, d = [a.ravel() for a in np.meshgrid(along, away, indexing="ij")]
    ink = binarize_ink(gray)
    n_sides = 0
    for side in (
        np.stack([s * width, -d], axis=1),
        np.stack([s * width, height + d], axis=1),
        np.stack([-d, s * height], axis=1),
        np.stack([width + d, s * height], axis=1),
    ):
        x, y = np.round(grid.warp_to_image(side)).astype(int).T
        inside = (x >= 0) & (y >= 0) & (x < gray.shape[1]) & (y < gray.shape[0])
        hit = np.zeros(len(side), bool)
        hit[inside] = ink[y[inside], x[inside]] > 0
        n_sides += hit.reshape(n, -1).any(axis=1).mean() >= 0.8
    return n_sides >= 3


class GridDetector:
    def __init__(
        self,
        cell_size: int = 64,
        max_candidates: int = 8,
        refine_top: int = 3,
        min_confidence: float = 0.12,
        min_coverage: float = 0.60,
        assume_square: bool = True,
    ):
        self.cell_size = cell_size
        self.max_candidates = max_candidates
        self.refine_top = refine_top
        self.min_confidence = min_confidence
        self.min_coverage = min_coverage
        self.assume_square = assume_square
        self.last_reject_reason = ""
        self.last_info: dict = {}

    def detect(self, gray: np.ndarray, small_gray: Optional[np.ndarray] = None) -> Optional[GridResult]:
        t_start = time.perf_counter()
        self.last_info = {}
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape

        if small_gray is None:
            scale = min(1.0, 640.0 / max(width, height))
            small_gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        framed = self._detect_by_frame(gray, small_gray)
        best = self._check_by_letters(gray, framed)
        if best is None:
            return self._reject(self.last_reject_reason, t_start)
        best.timings["total_ms"] = (time.perf_counter() - t_start) * 1000
        self.last_reject_reason = ""
        return best

    def _detect_by_frame(self, gray: np.ndarray, small_gray: np.ndarray) -> Optional[GridResult]:
        """Best quadrilateral with a periodic inside. Assumes flat paper."""
        height, width = gray.shape
        sx = width / small_gray.shape[1]
        sy = height / small_gray.shape[0]
        quads = find_quad_candidates(small_gray, self.max_candidates)
        self.last_info["n_candidates"] = len(quads)
        if not quads:
            self.last_reject_reason = "no_quadrilateral_candidates"
            return None

        coarse = []
        for quad in quads:
            full = order_corners((quad + 0.5) * np.float32([sx, sy]) - 0.5)
            analysis = _analyze_quad(gray, full, cap=400, assume_square=self.assume_square)
            if analysis is not None and analysis["score"] > 0.5 * self.min_confidence:
                coarse.append((analysis["score"], full))
        self.last_info["n_periodic"] = len(coarse)
        if not coarse:
            self.last_reject_reason = "no_periodic_candidate"
            return None
        coarse.sort(key=lambda item: -item[0])

        best: Optional[GridResult] = None
        for _, full in coarse[: self.refine_top]:
            result = self._full_eval(gray, full)
            if result is not None and (best is None or result.confidence > best.confidence):
                best = result
        if best is None:
            self.last_reject_reason = "validation_failed"
        return best

    def _check_by_letters(
        self, gray: np.ndarray, framed: Optional[GridResult]
    ) -> Optional[GridResult]:
        """Confirm or replace the frame result using the letters themselves.

        The flat result is kept whenever the letters agree with it. They take
        over when the paper is bent, when the frame gave the wrong size, or when
        no frame was found because something touches or hides part of it.
        """
        region = None
        if framed is not None:
            middle = framed.outer_corners.mean(axis=0)
            region = middle + _SEARCH_GROWTH * (framed.outer_corners - middle)
        letters = find_letters(gray, region)
        lattice = find_lattice(letters, self.assume_square)
        if lattice is None:
            if framed is not None and _letter_share(framed, letters) < _MIN_LETTER_CELLS:
                self.last_reject_reason = "no_letters_in_cells"
                return None
            return framed
        if framed is not None:
            size, framed_size = lattice.rows * lattice.cols, framed.rows * framed.cols
            if size < framed_size:
                return framed  # Letters are hidden, the frame is not.
            if size == framed_size and _max_offset(framed, lattice) <= _FLAT_OFFSET:
                return framed
        result = self._from_lattice(gray, lattice)
        if result is None or (framed is None and not _has_frame(gray, result)):
            return framed
        return result

    def _from_lattice(self, gray: np.ndarray, lattice: Lattice) -> Optional[GridResult]:
        rows, cols, cs = lattice.rows, lattice.cols, self.cell_size
        warped, homography = warp_quad(gray, lattice.corners, cols * cs, rows * cs, cv2.INTER_CUBIC)
        h_inv = invert_homography(homography)
        cells = lattice.cells + 0.5
        offsets = _in_cells(lattice.points, homography, cs) - cells
        bend = None
        if np.linalg.norm(offsets, axis=1).max() > _FLAT_OFFSET:
            left = offsets - bend_offsets(fit_bend(cells, offsets, rows, cols), cells, rows, cols)
            keep = np.linalg.norm(left, axis=1) < _BEND_OUTLIER
            if keep.mean() < 0.9:
                return None
            bend = fit_bend(cells[keep], offsets[keep], rows, cols)
            offsets = (offsets - bend_offsets(bend, cells, rows, cols))[keep]
            warped = warp_bent(gray, h_inv, bend, rows, cols, cs)
        if np.sqrt((offsets**2).sum(axis=1).mean()) > _MAX_BEND_RMS:
            return None

        binary = binarize_ink(warped)
        n_cols, score_c, _ = estimate_count(binary.mean(axis=0))
        n_rows, score_r, _ = estimate_count(binary.mean(axis=1))
        if (n_rows, n_cols) != (rows, cols) or min(score_c, score_r) < self.min_confidence:
            return None
        coverage, _ = _cell_quality(binary, rows, cols, cs)
        margin = 0.3 * cs
        outer = np.float32([[
            [-margin, -margin],
            [cols * cs + margin, -margin],
            [cols * cs + margin, rows * cs + margin],
            [-margin, rows * cs + margin],
        ]])
        return GridResult(
            rows=rows,
            cols=cols,
            corners=lattice.corners,
            outer_corners=cv2.perspectiveTransform(outer, h_inv)[0],
            H=homography,
            H_inv=h_inv,
            cell_size=cs,
            warped=warped,
            centers=cell_centers(h_inv, rows, cols, cs, bend),
            neighbors=build_neighbor_map(rows, cols),
            confidence=float(min(score_c, score_r)),
            coverage=coverage,
            bend=bend,
        )

    def _reject(self, reason: str, t_start: float):
        self.last_reject_reason = reason
        self.last_info["reject"] = reason
        self.last_info["total_ms"] = (time.perf_counter() - t_start) * 1000
        return None

    def _full_eval(self, gray: np.ndarray, quad: np.ndarray) -> Optional[GridResult]:
        outer = order_corners(refine_corners(gray, quad, radius=5.0))
        analysis = _analyze_quad(gray, outer, cap=640, assume_square=self.assume_square)
        analysis_raw = _analyze_quad(gray, quad, cap=640, assume_square=self.assume_square)
        if analysis_raw is not None and (
            analysis is None
            or (analysis["rows"], analysis["cols"]) != (analysis_raw["rows"], analysis_raw["cols"])
            or trim_spread(analysis["trims"]) > trim_spread(analysis_raw["trims"]) + 6
        ):
            outer, analysis = np.asarray(quad, np.float32), analysis_raw
        if analysis is None or analysis["score"] < self.min_confidence:
            return None
        rows, cols = analysis["rows"], analysis["cols"]
        if not (MIN_GRID <= rows <= MAX_GRID and MIN_GRID <= cols <= MAX_GRID):
            return None

        x0, x1, y0, y1 = analysis["bounds"]
        inner_w = np.float32([
            [x0 - 0.5, y0 - 0.5],
            [x1 - 0.5, y0 - 0.5],
            [x1 - 0.5, y1 - 0.5],
            [x0 - 0.5, y1 - 0.5],
        ])
        h0_inv = invert_homography(analysis["H"])
        inner = cv2.perspectiveTransform(inner_w[None], h0_inv)[0]
        top, right, bottom, left = analysis["trims"]
        has_frame = (top > 0, right > 0, bottom > 0, left > 0)
        if any(has_frame):
            inner = refine_corners(gray, inner, radius=3.0, sides=has_frame)

        cs = self.cell_size
        dest_w, dest_h = cols * cs, rows * cs
        warped, homography = warp_quad(gray, inner, dest_w, dest_h, cv2.INTER_LINEAR)
        for _ in range(2):
            ext = lattice_extents(binarize_ink(warped), rows, cols, cs)
            if ext is None:
                break
            xl, xr, yt, yb = ext
            shift = max(abs(xl + 0.5), abs(xr - (dest_w - 0.5)), abs(yt + 0.5), abs(yb - (dest_h - 0.5)))
            if shift > 0.35 * cs:
                break
            new_w = np.float32([[xl, yt], [xr, yt], [xr, yb], [xl, yb]])
            inner = cv2.perspectiveTransform(new_w[None], invert_homography(homography))[0]
            warped, homography = warp_quad(gray, inner, dest_w, dest_h, cv2.INTER_LINEAR)
            if shift < 0.3:
                break
        warped, homography = warp_quad(gray, inner, dest_w, dest_h, cv2.INTER_CUBIC)

        coverage, ring_ink = _cell_quality(binarize_ink(warped), rows, cols, cs)
        if coverage < self.min_coverage or ring_ink > 0.125:
            return None

        h_inv = invert_homography(homography)
        centers = cell_centers(h_inv, rows, cols, cs)

        return GridResult(
            rows=rows,
            cols=cols,
            corners=inner.astype(np.float32),
            outer_corners=outer,
            H=homography,
            H_inv=h_inv,
            cell_size=cs,
            warped=warped,
            centers=centers,
            neighbors=build_neighbor_map(rows, cols),
            confidence=float(analysis["score"]),
            coverage=coverage,
        )


def refit_bend(grid: GridResult, gray: np.ndarray) -> GridResult:
    """``grid`` with the bend the paper has in ``gray``, at an unchanged homography.

    A sheet held by hand keeps bending, and a homography cannot follow that: the
    letters would drift out of their cells. Returns ``grid`` itself when the
    letters still sit in their cells, or when too few of them are seen.
    """
    rows, cols, cs = grid.rows, grid.cols, grid.cell_size
    letters = find_letters(gray, grid.outer_corners)
    if len(letters) < _MIN_REBEND_LETTERS * rows * cols:
        return grid
    seen = _in_cells(letters[:, :2], grid.H, cs)
    centers = np.stack(np.meshgrid(np.arange(cols), np.arange(rows)), axis=-1).reshape(-1, 2) + 0.5
    old = np.zeros_like(centers) if grid.bend is None else bend_offsets(grid.bend, centers, rows, cols)
    # The nearest letter of every cell, measured from where it is expected.
    miss = np.linalg.norm(seen[None] - (centers + old)[:, None], axis=2)
    nearest = miss.argmin(axis=1)
    keep = miss[np.arange(len(centers)), nearest] < _REBEND_REACH
    offsets = seen[nearest] - centers
    for _ in range(2):
        if keep.mean() < _MIN_REBEND_LETTERS:
            return grid
        bend = fit_bend(centers[keep], offsets[keep], rows, cols)
        new = bend_offsets(bend, centers, rows, cols)
        left = np.linalg.norm(offsets - new, axis=1)
        rms = np.sqrt((left[keep] ** 2).mean())
        keep &= left < _BEND_OUTLIER
    # Only letters that are seen can show that the paper bent. Under a hand the
    # new bend is a guess, and a guess must not start an update.
    moved = np.linalg.norm(new - old, axis=1)[keep]
    if rms > _MAX_BEND_RMS or moved.max() <= _FLAT_OFFSET:
        return grid
    displaced = np.linalg.norm(offsets - old, axis=1)[keep] > _FLAT_OFFSET
    if keep.mean() < _REBEND_LETTERS and displaced.mean() < _REBEND_MOVED:
        return grid
    return replace(
        grid,
        bend=bend,
        warped=warp_bent(gray, grid.H_inv, bend, rows, cols, cs),
        centers=cell_centers(grid.H_inv, rows, cols, cs, bend),
    )


def detect_grid(gray: np.ndarray, small_gray: Optional[np.ndarray] = None, **kwargs) -> Optional[GridResult]:
    return GridDetector(**kwargs).detect(gray, small_gray)


def grid_summary(result: Optional[GridResult]) -> dict:
    if result is None:
        return {"grid_found": False, "message": "No Grid"}
    return {
        "grid_found": True,
        "rows": result.rows,
        "cols": result.cols,
        "total_cells": result.rows * result.cols,
        "cell_shape": "Square",
        "cell_size_warped_px": result.cell_size,
        "confidence": round(result.confidence, 3),
        "cell_coverage": round(result.coverage, 3),
        "corners_letters_area": np.round(result.corners, 2).tolist(),
        "corners_outer_frame": np.round(result.outer_corners, 2).tolist(),
        "homography_H": result.H.tolist(),
        "inverse_homography_H_inv": result.H_inv.tolist(),
        "timings_ms": {k: round(v, 2) for k, v in result.timings.items()},
        "cells": cell_map_records(result.centers, result.neighbors),
    }
