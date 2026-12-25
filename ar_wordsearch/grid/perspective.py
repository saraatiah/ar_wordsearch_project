"""Perspective warp, homography, inverse homography, and sub-pixel corners."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

def destination_rect(width: int, height: int) -> np.ndarray:
    return np.float32([
        [-0.5, -0.5],
        [width - 0.5, -0.5],
        [width - 0.5, height - 0.5],
        [-0.5, height - 0.5],
    ])


def warp_quad(
    gray: np.ndarray,
    quad: np.ndarray,
    width: int,
    height: int,
    interp=cv2.INTER_LINEAR,
) -> Tuple[np.ndarray, np.ndarray]:
    homography = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), destination_rect(width, height))
    warped = cv2.warpPerspective(gray, homography, (width, height), flags=interp)
    return warped, homography


def invert_homography(homography: np.ndarray) -> np.ndarray:
    return np.linalg.inv(homography)


def _fit_side(gray_f: np.ndarray, p0: np.ndarray, p1: np.ndarray, radius: float):
    delta = p1 - p0
    length = float(np.hypot(*delta))
    if length < 30:
        return None
    u = delta / length
    nrm = np.array([-u[1], u[0]], np.float64)
    n = int(np.clip(length / 6, 16, 64))
    ts = np.linspace(0.12, 0.88, n)
    base = p0[None, :] + ts[:, None] * delta[None, :]
    offs = np.arange(-radius, radius + 1e-6, 0.5)
    pts = base[:, None, :] + offs[None, :, None] * nrm[None, None, :]
    prof = cv2.remap(
        gray_f,
        pts[..., 0].astype(np.float32),
        pts[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    prof = cv2.GaussianBlur(prof, (7, 1), 1.5)
    grad = np.abs(np.gradient(prof, axis=1))
    prior = np.exp(-0.5 * (offs / (0.6 * radius)) ** 2)
    gw = grad * prior[None, :]
    j = gw.argmax(axis=1)
    rows = np.arange(n)
    ok = (j > 0) & (j < len(offs) - 1) & (grad[rows, j] > 4.0)
    if ok.sum() < max(8, n // 3):
        return None
    y0 = gw[rows, np.clip(j - 1, 0, None)]
    y1 = gw[rows, j]
    y2 = gw[rows, np.clip(j + 1, None, len(offs) - 1)]
    den = (y0 - 2 * y1 + y2)
    delta_off = np.where(np.abs(den) > 1e-9, 0.5 * (y0 - y2) / den, 0.0)
    off = offs[j] + np.clip(delta_off, -1, 1) * 0.5
    edge = base + off[:, None] * nrm[None, :]
    edge = edge[ok].astype(np.float32)
    vx, vy, x0, y0_ = cv2.fitLine(edge, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    line = (np.array([x0, y0_], np.float64), np.array([vx, vy], np.float64))
    dist = np.abs((edge - line[0].astype(np.float32)) @ np.array([-vy, vx], np.float32))
    if np.median(dist) > 1.2:
        return None
    return line


def _intersect(line1, line2) -> Optional[np.ndarray]:
    (p1, d1), (p2, d2) = line1, line2
    a = np.array([d1, -d2]).T
    if abs(np.linalg.det(a)) < 1e-3:
        return None
    t = np.linalg.solve(a, p2 - p1)
    return p1 + t[0] * d1


def refine_corners(
    gray: np.ndarray,
    quad: np.ndarray,
    radius: float = 4.0,
    sides: Tuple[bool, bool, bool, bool] = (True, True, True, True),
) -> np.ndarray:
    """Sub-pixel corners by fitting a line to each side and intersecting them."""
    gray_f = gray.astype(np.float32)
    quad = np.asarray(quad, np.float64)
    lines = []
    for i in range(4):
        lines.append(_fit_side(gray_f, quad[i], quad[(i + 1) % 4], radius) if sides[i] else None)
    out = quad.copy()
    for i in range(4):
        a, b = lines[(i - 1) % 4], lines[i]
        if a is None or b is None:
            continue
        point = _intersect(a, b)
        if point is not None and np.linalg.norm(point - quad[i]) <= 2.5 * radius:
            out[i] = point
    return out.astype(np.float32)
