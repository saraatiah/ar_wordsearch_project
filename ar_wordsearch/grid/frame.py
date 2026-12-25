"""Grid-frame candidates: contours kept only if they are convex quadrilaterals."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def odd_kernel(n: float, lo: int = 3) -> int:
    n = max(lo, int(n))
    return n if n % 2 == 1 else n + 1


def order_corners(pts) -> np.ndarray:
    """
    Clockwise on screen, starting from the corner with the smallest x + y.
    Works for any paper rotation (unlike the classic sum/diff trick near 45 deg).
    T3 resolves which physical corner is 'first' by trying the 4 rotations.
    """
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(ang)]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0).astype(np.float32)


def side_lengths(quad: np.ndarray) -> Tuple[float, float, float, float]:
    top = np.linalg.norm(quad[1] - quad[0])
    right = np.linalg.norm(quad[2] - quad[1])
    bottom = np.linalg.norm(quad[2] - quad[3])
    left = np.linalg.norm(quad[3] - quad[0])
    return float(top), float(right), float(bottom), float(left)


def quad_ok(quad: np.ndarray) -> bool:
    """Plausible convex, non-degenerate quadrilateral."""
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2).astype(np.float32)):
        return False
    top, right, bottom, left = side_lengths(quad)
    if min(top, right, bottom, left) < 20:
        return False
    if min(top, bottom) / max(top, bottom) < 0.3 or min(left, right) / max(left, right) < 0.3:
        return False
    aspect = (top + bottom) / (left + right)
    if aspect < 0.3 or aspect > 3.3:
        return False
    for i in range(4):
        a = quad[(i - 1) % 4] - quad[i]
        b = quad[(i + 1) % 4] - quad[i]
        cosang = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        if ang < 30 or ang > 150:
            return False
    return True


def find_quad_candidates(gray_small: np.ndarray, max_candidates: int = 8) -> List[np.ndarray]:
    """Convex quadrilaterals on the downscaled gray image (paper edge included)."""
    height, width = gray_small.shape
    img_area = float(height * width)
    blur = cv2.GaussianBlur(gray_small, (3, 3), 0)
    bins = [
        cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
            odd_kernel(min(height, width) // 12, 15), 7,
        ),
        cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
    ]
    kernel = np.ones((3, 3), np.uint8)
    found = []
    for binary in bins:
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 0.02 * img_area:
                continue
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0 or area / hull_area < 0.8:
                continue
            peri = cv2.arcLength(hull, True)
            quad = None
            for eps in (0.008, 0.015, 0.025, 0.04, 0.06):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4:
                    quad = approx.reshape(4, 2).astype(np.float32)
                    break
            if quad is None:
                continue
            qa = cv2.contourArea(quad)
            if qa > 0.95 * img_area:
                continue
            near_border = sum(
                (p[0] < 2 or p[1] < 2 or p[0] > width - 3 or p[1] > height - 3) for p in quad
            )
            if near_border >= 3:
                continue
            quad = order_corners(quad)
            if not quad_ok(quad):
                continue
            found.append((qa, quad))

    found.sort(key=lambda item: -item[0])
    kept: List[np.ndarray] = []
    for qa, quad in found:
        cen = quad.mean(axis=0)
        duplicate = False
        for other in kept:
            other_area = cv2.contourArea(other)
            if np.linalg.norm(other.mean(axis=0) - cen) < 0.02 * max(height, width) and 0.88 < qa / other_area < 1.14:
                duplicate = True
                break
        if not duplicate:
            kept.append(quad)
        if len(kept) >= max_candidates:
            break
    return kept


def skip_frame_band(frac: np.ndarray, limit_frac: float = 0.22) -> int:
    """Leading samples that belong to the black frame line."""
    n = len(frac)
    lim = max(3, int(n * limit_frac))
    idx = np.where(frac[:lim] > 0.5)[0]
    if idx.size == 0:
        return 0
    end = int(idx[0])
    while end + 1 < n and end < lim * 2 and frac[end + 1] > 0.35:
        end += 1
    return min(end + 2, int(n * 0.3))


def inner_letter_bounds(binary: np.ndarray) -> Tuple[int, int, int, int, Tuple[int, int, int, int]]:
    """(x0, x1, y0, y1) of the letters area (x1,y1 exclusive) + trims (top,right,bottom,left)."""
    height, width = binary.shape
    rows = binary[:, int(width * 0.1):int(width * 0.9)].mean(axis=1) / 255.0
    cols = binary[int(height * 0.1):int(height * 0.9), :].mean(axis=0) / 255.0
    top = skip_frame_band(rows)
    bottom = skip_frame_band(rows[::-1])
    left = skip_frame_band(cols)
    right = skip_frame_band(cols[::-1])
    return left, width - right, top, height - bottom, (top, right, bottom, left)
