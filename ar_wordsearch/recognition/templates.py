"""Letter templates (A-Z, >= 4 fonts) and cell-to-glyph normalisation."""

from __future__ import annotations

import os
from typing import List, Optional

import cv2
import numpy as np

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NORM = 32

TEMPLATE_FONTS = {
    "SIMPLEX": cv2.FONT_HERSHEY_SIMPLEX,
    "DUPLEX": cv2.FONT_HERSHEY_DUPLEX,
    "COMPLEX": cv2.FONT_HERSHEY_COMPLEX,
    "TRIPLEX": cv2.FONT_HERSHEY_TRIPLEX,
    "PLAIN": cv2.FONT_HERSHEY_PLAIN,
}

# Blur of the extra templates, relative to letter height. A far or slightly
# blurred letter loses its fine gaps (G looks like O, B like S), so sharp
# templates alone misread it. The level is the ink fraction kept after blur.
BLUR_LEVELS = (0.06, 0.10, 0.14)
_BLUR_INK_LEVEL = 0.35

SLAB_I_VARIANTS = [
    (bw, sw, bt)
    for bw in (0.40, 0.50, 0.62)
    for sw in (0.14, 0.20, 0.27)
    for bt in (0.10, 0.15)
]


def transform(array: np.ndarray, k: int, mirror: bool) -> np.ndarray:
    """upright -> as seen in the warped grid: rot90 k times (CCW), then optional mirror."""
    array = np.rot90(array, k)
    return np.fliplr(array) if mirror else array


def inverse_transform(array: np.ndarray, k: int, mirror: bool) -> np.ndarray:
    """warped-grid layout -> upright."""
    array = np.fliplr(array) if mirror else array
    return np.rot90(array, -k)


def tight_crop(img: np.ndarray) -> np.ndarray:
    binary = (img > 127).astype(np.uint8) * 255
    ys, xs = np.where(binary > 0)
    return binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def extract_letter(cell_gray: np.ndarray, margin: float = 0.06) -> Optional[np.ndarray]:
    if cell_gray.ndim == 3:
        cell_gray = cv2.cvtColor(cell_gray, cv2.COLOR_BGR2GRAY)
    cs = min(cell_gray.shape[:2])
    m = max(1, int(round(margin * cs)))
    g = cell_gray[m:-m, m:-m]
    g = cv2.GaussianBlur(g, (3, 3), 0)
    lo, hi = np.percentile(g, (1, 99))
    if hi - lo < 25:
        return None
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 1:
        return None
    H, W = b.shape
    comps = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        touches = x == 0 or y == 0 or x + w >= W or y + h >= H
        comps.append((i, a, touches))
    valid = [c for c in comps if not c[2]] or [max(comps, key=lambda c: c[1])]
    amax = max(c[1] for c in valid)
    keep = [c[0] for c in valid if c[1] >= max(6, 0.15 * amax)]
    mask = np.isin(labels, keep).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if max(y1 - y0, x1 - x0) < 0.30 * min(H, W):
        return None
    return mask[y0:y1, x0:x1]


def extract_letters_global(warped: np.ndarray, rows: int, cols: int, cs: int) -> List[Optional[np.ndarray]]:
    out: List[Optional[np.ndarray]] = [None] * (rows * cols)
    g = cv2.GaussianBlur(warped, (3, 3), 0)
    lo, hi = np.percentile(g, (1, 99))
    if hi - lo < 25:
        return out
    b = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(cs) | 1, 20
    )
    n, labels, stats, cent = cv2.connectedComponentsWithStats(b, connectivity=8)
    per: List[List[int]] = [[] for _ in range(rows * cols)]
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if w > 1.25 * cs or h > 1.25 * cs:
            continue
        if max(w, h) > 0.95 * cs and min(w, h) < 0.20 * cs:
            continue
        if max(w, h) < 0.22 * cs:
            continue
        r, c = int(cent[i][1] // cs), int(cent[i][0] // cs)
        if 0 <= r < rows and 0 <= c < cols:
            per[r * cols + c].append(i)
    for k, lst in enumerate(per):
        if not lst:
            continue
        amax = max(stats[i][4] for i in lst)
        keep = [i for i in lst if stats[i][4] >= 0.15 * amax]
        x0 = min(stats[i][0] for i in keep)
        y0 = min(stats[i][1] for i in keep)
        x1 = max(stats[i][0] + stats[i][2] for i in keep)
        y1 = max(stats[i][1] + stats[i][3] for i in keep)
        out[k] = (np.isin(labels[y0:y1, x0:x1], keep).astype(np.uint8)) * 255
    return out


def normalize_glyph(crop: np.ndarray, size: int = NORM, pad: int = 2) -> np.ndarray:
    h, w = crop.shape
    s = (size - 2 * pad) / float(max(h, w))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    canvas = np.zeros((size, size), np.float32)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = r
    return cv2.GaussianBlur(canvas, (0, 0), 1.0)


def unit_rows(v: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-norm rows -> dot product == NCC (TM_CCOEFF_NORMED)."""
    v = v - v.mean(axis=-1, keepdims=True)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def blur_glyph(glyph: np.ndarray, amount: float) -> np.ndarray:
    """The glyph as it looks after blur of ``amount`` letter heights and threshold."""
    sigma = amount * glyph.shape[0]
    pad = int(3 * sigma) + 2
    img = cv2.copyMakeBorder(glyph, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
    return tight_crop((img > _BLUR_INK_LEVEL * img.max()).astype(np.uint8) * 255)


def render_hershey(ch: str, font: int, thick: int, scale: float = 4.0) -> np.ndarray:
    (tw, th), base = cv2.getTextSize(ch, font, scale, thick)
    img = np.zeros((th + base + 24, tw + 24), np.uint8)
    cv2.putText(img, ch, (12, th + 12), font, scale, 255, thick, cv2.LINE_AA)
    return tight_crop(img)


def render_slab_i(bar_w: float, stem_w: float, bar_t: float, h: int = 120) -> np.ndarray:
    W = int(h * bar_w) + 8
    img = np.zeros((h + 8, W), np.uint8)
    bw, sw, bt = int(h * bar_w), max(2, int(h * stem_w)), max(2, int(h * bar_t))
    x0 = (W - bw) // 2
    xs = (W - sw) // 2
    img[4:4 + bt, x0:x0 + bw] = 255
    img[4 + h - bt:4 + h, x0:x0 + bw] = 255
    img[4:4 + h, xs:xs + sw] = 255
    return tight_crop(img)


def render_ttf(ch: str, path: str, px: int = 120, stroke: int = 0) -> Optional[np.ndarray]:
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(path, px)
        im = Image.new("L", (px * 2, px * 2), 0)
        ImageDraw.Draw(im).text((px // 2, px // 4), ch, fill=255, font=font, stroke_width=stroke)
        return tight_crop(np.array(im))
    except Exception:
        return None


def system_fonts() -> List[str]:
    cands = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/verdanab.ttf",
        "C:/Windows/Fonts/verdana.ttf",
        "C:/Windows/Fonts/tahomabd.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]
    return [p for p in cands if os.path.exists(p)]


def render_cell(ch: str, rng: np.random.RandomState, font_path: Optional[str], cs: int = 64) -> np.ndarray:
    big = 4 * cs
    h = rng.uniform(0.50, 0.70) * big
    if font_path:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(font_path, int(h / 0.72))
        im = Image.new("L", (big, big), 255)
        d = ImageDraw.Draw(im)
        bb = d.textbbox((0, 0), ch, font=font)
        d.text(((big - (bb[2] - bb[0])) / 2 - bb[0], (big - (bb[3] - bb[1])) / 2 - bb[1]), ch, fill=0, font=font)
        img = np.array(im)
    else:
        img = np.full((big, big), 255, np.uint8)
        sc = h / 28.0
        (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_COMPLEX_SMALL, sc, 4)
        cv2.putText(img, ch, ((big - tw) // 2, (big + th) // 2), cv2.FONT_HERSHEY_COMPLEX_SMALL, sc, 0, 4, cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((big / 2, big / 2), rng.uniform(-4, 4), 1.0)
    M[:, 2] += rng.uniform(-0.05, 0.05, 2) * big
    img = cv2.warpAffine(img, M, (big, big), borderValue=255)
    img = cv2.resize(img, (cs, cs), interpolation=cv2.INTER_AREA).astype(np.float32)
    ink, paper = rng.uniform(15, 90), rng.uniform(165, 245)
    img = ink + (paper - ink) * img / 255.0
    gy, gx = np.mgrid[0:cs, 0:cs] / float(cs)
    img *= 1.0 + rng.uniform(-0.12, 0.12) * gx + rng.uniform(-0.12, 0.12) * gy
    sig = rng.uniform(0, 1.3)
    if sig > 0.2:
        img = cv2.GaussianBlur(img, (0, 0), sig)
    img += rng.normal(0, rng.uniform(0, 10), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)
