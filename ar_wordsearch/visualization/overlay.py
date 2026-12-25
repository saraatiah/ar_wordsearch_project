"""Draw the detected grid, cell map, and projection-profile figure."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.grid.line_detection import binarize_ink
from ar_wordsearch.recognition.letter_reader import RecognitionResult
from ar_wordsearch.search.word_search import WordResult

PALETTE = [
    (0, 0, 255), (0, 160, 0), (255, 120, 0), (200, 0, 200),
    (0, 170, 220), (120, 120, 0), (0, 90, 200), (160, 60, 60),
]


def draw_grid_overlay(
    frame: np.ndarray,
    result: Optional[GridResult],
    draw_centers: bool = False,
    label_pos=(20, 40),
) -> np.ndarray:
    out = frame.copy()
    if result is None:
        cv2.putText(out, "NO GRID", label_pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        return out
    cs = result.cell_size
    cv2.polylines(out, [np.round(result.outer_corners).astype(np.int32)], True, (0, 165, 255), 1, cv2.LINE_AA)
    cv2.polylines(out, [np.round(result.corners).astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
    for i, p in enumerate(result.corners):
        cv2.circle(out, tuple(np.round(p).astype(int)), 5, (0, 0, 255), -1)
        cv2.putText(out, str(i), tuple(np.round(p).astype(int) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    for k in range(1, result.rows):
        # One point per cell edge, so that the line follows bent paper.
        seg = result.warp_to_image([[c * cs - 0.5, k * cs - 0.5] for c in range(result.cols + 1)])
        cv2.polylines(out, [np.round(seg).astype(np.int32)], False, (255, 255, 0), 1, cv2.LINE_AA)
    for k in range(1, result.cols):
        seg = result.warp_to_image([[k * cs - 0.5, r * cs - 0.5] for r in range(result.rows + 1)])
        cv2.polylines(out, [np.round(seg).astype(np.int32)], False, (255, 255, 0), 1, cv2.LINE_AA)
    if draw_centers:
        for p in result.centers.reshape(-1, 2):
            cv2.circle(out, tuple(np.round(p).astype(int)), 2, (255, 0, 255), -1)
    cv2.putText(
        out,
        f"GRID {result.rows}x{result.cols}  conf={result.confidence:.2f}  cov={result.coverage:.2f}",
        label_pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )
    return out


def draw_cell_map(result: GridResult, highlight: Optional[Tuple[int, int]] = None) -> np.ndarray:
    cs, rows, cols = result.cell_size, result.rows, result.cols
    margin = 60
    canvas = np.full((rows * cs + margin, cols * cs + margin, 3), 255, np.uint8)
    body = cv2.cvtColor(result.warped, cv2.COLOR_GRAY2BGR)
    if highlight is None:
        highlight = (rows // 2, cols // 2)
    hr, hc = highlight
    overlay = body.copy()
    for (r, c) in [(hr, hc)] + result.neighbors[(hr, hc)]:
        color = (200, 150, 90) if (r, c) == (hr, hc) else (235, 205, 170)
        cv2.rectangle(overlay, (c * cs, r * cs), ((c + 1) * cs - 1, (r + 1) * cs - 1), color, -1)
    body = cv2.addWeighted(overlay, 0.5, body, 0.5, 0)
    for k in range(rows + 1):
        cv2.line(body, (0, k * cs), (cols * cs, k * cs), (140, 140, 140), 1)
    for k in range(cols + 1):
        cv2.line(body, (k * cs, 0), (k * cs, rows * cs), (140, 140, 140), 1)
    for r in range(rows):
        for c in range(cols):
            cv2.circle(body, (int(c * cs + cs / 2), int(r * cs + cs / 2)), 3, (0, 120, 255), -1)
    canvas[margin:, margin:] = body
    for c in range(cols):
        cv2.putText(canvas, str(c + 1), (margin + c * cs + cs // 2 - 8, margin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    for r in range(rows):
        cv2.putText(canvas, str(r + 1), (6, margin + r * cs + cs // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"{rows}x{cols} | cell ({hr + 1},{hc + 1}) + 8 neighbours highlighted (rows/cols shown 1-based)",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    return canvas


def draw_profile_plot(result: GridResult, axis: str = "cols", size=(1000, 320)) -> np.ndarray:
    binary = binarize_ink(result.warped) > 0
    prof = binary.mean(axis=0 if axis == "cols" else 1).astype(np.float64)
    n = result.cols if axis == "cols" else result.rows
    length = len(prof)
    width, height = size
    top, bot, lft = 50, 50, 20
    plot_w, plot_h = width - 2 * lft, height - top - bot
    canvas = np.full((height, width, 3), 255, np.uint8)
    peak = max(prof.max(), 1e-6)
    pts = np.array(
        [[lft + i * plot_w / (length - 1), top + plot_h * (1 - prof[i] / peak)] for i in range(length)],
        np.int32,
    )
    for k in range(n + 1):
        x = int(lft + (k * result.cell_size - 0.5 + 0.5) / length * plot_w)
        cv2.line(canvas, (x, top), (x, top + plot_h), (0, 150, 255), 1, cv2.LINE_AA)
    cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, (170, 90, 20), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"{'columns' if axis == 'cols' else 'rows'} found: {n}",
        (lft, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (90, 40, 10),
        2,
        cv2.LINE_AA,
    )
    return canvas


def draw_results(grid, rec: RecognitionResult, results, show_top3: bool = False) -> np.ndarray:
    """Upright warped grid with found-word lines (T3 debug view, not T5 AR)."""
    cs = grid.cell_size
    img = cv2.cvtColor(rec.upright_warped(grid), cv2.COLOR_GRAY2BGR)
    overlay = img.copy()
    for wi, wr in enumerate(results):
        if not wr.found:
            continue
        col = PALETTE[wi % len(PALETTE)]
        for pl in wr.placements:
            p0, p1 = pl.cells[0], pl.cells[-1]
            a = (int((p0[1] + 0.5) * cs), int((p0[0] + 0.5) * cs))
            b = (int((p1[1] + 0.5) * cs), int((p1[0] + 0.5) * cs))
            cv2.line(overlay, a, b, col, int(cs * 0.6), cv2.LINE_AA)
            cv2.circle(overlay, a, int(cs * 0.3), col, -1, cv2.LINE_AA)
            cv2.circle(overlay, b, int(cs * 0.3), col, -1, cv2.LINE_AA)
    img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
    for (r, c) in rec.doubtful_cells():
        cv2.rectangle(img, (c * cs + 2, r * cs + 2), ((c + 1) * cs - 3, (r + 1) * cs - 3), (0, 140, 255), 2)
        if show_top3:
            cv2.putText(
                img,
                rec.readings[r][c].top3_text(),
                (c * cs + 3, (r + 1) * cs - 6),
                cv2.FONT_HERSHEY_PLAIN,
                0.7,
                (0, 0, 200),
                1,
            )
    return img


def report_text(rec: RecognitionResult, results) -> str:
    lines = [
        f"orientation: rotation={rec.rotation_deg} deg, mirrored={rec.mirrored}, grid={rec.rows}x{rec.cols}",
        "",
    ]
    lines += [" ".join(row) for row in rec.letters]
    lines.append("")
    seen = set()
    for wr in results:
        if wr.word in seen:
            continue
        seen.add(wr.word)
        if wr.status == "not_found":
            lines.append(f"{wr.word:<12} NOT FOUND")
        else:
            tag = "FOUND" if wr.status == "found" else "FOUND (with doubt)"
            extra = f", {len(wr.placements)} places" if len(wr.placements) > 1 else ""
            extra += ", palindrome" if wr.palindrome else ""
            if wr.corrections:
                extra += ", fixed " + ", ".join(f"{c}:{a}->{b}" for c, a, b in wr.corrections)
            lines.append(f"{wr.word:<12} {tag}: start={wr.start} dir={wr.direction}{extra}")
    return "\n".join(lines)
