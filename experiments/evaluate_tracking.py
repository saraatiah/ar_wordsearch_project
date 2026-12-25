"""T4 measurements: detection share, speed, cell size, tilt, light, and occlusion.

Every sequence runs through the real application pipeline (T1 to T4), on
synthetic scenes whose exact geometry and letters are known.

    python -m experiments.evaluate_tracking

Writes ``results/tracking_evaluation/tracking_results.csv`` and ``summary.txt``.
"""

from __future__ import annotations

import contextlib
import csv
import io
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from ar_wordsearch.main import AppSession
from ar_wordsearch.recognition.letter_reader import LetterReader
from ar_wordsearch.tracking import TrackingState
from ar_wordsearch.video.live_loop import LiveLoop
from tests.synthetic import LETTERS, make_paper

OUT = os.path.join("results", "tracking_evaluation")
W, H, N, CELL = 1280, 720, 12, 44
SEEDS = (0, 1, 2)  # Also three different fonts.
MIN_LETTERS = 0.95  # A setting "works" when every seed reads at least this much.


def paper(seed):
    """Paper image, its true letters, and its letter-area corners."""
    rng = np.random.default_rng(seed)  # The same draws as in make_paper.
    letters = np.array([[LETTERS[rng.integers(26)] for _ in range(N)] for _ in range(N)])
    image, (x0, y0, x1, y1) = make_paper(N, CELL, seed, title=True, word_list=True)
    return image, letters, np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def look(sheet, cell_px, tilt=0.0, axis="x", angle=0.0, dx=0.0, dy=0.0):
    """Photograph a flat paper with a pinhole camera.

    ``cell_px`` is the cell size at the paper's centre and ``tilt`` the true
    angle in degrees between the paper and the image plane.
    """
    image, _, quad = sheet
    focal, depth = 1000.0, 1000.0 * CELL / cell_px
    t, a = np.deg2rad(tilt), np.deg2rad(angle)
    cx, cy = quad.mean(axis=0)
    spin = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    if axis == "x":
        lean = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    else:
        lean = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    r = lean @ spin
    camera = np.array([[focal, 0, W / 2 + dx], [0, focal, H / 2 + dy], [0, 0, 1]])
    pose = np.column_stack([r[:, 0], r[:, 1], [0, 0, depth]])
    h = camera @ pose @ np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    frame = np.full((H, W, 3), 95, np.uint8)
    view = cv2.warpPerspective(
        image, h, (W, H), dst=frame, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_TRANSPARENT
    )
    return view, cv2.perspectiveTransform(quad[None], h)[0]


def camera_noise(frame, rng):
    soft = cv2.GaussianBlur(frame, (0, 0), 0.6).astype(np.float32)
    return np.clip(soft + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)


def shade(frame, strength, x):
    """A side light plus a hard-edged shadow whose edge is at ``x``."""
    light = np.linspace(1.1, 1.1 - strength, W, dtype=np.float32)
    light[: int(x)] *= 1 - 0.7 * strength
    light = cv2.GaussianBlur(light[None], (0, 0), 6)
    return np.clip(frame * light[..., None], 0, 255).astype(np.uint8)


def hand(frame, quad, cover, rng):
    tl, tr, br, bl = quad
    area = np.array([tl, tl + cover * (tr - tl), bl + cover * (br - bl), bl])
    mask = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.int32(area), 255)
    skin = cv2.GaussianBlur(rng.normal(0, 1, frame.shape), (0, 0), 3) * 280 + (110, 140, 190)
    out = frame.copy()
    out[mask > 0] = np.clip(skin, 0, 255).astype(np.uint8)[mask > 0]
    return out


def play(frames, letters, reader):
    """Run frames through the application and measure what a user would see."""
    session = AppSession()
    session.words, session._reader = [], reader
    loop = LiveLoop(None, on_frame=session.on_frame)
    detects, tracked, errors, times = [], [], [], []
    for frame, quad in frames:
        start = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            state = loop.process_frame(frame)
        times.append((time.perf_counter() - start) * 1000)
        result, grid = session.result, state.extra["grid"]
        detects.append(result.did_full_detect)
        tracked.append(result.state is TrackingState.TRACK)
        if tracked[-1]:
            errors.append(min(
                np.linalg.norm(grid.corners - np.roll(quad, k, axis=0), axis=1).max()
                for k in range(4)
            ))
    rec = session.result.recognition
    right = 0.0
    if rec is not None and rec.matrix.shape == letters.shape:
        right = float((rec.matrix == letters).mean())
    first = tracked.index(True) if True in tracked else len(tracked)
    return {
        "letters_correct": round(right, 4),
        "frames_to_track": first if first < len(tracked) else "",
        "tracked_after_first": round(float(np.mean(tracked[first:])), 3) if first < len(tracked) else 0.0,
        "full_detect_share": round(float(np.mean(detects)), 4),
        "max_corner_error_px": round(float(max(errors)), 2) if errors else "",
        "median_ms": round(float(np.median(times)), 1),
        "p95_ms": round(float(np.percentile(times, 95)), 1),
    }


def still(sheet, rng, n, **kw):
    view, quad = look(sheet, **kw)
    return [(camera_noise(view, rng), quad) for _ in range(n)]


def static_scene(seed):
    frames = still(paper(seed), np.random.default_rng(seed), 100, cell_px=36)
    return measure("static", "100 frames", seed, frames, paper(seed)[1], LetterReader())


def measure(name, setting, seed, frames, letters, reader):
    result = play(frames, letters, reader)
    return {"experiment": name, "setting": setting, "seed": seed, **result}


def all_settings(seed):
    """Every sequence except the static one, for one paper."""
    reader, rows = LetterReader(), []
    for name, setting, frames, letters in sequences(seed):
        row = measure(name, setting, seed, frames, letters, reader)
        row["median_ms"] = row["p95_ms"] = ""  # Papers run in parallel: not a fair timing.
        rows.append(row)
    return rows


def sequences(seed):
    """(experiment, setting, frames, letters) for every sequence."""
    rng = np.random.default_rng(seed)
    sheet = paper(seed)
    letters = sheet[1]
    for cell in (30, 24, 20, 18, 16, 14, 12, 10):
        yield "cell_size_px", cell, still(sheet, rng, 18, cell_px=cell), letters
    for axis in ("x", "y"):
        for tilt in (20, 30, 40, 45, 50, 55, 60, 65, 70):
            frames = still(sheet, rng, 18, cell_px=32, tilt=tilt, axis=axis)
            yield f"tilt_deg_{axis}", tilt, frames, letters

    path = [
        look(sheet, 34, tilt=20 * np.sin(t), angle=25 * np.sin(t), dx=120 * np.sin(t))
        for t in np.linspace(0, 2 * np.pi, 60)
    ]
    start = [path[0]] * 12
    for strength in (0.0, 0.3, 0.5, 0.7):
        frames = [
            (camera_noise(shade(v, strength, 300 + 10 * i), rng), q)
            for i, (v, q) in enumerate(start + path)
        ]
        yield "light_and_shadow_moving", strength, frames, letters
    for cover in (0.10, 0.25, 0.35):
        frames = [(camera_noise(v, rng), q) for v, q in start]
        frames += [
            (camera_noise(hand(v, q, cover * min(1, (i + 1) / 10), rng), rng), q)
            for i, (v, q) in enumerate(path)
        ]
        yield "hand_moving", cover, frames, letters


def summarize(rows):
    lines = ["T4 tracking evaluation (synthetic 1280x720 scenes, 12x12 letters)", ""]
    groups = {}
    for row in rows:
        groups.setdefault((row["experiment"], row["setting"]), []).append(row)
    lines.append(f"{'experiment':<26}{'setting':<12}{'letters':>8}{'tracked':>9}{'detect':>8}{'err px':>8}{'ms':>7}{'p95':>7}")
    worst = {}
    for (name, setting), rs in groups.items():
        letters = min(r["letters_correct"] for r in rs)
        worst[(name, setting)] = letters
        errs = [r["max_corner_error_px"] for r in rs if r["max_corner_error_px"] != ""]
        lines.append(
            f"{name:<26}{str(setting):<12}{letters:>8.0%}{min(r['tracked_after_first'] for r in rs):>9.0%}"
            f"{max(r['full_detect_share'] for r in rs):>8.1%}{max(errs) if errs else float('nan'):>8.2f}"
            + (f"{np.median([r['median_ms'] for r in rs]):>7.0f}{max(r['p95_ms'] for r in rs):>7.0f}"
               if rs[0]["median_ms"] != "" else "")
        )
    lines += ["", "Each row is the worst of three papers. ms: median time per frame, T1 to T4.", ""]

    def limit(name):
        """Last setting before the first one that fails."""
        good = None
        for (n, setting), letters in worst.items():
            if n == name:
                if letters < MIN_LETTERS:
                    break
                good = setting
        return good

    lines.append(f"Smallest cell read correctly: {limit('cell_size_px')} px")
    lines.append(f"Largest tilt read correctly: {limit('tilt_deg_x')} deg (top-bottom), {limit('tilt_deg_y')} deg (left-right)")
    lines.append(f"('Correctly' means at least {MIN_LETTERS:.0%} of the letters for every seed.)")
    return "\n".join(lines)


def main():
    rows = [static_scene(seed) for seed in SEEDS]
    with ProcessPoolExecutor(len(SEEDS)) as pool:
        for more in pool.map(all_settings, SEEDS):
            rows += more
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "tracking_results.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = summarize(rows)
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
