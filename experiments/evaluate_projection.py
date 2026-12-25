"""T5 measurements: where the lines are drawn, shaking, covered cells, and speed.

Every sequence runs through the real application (T1 to T5), on synthetic
scenes whose exact geometry is known.

    python -m experiments.evaluate_projection

Writes ``results/projection_evaluation/``: two CSV files, ``summary.txt``, and
one picture per hand scene.
"""

from __future__ import annotations

import contextlib
import io
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from ar_wordsearch.main import AppSession
from ar_wordsearch.recognition.letter_reader import LetterReader
from ar_wordsearch.tracking import TrackingState
from ar_wordsearch.video.live_loop import LiveLoop
from experiments.common import RESULTS, pick, write_csv, write_summary
from experiments.evaluate_tracking import H, SEEDS, W, camera_noise, look, paper, shade

OUT = RESULTS / "projection_evaluation"
START = 14  # Still frames before every sequence, so that the paper is read.
# A cell counts as covered from this share of its area, and as free below FREE.
COVERED, FREE = 0.5, 0.02


def hidden_words(letters):
    """Words that are really in this paper, in four directions."""
    n = len(letters)
    return [
        "".join(letters[1, 2:8]),
        "".join(letters[4:10, 9]),
        "".join(letters[i, i] for i in range(3, 9)),
        "".join(letters[i, n - 1 - i] for i in range(10, 4, -1)),
        "".join(letters[10, 8:2:-1]),
    ]


def fingers(frame, quad, reach, skin):
    """Three skin-coloured fingers from the right edge. Returns (frame, mask)."""
    tl, tr, br, bl = quad
    mask = np.zeros((H, W), np.uint8)
    width = np.linalg.norm(tr - tl)
    for level, length in ((0.35, 0.8), (0.52, 1.0), (0.69, 0.85)):
        right = tr + level * (br - tr)
        tip = right + reach * length * (tl + level * (bl - tl) - right)
        root = right + 0.4 * (right - tip)
        cv2.line(mask, np.int32(root).tolist(), np.int32(tip).tolist(), 255, int(0.12 * width), cv2.LINE_AA)
    alpha = mask[..., None].astype(np.float32) / 255
    return np.uint8(np.clip(frame * (1 - alpha) + skin * alpha, 0, 255)), mask


def sequences(seed):
    """(scene, [(frame, true corners, cover mask or None)])."""
    rng = np.random.default_rng(seed)
    sheet = paper(seed)
    # Drawing new noise for every frame would take longer than the measurement.
    noises = [rng.normal(0, 3, (H, W, 3)).astype(np.float32) for _ in range(7)]

    skin = np.float32(cv2.GaussianBlur(noises[0], (0, 0), 3) * 20 + (110, 140, 190))

    def noisy(view):
        soft = cv2.GaussianBlur(view, (0, 0), 0.6).astype(np.float32)
        noise = np.roll(noises[rng.integers(7)], int(rng.integers(W)), axis=1)
        return np.clip(soft + noise, 0, 255).astype(np.uint8)

    def shot(cover=0.0, light=0.0, blur=0, x=500, **pose):
        view, quad = look(sheet, **pose)
        mask = np.zeros((H, W), np.uint8)
        if cover:
            view, mask = fingers(view, quad, cover, skin)
        if light:
            view = shade(view, light, x)
        if blur:
            view = cv2.blur(view, (blur, 1))
        return noisy(view), quad, mask

    def moving(speed, n=36, **kw):
        start = [shot(cell_px=36) for _ in range(START)]
        path = [
            dict(cell_px=36 - 3 * np.sin(speed * t), tilt=22 * np.sin(speed * t),
                 angle=30 * np.sin(speed * t), dx=110 * np.sin(speed * t))
            for t in np.arange(1, n + 1)
        ]
        return start + [shot(**pose, **{k: v(i) if callable(v) else v for k, v in kw.items()})
                        for i, pose in enumerate(path)]

    yield "still", [shot(cell_px=36) for _ in range(START + 36)]
    yield "moving slowly", moving(0.05)
    yield "moving fast", moving(0.15)
    yield "moving, blurred", moving(0.05, blur=5)
    yield "moving, shadow", moving(0.05, light=0.5, x=lambda i: 350 + 10 * i)
    yield "moving, hand", moving(0.05, cover=lambda i: 0.6 * min(1.0, (i + 1) / 15))


def play(seed, scene, frames, reader):
    sheet = paper(seed)
    session = AppSession()
    session.words, session._reader = hidden_words(sheet[1]), reader
    loop = LiveLoop(None, on_frame=session.on_frame)
    drawn, measured, errors, raw_errors = [], [], [], []
    counts = dict(covered=0, covered_hidden=0, free=0, free_hidden=0)
    tracked = 0
    for i, (frame, quad, mask) in enumerate(frames):
        with contextlib.redirect_stdout(io.StringIO()):
            state = loop.process_frame(frame)
        if i < START:
            continue
        if session.result.state is not TrackingState.TRACK or session.pose is None:
            continue
        tracked += 1
        grid, cs = state.extra["grid"], 64
        side = grid.cols * cs - 0.5
        rect = np.float32([[[-0.5, -0.5], [side, -0.5], [side, side], [-0.5, side]]])
        corners = cv2.perspectiveTransform(rect, session.pose)[0]
        errors.append(np.linalg.norm(corners - quad, axis=1))
        raw_errors.append(np.linalg.norm(grid.corners - quad, axis=1))
        drawn.append(corners)
        measured.append(grid.corners)
        size = (grid.cols * cs, grid.rows * cs)
        cover = cv2.warpPerspective(mask, cv2.getPerspectiveTransform(np.float32(quad), rect[0]), size)
        cover = cover.reshape(grid.rows, cs, grid.cols, cs).mean(axis=(1, 3)) / 255
        for name, cells in (("covered", cover >= COVERED), ("free", cover <= FREE)):
            counts[name] += int(cells.sum())
            counts[name + "_hidden"] += int((cells & session.hidden).sum())
    if scene == "moving, hand":
        OUT.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT / f"hand_{seed}.jpg"), loop.draw_status(state))

    def shake(x):
        return round(float(np.linalg.norm(np.diff(x, axis=0), axis=2).mean()), 3)

    errors, raw_errors = np.array(errors), np.array(raw_errors)
    return {
        "scene": scene,
        "seed": seed,
        "words_found": sum(w.found for w in session.result.words or []),
        "drawn_share": round(tracked / (len(frames) - START), 3),
        "error_median_px": round(float(np.median(errors)), 2),
        "error_p95_px": round(float(np.percentile(errors, 95)), 2),
        "error_max_px": round(float(errors.max()), 2),
        "error_without_smoothing_max_px": round(float(raw_errors.max()), 2),
        "shake_px": shake(drawn) if scene == "still" else "",
        "shake_without_smoothing_px": shake(measured) if scene == "still" else "",
        **counts,
        "canvas_redraws": session.overlay.n_redraws,
    }


def one_paper(seed):
    cv2.setNumThreads(3)
    reader = LetterReader()
    return [play(seed, scene, frames, reader) for scene, frames in sequences(seed)]


def speed():
    """Time per frame of the whole application, alone on the computer."""
    sheet, rng, rows = paper(0), np.random.default_rng(0), []
    path = [look(sheet, 36, angle=20 * np.sin(0.05 * t), dx=80 * np.sin(0.05 * t))[0] for t in range(120)]
    frames = [camera_noise(view, rng) for view in path[:1] * START + path]
    session = AppSession()
    session.words = hidden_words(sheet[1])
    loop = LiveLoop(None, on_frame=session.on_frame)
    for i, frame in enumerate(frames):
        start = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            loop.draw_status(loop.process_frame(frame))
        total = (time.perf_counter() - start) * 1000
        if i >= START:
            rows.append({"frame": i, "total_ms": round(total, 2), "ar_ms": round(session.ar_ms, 2)})
    return rows


def main():
    times = speed()
    with ProcessPoolExecutor(len(SEEDS)) as pool:
        rows = [row for more in pool.map(one_paper, SEEDS) for row in more]
    write_csv(OUT / "projection.csv", rows)
    write_csv(OUT / "speed.csv", times)

    lines = [
        "T5 projection evaluation (synthetic 1280x720 scenes, 12x12 letters, three papers)", "",
        "Reprojection error: distance in px between the drawn and the true grid corners.", "",
        f"{'scene':<18}{'drawn':>7}{'median':>8}{'p95':>7}{'max':>7}{'max, no smoothing':>19}",
    ]
    for scene in dict.fromkeys(r["scene"] for r in rows):
        def of(key):
            return pick(rows, key, scene=scene)
        lines.append(
            f"{scene:<18}{min(of('drawn_share')):>7.0%}{np.median(of('error_median_px')):>8.2f}"
            f"{max(of('error_p95_px')):>7.2f}{max(of('error_max_px')):>7.2f}"
            f"{max(of('error_without_smoothing_max_px')):>19.2f}"
        )
    shake = np.mean(pick(rows, "shake_px", scene="still"))
    raw = np.mean(pick(rows, "shake_without_smoothing_px", scene="still"))
    hand = [r for r in rows if r["scene"] == "moving, hand"]
    clear = [r for r in rows if r["scene"] != "moving, hand"]

    def share(part, whole, group):
        return sum(r[part] for r in group) / max(1, sum(r[whole] for r in group))

    total = [t["total_ms"] for t in times]
    lines += [
        "",
        f"Shaking of a still paper: {shake:.3f} px per frame, {raw:.3f} px without smoothing",
        f"Cells at least half under the hand that got no line: {share('covered_hidden', 'covered', hand):.1%}",
        f"Free cells hidden by mistake, hand scene: {share('free_hidden', 'free', hand):.2%}",
        f"Free cells hidden by mistake, other scenes: {share('free_hidden', 'free', clear):.2%}",
        f"Words found: {min(r['words_found'] for r in rows)} of 5 in the worst sequence",
        "",
        f"Time per frame, T1 to T5 with the status bar: median {np.median(total):.0f} ms "
        f"({1000 / np.median(total):.0f} FPS), p95 {np.percentile(total, 95):.0f} ms",
        f"Part of it for the AR drawing: median {np.median([t['ar_ms'] for t in times]):.1f} ms",
        "Without camera input and window display.",
    ]
    write_summary(OUT / "summary.txt", lines)


if __name__ == "__main__":
    main()
