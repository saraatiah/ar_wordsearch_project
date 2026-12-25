"""T2 measurements: grid size, corner accuracy, bent paper, and rejection.

    python -m experiments.evaluate_grid_detection

Writes CSV files, one picture per snapshot and ``summary.txt`` to
``results/grid_detection_evaluation``.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from ar_wordsearch.evaluation.cell_quality import alignment
from ar_wordsearch.evaluation.ground_truth import ROOT, letter_accuracy, load_letters, snapshot_paths
from ar_wordsearch.evaluation.variants import detect
from ar_wordsearch.grid.detection import GridDetector
from ar_wordsearch.preprocessing import preprocess_image
from ar_wordsearch.recognition.letter_reader import LetterReader
from ar_wordsearch.search.word_search import load_words
from ar_wordsearch.visualization.overlay import draw_grid_overlay
from experiments.common import RESULTS, write_csv, write_summary
from tests.synthetic import centers_error, make_background, quad_error, render_scene

OUT = RESULTS / "grid_detection_evaluation"


def rendered_scenes(seed):
    """Scenes with exact geometry: every grid size from 8 to 16, turned and tilted."""
    detector, rows = GridDetector(), []
    rng = np.random.default_rng(seed)
    for n in range(8, 17):
        angle, tilt = float(rng.uniform(0, 360)), float(rng.uniform(0, 0.4))
        frame, truth = render_scene(n=n, angle=angle, tilt=tilt, seed=seed, noise=5, light_gradient=0.4)
        grid = detect(frame, detector)
        right = grid is not None and (grid.rows, grid.cols) == (n, n)
        rows.append({
            "true_size": n,
            "seed": seed,
            "angle_deg": round(angle, 1),
            "tilt": round(tilt, 2),
            "cell_px": round(truth["cell_px"], 1),
            "found_size": f"{grid.rows}x{grid.cols}" if grid else "none",
            "size_correct": right,
            "corner_error_px": round(float(quad_error(grid.corners, truth["inner_quad"])), 2) if right else "",
            "centre_error_px": round(centers_error(grid.centers, truth["centers"])[0], 2) if right else "",
            "ms": round(grid.timings["total_ms"], 1) if grid else round(detector.last_info["total_ms"], 1),
        })
    return rows


def printed_sample(paths):
    """The printed 10x10 sample, with and without the bent-paper correction."""
    detector, reader = GridDetector(), LetterReader()
    truth, words = load_letters(), load_words(str(ROOT / "words.txt"))
    rows = []
    for path in paths:
        image = cv2.imread(str(path))
        prepared = preprocess_image(image)
        gray = prepared["gray_enhanced"]
        grid = detector.detect(gray, prepared["small_gray"])
        row = {
            "image": path.name,
            "found_size": f"{grid.rows}x{grid.cols}" if grid else "none",
            "size_correct": grid is not None and (grid.rows, grid.cols) == truth.shape,
            "cell_px": "", "bent_paper": "", "median_offset_flat": "", "max_offset_flat": "",
            "median_offset": "", "max_offset": "", "letters_flat": 0.0, "letters": 0.0, "ms": "",
        }
        if grid is not None:
            shape = grid.rows, grid.cols, grid.cell_size
            flat_view = cv2.warpPerspective(gray, grid.H, grid.warped.shape[::-1], flags=cv2.INTER_CUBIC)
            flat, best = alignment(flat_view, *shape), alignment(grid.warped, *shape)
            as_flat = type(grid)(**{**grid.__dict__, "warped": flat_view, "bend": None})
            sides = np.linalg.norm(grid.corners - np.roll(grid.corners, 1, axis=0), axis=1)
            row.update({
                "cell_px": round(float(sides.mean()) / grid.cols, 1),
                "bent_paper": grid.bend is not None,
                "median_offset_flat": round(flat["median_offset"], 3),
                "max_offset_flat": round(flat["max_offset"], 3),
                "median_offset": round(best["median_offset"], 3),
                "max_offset": round(best["max_offset"], 3),
                "letters_flat": letter_accuracy(reader.read_grid(as_flat, words), truth),
                "letters": letter_accuracy(reader.read_grid(grid, words), truth),
                "ms": round(grid.timings["total_ms"], 1),
            })
        if path.name.startswith("snapshot_"):
            view = draw_grid_overlay(image, grid, True, label_pos=(20, 455))
            cv2.imwrite(str(OUT / "pictures" / f"{path.stem}.jpg"), view)
        rows.append(row)
    return rows


def pages_without_a_grid():
    """Things a camera may see that are not a word search."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        yield "blank page", np.full((720, 1280, 3), 200 + 15 * seed, np.uint8)
        yield "table top", make_background(720, 1280, rng)
        yield "random noise", rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
        text = np.full((720, 1280, 3), 240, np.uint8)
        for i in range(16):
            line = "".join(rng.choice(list("ETAOINSHRDLU ETAOIN "), 46))
            cv2.putText(text, line, (60, 70 + i * 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7 + 0.1 * seed, (10, 10, 10), 2)
        yield "text page", text
        framed = text.copy()
        cv2.rectangle(framed, (40, 25), (1240, 695), (0, 0, 0), 4)
        yield "text page with a frame", framed
        table = np.full((720, 1280, 3), 240, np.uint8)
        for i in range(8 + 2 * seed + 1):
            step = 600 // (8 + 2 * seed)
            cv2.line(table, (300, 60 + i * step), (300 + 600 // step * step, 60 + i * step), (0, 0, 0), 2)
            cv2.line(table, (300 + i * step, 60), (300 + i * step, 60 + 600 // step * step), (0, 0, 0), 2)
        yield "empty table", table


def rejection():
    detector = GridDetector()
    return [
        {"page": name, "wrongly_accepted": detect(image, detector) is not None, "reason": detector.last_reject_reason}
        for name, image in pages_without_a_grid()
    ]


def summarize(scenes, sample, pages):
    good = [r for r in scenes if r["size_correct"]]
    corner = [r["corner_error_px"] for r in good]
    centre = [r["centre_error_px"] for r in good]
    lines = ["T2 grid detection evaluation", ""]
    lines += ["1. Rendered 1280x720 scenes, 8x8 to 16x16, any rotation, tilt, noise, uneven light", ""]
    lines.append(f"Correct number of rows and columns: {len(good)} of {len(scenes)}")
    lines.append(f"Corner error: median {np.median(corner):.2f} px, largest {max(corner):.2f} px")
    lines.append(f"Cell centre error (mean per grid): median {np.median(centre):.2f} px, largest {max(centre):.2f} px")
    lines.append(f"Detection time: median {np.median([r['ms'] for r in scenes if r['ms'] != '']):.0f} ms")
    for r in scenes:
        if not r["size_correct"]:
            lines.append(f"  missed: {r['true_size']}x{r['true_size']}, cell {r['cell_px']} px, tilt {r['tilt']}, found {r['found_size']}")
    lines += ["", "2. The printed 10x10 sample: camera snapshots and prepared images", ""]
    lines.append(f"{'image':<40}{'size':>7}{'cell px':>9}{'bent':>6}{'offset flat':>13}{'offset':>8}{'letters flat':>14}{'letters':>9}")
    for r in sample:
        if r["found_size"] == "none":
            lines.append(f"{r['image']:<40}{'none':>7}")
            continue
        lines.append(
            f"{r['image']:<40}{r['found_size']:>7}{r['cell_px']:>9}{'yes' if r['bent_paper'] else 'no':>6}"
            f"{r['max_offset_flat']:>13.2f}{r['max_offset']:>8.2f}{r['letters_flat']:>14.0%}{r['letters']:>9.0%}"
        )
    lines += ["", "offset: largest distance between a letter and its cell centre, in cells.",
              "flat: with the homography alone, without the bent-paper correction.", ""]
    wrong = sum(r["wrongly_accepted"] for r in pages)
    lines.append(f"3. Pages without a grid: {wrong} of {len(pages)} wrongly accepted")
    return lines


def main():
    (OUT / "pictures").mkdir(parents=True, exist_ok=True)
    paths = snapshot_paths() + sorted((ROOT / "data" / "synthetic").glob("*.png"))
    scenes = rendered_scenes(0)  # Alone, so that its times are fair.
    with ProcessPoolExecutor(3) as pool:
        pages = pool.submit(rejection)
        sample = [row for part in pool.map(printed_sample, [[p] for p in paths]) for row in part]
        for part in pool.map(rendered_scenes, range(1, 6)):
            scenes += [{**row, "ms": ""} for row in part]
        pages = pages.result()
    scenes.sort(key=lambda r: (r["true_size"], r["seed"]))
    write_csv(OUT / "rendered_scenes.csv", scenes)
    write_csv(OUT / "printed_sample.csv", sample)
    write_csv(OUT / "pages_without_a_grid.csv", pages)
    write_summary(OUT / "summary.txt", summarize(scenes, sample, pages))


if __name__ == "__main__":
    main()
