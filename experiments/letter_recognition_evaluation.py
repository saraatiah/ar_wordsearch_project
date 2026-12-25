"""T3 measurements: snapshots, confusion matrix, error analysis, second feature, search.

    python -m experiments.letter_recognition_evaluation

Writes CSV files, figures and ``summary.txt`` to ``results/letter_recognition_evaluation``.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from ar_wordsearch.evaluation.ground_truth import ROOT, letter_accuracy, load_letters, snapshot_paths
from ar_wordsearch.evaluation.variants import read_image
from ar_wordsearch.grid.detection import GridDetector
from ar_wordsearch.recognition.confidence import confusion_matrix, confusion_png, shape_features, top_confusions
from ar_wordsearch.recognition.letter_reader import LetterReader
from ar_wordsearch.recognition.templates import LETTERS, render_cell
from ar_wordsearch.search.word_search import load_words, search_exact, search_words
from experiments.common import RESULTS, pick, write_csv, write_summary

OUT = RESULTS / "letter_recognition_evaluation"
WORDS = load_words(str(ROOT / "words.txt"))
TRUTH = load_letters()
# Fonts that are not among the templates of LetterReader.
OTHER_FONTS = ("calibrib.ttf", "consolab.ttf", "courbd.ttf", "georgiab.ttf", "timesbd.ttf", "trebucbd.ttf")
CELL_SIZES = (12, 16, 20, 24, 32, 48)
REPEATS = 4
# Common words that are not in the sample grid: finding one is a false alarm.
ABSENT_WORDS = (
    "ROBOT TREE HOUSE IMAGE SCREEN BLUR LENS PHOTO COLOR LIGHT SHADOW PAPER LETTER SEARCH "
    "TRACK FRAME VIDEO MODEL POINT ANGLE NOISE GRID WORD LINE CELL SCALE WARP PLANE RED SIDE"
).split()


def snapshot_reads(features):
    """One row per snapshot, plus every wrongly read cell with its picture."""
    detector, reader = GridDetector(), LetterReader(use_features=features)
    rows, errors = [], []
    present = [w for w in WORDS if search_exact(w, TRUTH)]
    absent = [w for w in ABSENT_WORDS if not search_exact(w, TRUTH)]
    for path in snapshot_paths():
        grid, rec = read_image(cv2.imread(str(path)), detector, reader, WORDS)
        same_size = rec is not None and rec.matrix.shape == TRUTH.shape
        found = {r.word: r.status for r in search_words(present + absent, rec)} if rec else {}
        rows.append({
            "image": path.name,
            "second_feature": features,
            "rotation_deg": rec.rotation_deg if rec else "",
            "letters_correct": letter_accuracy(rec, TRUTH),
            "mean_confidence": round(float(rec.confidence_map.mean()), 3) if rec else "",
            "words_exact": sum(found.get(w) == "found" for w in present),
            "words_doubtful": sum(found.get(w) == "found_doubtful" for w in present),
            "words_in_grid": len(present),
            "missed_words": " ".join(w for w in present if found.get(w, "not_found") == "not_found"),
            "false_words": " ".join(w for w in absent if found.get(w, "not_found") != "not_found"),
            "absent_words_tried": len(absent),
            "letters": "/".join(rec.letters) if rec else "",
        })
        if same_size:
            upright, cs = rec.upright_warped(grid), grid.cell_size
            for r, c in np.argwhere(rec.matrix != TRUTH):
                cell = rec.readings[r][c]
                errors.append({
                    "source": path.name, "row": int(r), "col": int(c), "true": TRUTH[r, c],
                    "read": cell.letter, "confidence": round(cell.confidence, 3),
                    "margin": round(cell.margin, 3), "top3": cell.top3_text(),
                    "true_letter_rank": _rank(cell, TRUTH[r, c]),
                    "crop": upright[r * cs:(r + 1) * cs, c * cs:(c + 1) * cs],
                })
    return rows, errors


def _rank(cell, letter):
    names = [name for name, _ in cell.candidates]
    return names.index(letter) + 1 if letter in names else "not in top 3"


def other_fonts(features):
    """Single letters in fonts the reader has no templates for, at several sizes."""
    reader, rows, errors = LetterReader(use_features=features), [], []
    fonts = [f for f in (os.path.join("C:/Windows/Fonts", name) for name in OTHER_FONTS) if os.path.exists(f)]
    for size in CELL_SIZES:
        for font in fonts:
            rng = np.random.RandomState(size)
            truth = list(LETTERS) * REPEATS
            cells = []
            for ch in truth:
                small = cv2.resize(render_cell(ch, rng, font), (size, size), interpolation=cv2.INTER_AREA)
                cells.append(cv2.resize(small, (64, 64), interpolation=cv2.INTER_CUBIC))
            for ch, cell, got in zip(truth, cells, reader.classify_cells(cells)):
                rows.append({
                    "font": os.path.basename(font), "cell_px": size, "second_feature": features,
                    "true": ch, "read": got.letter, "confidence": round(got.confidence, 3),
                    "margin": round(got.margin, 3), "true_letter_rank": _rank(got, ch),
                })
                if got.letter != ch:
                    errors.append({**rows[-1], "top3": got.top3_text(), "crop": cell})
    return rows, errors


def shape_note(crop):
    """The visible shape: what a person would check first."""
    ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    ys, xs = np.nonzero(ink)
    holes, aspect = shape_features(ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1])[:2]
    return f"holes={int(holes)} aspect={aspect:.2f}"


def error_sheet(errors, path):
    tiles = []
    for e in errors:
        tile = np.full((130, 150, 3), 255, np.uint8)
        tile[5:101, 27:123] = cv2.cvtColor(cv2.resize(e["crop"], (96, 96)), cv2.COLOR_GRAY2BGR)
        cv2.putText(tile, f"{e['true']} read as {e['read']}", (14, 121), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 180), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % 6:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [cv2.hconcat(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    cv2.imwrite(str(path), cv2.vconcat(rows))


def accuracy(rows, **where):
    chosen = [r for r in rows if all(r[k] == v for k, v in where.items())]
    return float(np.mean([r["true"] == r["read"] for r in chosen]))


def summarize(shots, letters, shot_errors, pairs):
    lines = ["T3 letter recognition and word search evaluation", ""]
    lines += ["1. Ten camera snapshots of the printed 10x10 sample", ""]
    lines.append(f"{'image':<40}{'turn':>5}{'letters':>9}{'exact':>7}{'doubtful':>10}{'false':>7}  missed")
    main_rows = [r for r in shots if not r["second_feature"]]
    for r in main_rows:
        lines.append(
            f"{r['image']:<40}{r['rotation_deg']:>5}{r['letters_correct']:>9.0%}{r['words_exact']:>7}"
            f"{r['words_doubtful']:>10}{len(r['false_words'].split()):>7}  {r['missed_words'] or '-'}"
        )
    total = sum(r["words_in_grid"] for r in main_rows)
    hits = sum(r["words_exact"] + r["words_doubtful"] for r in main_rows)
    tried = sum(r["absent_words_tried"] for r in main_rows)
    false = sum(len(r["false_words"].split()) for r in main_rows)
    lines += ["", f"Letters: {np.mean(pick(main_rows, 'letters_correct')):.1%}   Words: {hits} of {total}"
                  f"   Absent words wrongly found: {false} of {tried}"]
    lines += ["", f"2. Letters in {len({r['font'] for r in letters})} fonts without templates, by cell size", ""]
    lines.append(f"{'cell px':<10}{'templates only':>16}{'+ second feature':>18}{'true letter in top 3':>22}")
    for size in CELL_SIZES:
        plain = [r for r in letters if r["cell_px"] == size and not r["second_feature"]]
        top3 = np.mean([r["true_letter_rank"] != "not in top 3" for r in plain])
        lines.append(
            f"{size:<10}{accuracy(plain):>16.1%}"
            f"{accuracy(letters, cell_px=size, second_feature=True):>18.1%}{top3:>22.1%}"
        )
    with_features = np.mean([r["letters_correct"] for r in shots if r["second_feature"]])
    lines += ["", f"Snapshots with the second feature: {with_features:.1%} of the letters"]
    lines += ["", "3. Most confused pairs (fonts without templates, all sizes)", ""]
    lines += [f"  {a} read as {b}: {n}" for a, b, n in pairs]
    lines += ["", "4. Errors on the snapshots (see error_analysis.csv and errors.png)", ""]
    lines += [
        f"  {e['source']} ({e['row']},{e['col']}): {e['true']} read as {e['read']}, top 3 {e['top3']}"
        for e in shot_errors
    ]
    return lines


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        shot_jobs = [pool.submit(snapshot_reads, f) for f in (False, True)]
        font_jobs = [pool.submit(other_fonts, f) for f in (False, True)]
        shot_parts = [job.result() for job in shot_jobs]
        font_parts = [job.result() for job in font_jobs]
    shots = shot_parts[0][0] + shot_parts[1][0]
    letters = font_parts[0][0] + font_parts[1][0]
    shot_errors, font_errors = shot_parts[0][1], font_parts[0][1]

    plain = font_parts[0][0]
    cm = confusion_matrix([r["true"] for r in plain], [r["read"] for r in plain])
    confusion_png(cm, str(OUT / "confusion_matrix.png"))
    write_csv(OUT / "confusion_matrix.csv", [{"true": a, **dict(zip(LETTERS, map(int, cm[i])))} for i, a in enumerate(LETTERS)])
    write_csv(OUT / "snapshots.csv", shots)
    write_csv(OUT / "other_fonts.csv", letters)

    # One example of each confused pair, at the largest size where it happens.
    examples = {}
    for e in sorted(font_errors, key=lambda e: -e["cell_px"]):
        examples.setdefault((e["true"], e["read"]), e)
    chosen = shot_errors + [
        {"source": f"{e['font']} at {e['cell_px']} px", **e} for e in list(examples.values())[:13]
    ]
    error_sheet(chosen, OUT / "errors.png")
    keys = ("source", "true", "read", "confidence", "margin", "true_letter_rank", "top3")
    write_csv(OUT / "error_analysis.csv", [{**{k: e[k] for k in keys}, "shape": shape_note(e["crop"])} for e in chosen])
    write_summary(OUT / "summary.txt", summarize(shots, letters, shot_errors, top_confusions(cm, 10)))


if __name__ == "__main__":
    main()
