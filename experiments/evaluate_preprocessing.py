"""T1 measurements: denoising filters, thresholds under uneven light, motion blur.

    python -m experiments.evaluate_preprocessing

Writes CSV files, figures and ``summary.txt`` to ``results/preprocessing_evaluation``.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from ar_wordsearch.evaluation.ground_truth import ROOT, letter_accuracy, load_letters, snapshot_paths
from ar_wordsearch.evaluation.variants import THRESHOLDS, detect, read_image, read_thresholded
from ar_wordsearch.grid.detection import GridDetector
from ar_wordsearch.metrics import measure_time, psnr
from ar_wordsearch.preprocessing import (
    add_gaussian_noise,
    apply_motion_blur,
    denoise_image,
    normalize_illumination,
    to_grayscale,
)
from ar_wordsearch.recognition.letter_reader import LetterReader
from ar_wordsearch.search.word_search import load_words
from ar_wordsearch.validation.live_testing import QualityGate
from experiments.common import RESULTS, pick, write_csv, write_summary

OUT = RESULTS / "preprocessing_evaluation"
FILTERS = ("none", "gaussian", "median", "bilateral")
NOISE = (0, 10, 20, 30)
SHADOWS = (0.0, 0.3, 0.6, 0.8)
BLUR = (0, 3, 5, 7, 9, 11, 15, 21)
WORDS = load_words(str(ROOT / "words.txt"))
TRUTH = load_letters()


def uneven_light(gray, strength):
    """Darken the image smoothly from left to right by up to ``strength``."""
    ramp = 1 - strength * np.linspace(0, 1, gray.shape[1], dtype=np.float32)
    return np.clip(gray * ramp, 0, 255).astype(np.uint8)


def filter_times():
    """Median milliseconds per filter on a 1280x720 image."""
    full = cv2.imread(str(ROOT / "data" / "synthetic" / "01_straight.png"), cv2.IMREAD_GRAYSCALE)
    return {f: measure_time(lambda g: denoise_image(g, f), full)["median"] for f in FILTERS}


def compare_filters(photos, detector, reader, times):
    rows = []
    for name, image in photos:
        clean = to_grayscale(image)
        for sigma in NOISE:
            noisy = add_gaussian_noise(clean, sigma, np.random.default_rng(sigma)) if sigma else clean
            for method in FILTERS:
                _, rec = read_image(noisy, detector, reader, WORDS, method)
                rows.append({
                    "image": name,
                    "noise_sigma": sigma,
                    "filter": method,
                    # Without added noise there is no cleaner image to compare with.
                    "psnr_db": round(psnr(clean, denoise_image(noisy, method)), 2) if sigma else "",
                    "letters_correct": letter_accuracy(rec, TRUTH),
                    "ms_1280x720": round(times[method], 3),
                })
    return rows


def compare_thresholds(photos, detector, reader):
    rows = []
    for name, image in photos:
        grid = detect(image, detector)
        for strength in SHADOWS:
            raw = uneven_light(to_grayscale(image), strength)
            for normalized, gray in ((False, raw), (True, normalize_illumination(raw))):
                for method, threshold in THRESHOLDS.items():
                    rec = read_thresholded(gray, grid, reader, method, WORDS) if grid else None
                    rows.append({
                        "image": name,
                        "shadow": strength,
                        "background_normalization": normalized,
                        "threshold": method,
                        "ink_percent": round(100 * float((threshold(gray) > 0).mean()), 2),
                        "letters_correct": letter_accuracy(rec, TRUTH),
                    })
    return rows


def motion_blur(photos, detector, reader):
    rows = []
    for name, image in photos:
        for size in BLUR:
            for angle in (0, 45, 90) if size else (0,):
                gate = QualityGate()
                sharp = gate.update(to_grayscale(image))[1]
                blurred = apply_motion_blur(image, size, angle) if size else image
                accepted, score = gate.update(to_grayscale(blurred))
                _, rec = read_image(blurred, detector, reader, WORDS)
                rows.append({
                    "image": name,
                    "kernel_px": size,
                    "angle_deg": angle,
                    "psnr_db": round(psnr(image, blurred), 2) if size else "",
                    "sharpness_ratio": round(score / sharp, 3),
                    "accepted_by_quality_gate": accepted,
                    "letters_correct": letter_accuracy(rec, TRUTH),
                    "read_is_reliable": bool(rec is not None and rec.reliable),
                })
    return rows


def label(image, text):
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (255, 255, 255), -1)
    cv2.putText(out, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 1, cv2.LINE_AA)
    return out


def figures(image):
    gray = to_grayscale(image)
    noisy = add_gaussian_noise(gray, 20, np.random.default_rng(20))
    part = np.s_[100:400, 180:460]  # Part of the page, so that the noise is visible.
    views = [label(noisy[part], "noise sigma 20")]
    views += [label(denoise_image(noisy, m)[part], m) for m in FILTERS[1:]]
    cv2.imwrite(str(OUT / "filters.png"), cv2.hconcat(views))
    dark = uneven_light(gray, 0.8)
    tops = [label(dark, "shadow 0.8")] + [label(cv2.bitwise_not(t(dark)), n) for n, t in THRESHOLDS.items()]
    flat = normalize_illumination(dark)
    lows = [label(flat, "background normalized")]
    lows += [label(cv2.bitwise_not(t(flat)), n) for n, t in THRESHOLDS.items()]
    grid = cv2.vconcat([cv2.hconcat(tops), cv2.hconcat(lows)])
    cv2.imwrite(str(OUT / "thresholds.png"), cv2.resize(grid, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))


def mean(values):
    return float(np.mean([v for v in values if v != ""]))


def summarize(filters, thresholds, blur):
    lines = ["T1 preprocessing evaluation (10 real snapshots, 640x480)", ""]
    lines += ["1. Filters: PSNR in dB / letters read correctly, for added noise", ""]
    lines.append(f"{'filter':<12}{'ms at 720p':>11}" + "".join(f"{'sigma ' + str(s):>16}" for s in NOISE))
    for m in FILTERS:
        cells = ""
        for s in NOISE:
            db = f"{mean(pick(filters, 'psnr_db', filter=m, noise_sigma=s)):.1f}" if s else "-"
            cells += f"{db + ' / ' + format(mean(pick(filters, 'letters_correct', filter=m, noise_sigma=s)), '.1%'):>16}"
        lines.append(f"{m:<12}{pick(filters, 'ms_1280x720', filter=m)[0]:>11.2f}{cells}")
    lines += ["", "2. Thresholds: letters read correctly under a synthetic side shadow", ""]
    lines.append(f"{'threshold':<20}{'normalized':>11}" + "".join(f"{'shadow ' + str(s):>12}" for s in SHADOWS))
    for normalized in (False, True):
        for t in THRESHOLDS:
            cells = "".join(
                f"{mean(pick(thresholds, 'letters_correct', threshold=t, shadow=s, background_normalization=normalized)):>12.1%}"
                for s in SHADOWS
            )
            lines.append(f"{t:<20}{'yes' if normalized else 'no':>11}{cells}")
    lines += ["", "3. Synthetic motion blur (mean of 0, 45 and 90 degrees)", ""]
    lines.append(f"{'kernel px':<11}{'PSNR':>7}{'sharpness':>11}{'gate accepts':>14}{'letters':>9}{'reliable':>10}")
    for size in BLUR:
        got = {k: pick(blur, k, kernel_px=size) for k in blur[0]}
        db = f"{mean(got['psnr_db']):.1f}" if size else "-"
        lines.append(
            f"{size:<11}{db:>7}{mean(got['sharpness_ratio']):>11.0%}{mean(got['accepted_by_quality_gate']):>14.0%}"
            f"{mean(got['letters_correct']):>9.1%}{mean(got['read_is_reliable']):>10.0%}"
        )
    lines += ["", "sharpness: compared with the same snapshot without blur."]
    return lines


def one_photo(path, times):
    """All three experiments on one snapshot."""
    photo = [(path.name, cv2.imread(str(path)))]
    tools = GridDetector(), LetterReader()
    return (
        compare_filters(photo, *tools, times),
        compare_thresholds(photo, *tools),
        motion_blur(photo, *tools),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = snapshot_paths()
    times = filter_times()  # Before the other processes start, to keep it fair.
    with ProcessPoolExecutor(3) as pool:
        parts = list(pool.map(one_photo, paths, [times] * len(paths)))
    filters, thresholds, blur = ([row for part in parts for row in part[i]] for i in range(3))
    write_csv(OUT / "filters.csv", filters)
    write_csv(OUT / "thresholds.csv", thresholds)
    write_csv(OUT / "motion_blur.csv", blur)
    figures(cv2.imread(str(paths[0])))
    write_summary(OUT / "summary.txt", summarize(filters, thresholds, blur))


if __name__ == "__main__":
    main()
