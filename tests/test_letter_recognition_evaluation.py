"""T3 letter reader: templates, NCC, top-3, orientation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.grid.detection import GridDetector
from ar_wordsearch.preprocessing import preprocess_image
from ar_wordsearch.recognition.confidence import FEATURE_NAMES, confusion_matrix
from ar_wordsearch.recognition.letter_reader import LetterReader
from ar_wordsearch.recognition.templates import (
    LETTERS,
    extract_letter,
    normalize_glyph,
    render_cell,
    render_hershey,
    unit_rows,
)
from ar_wordsearch.search.word_search import load_words, search_words

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"
WORDS = Path(__file__).resolve().parent.parent / "words.txt"


class FakeGrid:
    def __init__(self, warped, cs=64):
        self.warped, self.cell_size = warped, cs
        self.rows, self.cols = warped.shape[0] // cs, warped.shape[1] // cs

    def cell_image(self, r, c, margin=0.0):
        cs = self.cell_size
        return self.warped[r * cs:(r + 1) * cs, c * cs:(c + 1) * cs]


def test_ncc_matches_opencv_match_template():
    up = normalize_glyph(render_hershey("E", cv2.FONT_HERSHEY_SIMPLEX, 3))
    cell = normalize_glyph(render_hershey("E", cv2.FONT_HERSHEY_DUPLEX, 3))
    cv_val = float(cv2.matchTemplate(cell, up, cv2.TM_CCOEFF_NORMED)[0, 0])
    my_val = float((unit_rows(cell.ravel()) * unit_rows(up.ravel())).sum())
    assert abs(cv_val - my_val) < 1e-4


def test_extract_and_normalize():
    crop = extract_letter(render_cell("Q", np.random.RandomState(0), None))
    assert crop is not None
    norm = normalize_glyph(crop)
    assert norm.shape == (32, 32)


def test_reader_templates_and_top3():
    reader = LetterReader(ttf_fonts=(), use_features=True)
    assert reader.templates.shape[1] == 26
    assert len(reader.font_names) >= 4
    rng = np.random.RandomState(1)
    reads = reader.classify_cells([render_cell(ch, rng, None) for ch in "OQDILUV"])
    assert all(len(c.candidates) == 3 and c.letter == c.candidates[0][0] and 0 <= c.confidence <= 1 for c in reads)
    assert "holes" in FEATURE_NAMES and "aspect" in FEATURE_NAMES


def _neat_cell(ch: str, cs: int = 64) -> np.ndarray:
    img = np.full((cs, cs), 255, np.uint8)
    scale = cs / 42.0
    (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(img, ch, ((cs - tw) // 2, (cs + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, 2, cv2.LINE_AA)
    return img


def test_orientation_by_word_count():
    words = ["CAMERA", "PIXEL", "KERNEL", "FILTER"]
    reader = LetterReader(ttf_fonts=(), use_features=True)
    rows, cols = 6, 8
    grid_letters = np.full((rows, cols), "X")
    for i, w in enumerate(words):
        for k, ch in enumerate(w):
            grid_letters[i, k] = ch
    tiles = np.vstack([
        np.hstack([_neat_cell(grid_letters[r, c]) for c in range(cols)])
        for r in range(rows)
    ])
    rec = reader.read_grid(FakeGrid(np.ascontiguousarray(np.rot90(tiles, 1))), words)
    assert rec.rotation_deg == 90
    found = sum(1 for x in search_words(words, rec) if x.found)
    assert found >= 3


def test_t1_t2_t3_on_printed_sample():
    image = cv2.imread(str(SAMPLES / "example_1.png"))
    assert image is not None
    prepared = preprocess_image(image)
    grid = GridDetector().detect(prepared["gray_enhanced"], prepared["small_gray"])
    assert grid is not None
    words = load_words(str(WORDS))
    rec = LetterReader(ttf_fonts=(), use_features=True).read_grid(grid, words)
    results = search_words(words, rec)
    assert rec.rows >= 8 and rec.cols >= 8
    assert rec.matrix.shape == (rec.rows, rec.cols)
    present = [r for r in results if r.found]
    assert len(present) >= 1
    cm = confusion_matrix(["A", "B"], [rec.matrix[0, 0], rec.matrix[0, 1]])
    assert cm.shape == (26, 26)
