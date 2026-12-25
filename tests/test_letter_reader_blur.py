"""T3 on small and blurred letters, unreadable grids, and invented words."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.detection import GridDetector
from ar_wordsearch.main import AppSession
from ar_wordsearch.preprocessing import apply_motion_blur, preprocess_image
from ar_wordsearch.recognition.confidence import CellReading
from ar_wordsearch.recognition.letter_reader import LetterReader, RecognitionResult
from ar_wordsearch.recognition.templates import blur_glyph, render_hershey
from ar_wordsearch.search.word_search import search_words
from ar_wordsearch.video.live_loop import FrameState
from tests.synthetic import LETTERS, render_scene

N = 12


@lru_cache(maxsize=1)
def _reader():
    return LetterReader()


def _grid(frame):
    prepared = preprocess_image(frame)
    return GridDetector().detect(prepared["gray_enhanced"], prepared["small_gray"])


def _truth(seed):
    rng = np.random.default_rng(seed)
    return np.array([[LETTERS[rng.integers(26)] for _ in range(N)] for _ in range(N)])


def _result(cells):
    """cells: rows of (letter, confidence, margin, second letter)."""
    readings = [
        [CellReading(r, c, a, conf, m, [(a, conf), (b, conf - m)]) for c, (a, conf, m, b) in enumerate(row)]
        for r, row in enumerate(cells)
    ]
    rows, cols = len(cells), len(cells[0])
    return RecognitionResult(0, False, rows, cols, readings, np.zeros((rows, cols, 2), int), [])


# --- accuracy ---


@pytest.mark.parametrize("scale, minimum", [(0.9, 0.97), (0.5, 0.88), (0.42, 0.80)])
@pytest.mark.parametrize("seed", [1, 2])
def test_letters_are_read_at_every_distance(scale, minimum, seed):
    frame, _ = render_scene(n=N, seed=seed, scale=scale, noise=4, blur=0.6)
    rec = _reader().read_grid(_grid(frame), (), orientation=(0, False))
    assert (rec.matrix == _truth(seed)).mean() >= minimum
    assert rec.reliable


def test_blur_glyph_closes_small_gaps_and_keeps_a_tight_crop():
    sharp = render_hershey("B", cv2.FONT_HERSHEY_SIMPLEX, 6)
    blurred = blur_glyph(sharp, 0.14)
    assert (blurred > 0).mean() > (sharp > 0).mean()
    assert blurred[0].any() and blurred[-1].any() and blurred[:, 0].any() and blurred[:, -1].any()


# --- unreadable grids ---


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_heavy_motion_blur_is_unreliable(seed):
    frame, _ = render_scene(n=N, seed=seed, scale=0.9)
    grid = _grid(apply_motion_blur(frame, 17, 30))
    assert grid is None or not _reader().read_grid(grid).reliable


def test_reliable_rule():
    mixed = [[(LETTERS[(r * 8 + c) % 26], 0.9, 0.01, "Z") for c in range(8)] for r in range(8)]
    same_unclear = [[("S", 0.9, 0.01, "B")] * 8 for _ in range(8)]
    same_clear = [[("S", 0.9, 0.20, "B")] * 8 for _ in range(8)]
    assert _result(mixed).reliable
    assert not _result(same_unclear).reliable
    assert _result(same_clear).reliable


def test_app_shows_no_result_for_an_unreadable_grid(capsys):
    frame, _ = render_scene(n=N, seed=1, scale=0.9)
    prepared = preprocess_image(apply_motion_blur(frame, 17, 30))
    session = AppSession()
    session._reader = _reader()
    for _ in range(8):
        # Marked sharp on purpose: the reader itself must refuse these letters.
        session.on_frame(FrameState(frame, prepared, True, 1.0, 0.0, 0.0, 0.0, 0.0))
    session.on_key(ord("r"), None)
    assert session.result.stats.n_recognitions > 0
    assert session.result.recognition is None
    assert session.t3_view is None
    assert capsys.readouterr().out.count("too blurred") == 1


# --- invented words ---


def _row_with(word_cells):
    row = list(word_cells) + [("Z", 0.95, 0.5, "Y")] * (8 - len(word_cells))
    return [row] + [[("Z", 0.95, 0.5, "Y")] * 8 for _ in range(7)]


@pytest.mark.parametrize("margin, status", [(0.02, "found_doubtful"), (0.045, "not_found")])
def test_short_word_needs_a_tied_candidate(margin, status):
    clear = [("R", 0.95, 0.5, "Y"), ("E", 0.95, 0.5, "Y")]
    rec = _result(_row_with(clear + [("O", 0.9, margin, "D")]))
    assert search_words(["RED"], rec)[0].status == status


def test_short_word_allows_one_substitution_and_long_word_two():
    doubt = [("O", 0.9, 0.01, "D"), ("F", 0.9, 0.01, "E")]
    assert search_words(["RED"], _result(_row_with([("R", 0.95, 0.5, "Y"), doubt[1], doubt[0]])))[0].status == "not_found"
    clear = [(ch, 0.95, 0.5, "Y") for ch in "GAR"]
    word = search_words(["GARDEN"], _result(_row_with(clear + doubt + [("N", 0.95, 0.5, "Y")])))[0]
    assert word.status == "found_doubtful" and len(word.corrections) == 2


def test_a_hand_over_some_letters_does_not_change_the_others():
    frame, _ = render_scene(n=N, seed=1, scale=0.9)
    grid = _grid(frame)
    size = grid.cell_size
    grid.warped = grid.warped.copy()
    grid.warped[:, : 3 * size] = 120
    before = _truth(1)[:, 3:]
    after = _reader().read_grid(grid, (), orientation=(0, False)).matrix[:, 3:]
    assert (after == before).mean() >= 0.97
