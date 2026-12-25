"""The T1 comparisons change only what they claim to change."""

from __future__ import annotations

import cv2
import numpy as np

from ar_wordsearch.evaluation.ground_truth import ROOT, letter_accuracy, load_letters
from ar_wordsearch.evaluation.variants import read_image, read_thresholded
from ar_wordsearch.grid.detection import GridDetector
from ar_wordsearch.recognition.letter_reader import LetterReader
from experiments.evaluate_preprocessing import uneven_light


def test_uneven_light_darkens_one_side_only():
    page = np.full((20, 100), 200, np.uint8)
    dark = uneven_light(page, 0.5)
    assert dark[0, 0] == 200
    assert dark[0, -1] == 100


def test_reading_a_thresholded_image_keeps_the_given_grid():
    image = cv2.imread(str(ROOT / "data" / "synthetic" / "01_straight.png"))
    reader, truth = LetterReader(), load_letters()
    grid, rec = read_image(image, GridDetector(), reader)
    before = grid.warped.copy()
    assert letter_accuracy(rec, truth) == 1.0
    assert letter_accuracy(read_thresholded(image, grid, reader, "adaptive_gaussian"), truth) >= 0.95
    assert np.array_equal(grid.warped, before)
