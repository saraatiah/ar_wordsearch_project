"""The sample's true letters and the accuracy measure used in the experiments."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ar_wordsearch.evaluation.ground_truth import ROOT, letter_accuracy, load_letters, snapshot_paths
from ar_wordsearch.search.word_search import load_words, search_exact


def test_sample_letters_hold_every_listed_word_except_robot():
    letters = load_letters()
    assert letters.shape == (10, 10)
    missing = [w for w in load_words(str(ROOT / "words.txt")) if not search_exact(w, letters)]
    assert missing == ["ROBOT"]


def test_uneven_rows_are_refused(tmp_path):
    path = tmp_path / "letters.txt"
    path.write_text("ABC\nAB\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_letters(path)


def test_letter_accuracy():
    truth = load_letters()
    read = truth.copy()
    read[0, 0] = "Z"
    assert letter_accuracy(SimpleNamespace(matrix=read), truth) == pytest.approx(0.99)
    assert letter_accuracy(SimpleNamespace(matrix=np.array([["A"]])), truth) == 0.0
    assert letter_accuracy(None, truth) == 0.0


def test_every_snapshot_is_described_in_the_live_testing_log():
    log = (ROOT / "results" / "live_testing_log.csv").read_text(encoding="utf-8-sig")
    paths = snapshot_paths()
    assert len(paths) == 10
    assert all(path.name in log for path in paths)
