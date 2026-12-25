"""Task 7.4: voting and paper identity while in TRACK."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.detection import GridDetector
from ar_wordsearch.preprocessing import preprocess_image
from ar_wordsearch.recognition.confidence import CellReading
from ar_wordsearch.recognition.letter_reader import LetterReader, RecognitionResult
from ar_wordsearch.recognition.templates import LETTERS
from ar_wordsearch.tracking import IdentityLabel, Tracker, TrackingState
from ar_wordsearch.tracking import tracker as tracker_module
from ar_wordsearch.tracking.tracker import _IDENTITY_INTERVAL, _VOTE_INTERVAL
from tests.synthetic import render_scene
from tests.test_tracker_track import H, N, SMALL, W, TruthDetector, _view

GRAY = _view(np.eye(3))[0]
FLAT = np.full((H, W), 128, np.uint8)


def _letters(seed):
    return np.random.default_rng(seed).choice(list(LETTERS), (N, N))


PAPER, OTHER = _letters(1), _letters(2)
WORDS = ("".join(PAPER[0, :4]), "".join(PAPER[5, :4]))


def _rec(letters, conf=0.95):
    conf = np.broadcast_to(conf, (N, N))
    readings = [
        [
            CellReading(r, c, str(letters[r, c]), float(conf[r, c]), 0.5, [])
            if letters[r, c] in LETTERS
            else CellReading(r, c, "?", 0.0, 0.0, [], blank=True)
            for c in range(N)
        ]
        for r in range(N)
    ]
    return RecognitionResult(0, False, N, N, readings, np.zeros((N, N, 2), int), [])


class Reader:
    """Reads whatever the test currently puts in ``rec``."""

    def __init__(self):
        self.rec = _rec(PAPER)
        self.orientations = []

    def read_grid(self, grid, words=(), orientation=None):
        self.orientations.append(orientation)
        if isinstance(self.rec, Exception):
            raise self.rec
        return self.rec


def _tracking(first=None):
    tracker = Tracker(TruthDetector(), Reader(), WORDS)
    if first is not None:
        tracker._reader.rec = first
    for _ in range(5):
        result = tracker.update(GRAY, SMALL, True)
    assert result.state is TrackingState.TRACK
    return tracker


def _until_read(tracker):
    """Run still frames until one of them reads letters; return its result."""
    for _ in range(_IDENTITY_INTERVAL):
        result = tracker.update(GRAY, SMALL, True)
        if result.did_recognition:
            return result
    raise AssertionError("no read")


def _settled():
    tracker = _tracking()
    while tracker._voter.snapshot().n_frames < tracker._voter.config.window_size:
        _until_read(tracker)
    return tracker


def _with(letters, cell, letter):
    out = letters.copy()
    out[cell] = letter
    return out


def _other_letter(cell):
    return "A" if PAPER[cell] != "A" else "B"


# --- when to read ---


def test_reads_are_dense_until_votes_settle_then_rare():
    tracker = _tracking()
    reads = [i for i in range(1, 80) if tracker.update(GRAY, SMALL, True).did_recognition]
    settled = 4 * _VOTE_INTERVAL
    assert reads == [_VOTE_INTERVAL * i for i in (1, 2, 3, 4)] + [
        settled + _IDENTITY_INTERVAL,
        settled + 2 * _IDENTITY_INTERVAL,
    ]
    assert tracker._stats.n_recognitions == 1 + len(reads)


def test_first_read_is_free_and_later_reads_use_the_locked_orientation():
    tracker = _settled()
    assert tracker._reader.orientations == [None] + [(0, False)] * 4


def test_blurry_and_failed_frames_are_never_read():
    tracker = _tracking()
    for _ in range(3 * _VOTE_INTERVAL):
        assert tracker.update(GRAY, SMALL, False).did_recognition is False
    result = tracker.update(FLAT, SMALL, True)
    assert result.state is TrackingState.LOST
    assert result.did_recognition is False
    assert result.stats.n_recognitions == 1


def test_read_time_is_counted_separately():
    tracker = _tracking()
    before = tracker._stats.read_ms
    assert _until_read(tracker).stats.read_ms > before


# --- voting and search ---


def _count_searches(monkeypatch):
    calls = []
    real = tracker_module.search_words
    monkeypatch.setattr(
        tracker_module, "search_words", lambda *a: calls.append(a) or real(*a)
    )
    return calls


def test_unchanged_letters_are_not_searched_again(monkeypatch):
    calls = _count_searches(monkeypatch)
    tracker = _settled()
    _until_read(tracker)
    assert len(calls) == 1
    assert np.array_equal(tracker._recognition.matrix, PAPER)


def test_voting_corrects_a_misread_first_frame_and_finds_the_word(monkeypatch):
    calls = _count_searches(monkeypatch)
    wrong = _rec(_with(PAPER, (0, 1), _other_letter((0, 1))), 0.8)
    tracker = _tracking(first=wrong)
    assert not tracker._word_results[0].found
    tracker._reader.rec = _rec(PAPER)
    for _ in range(3):
        result = _until_read(tracker)
    assert np.array_equal(result.recognition.matrix, PAPER)
    assert result.words[0].status == "found"
    assert np.array_equal(tracker._identity._matrix, PAPER)
    assert len(calls) == 2


def test_one_wrong_read_does_not_change_letters():
    tracker = _settled()
    tracker._reader.rec = _rec(_with(PAPER, (0, 1), _other_letter((0, 1))))
    result = _until_read(tracker)
    assert np.array_equal(result.recognition.matrix, PAPER)
    assert result.words[0].status == "found"


def _under_hand():
    """25% of the cells return other letters at the confidence a hand gives."""
    letters, conf = PAPER.copy(), np.full((N, N), 0.95)
    letters[:5, :5] = np.where(PAPER[:5, :5] == "I", "L", "I")
    conf[:5, :5] = 0.55
    return _rec(letters, conf)


def test_resting_hand_never_changes_letters_or_paper():
    tracker = _settled()
    tracker._reader.rec = _under_hand()
    for _ in range(6):
        result = _until_read(tracker)
        assert result.state is TrackingState.TRACK
        assert result.identity.label is IdentityLabel.UNCERTAIN
        assert np.array_equal(result.recognition.matrix, PAPER)


def test_letters_hidden_at_first_read_are_filled_in_later():
    tracker = _tracking(first=_under_hand())
    assert not tracker._word_results[0].found
    tracker._reader.rec = _rec(PAPER)
    for _ in range(4):
        result = _until_read(tracker)
    assert np.array_equal(result.recognition.matrix, PAPER)
    assert result.words[0].status == "found"
    assert result.identity.label is IdentityLabel.SAME


@pytest.mark.parametrize("bad", [cv2.error("x"), _rec(np.full((N, N), "?"))])
def test_unusable_read_changes_nothing(bad):
    tracker = _settled()
    before = (tracker._recognition, tracker._vote, tracker._word_results)
    tracker._reader.rec = bad
    result = _until_read(tracker)
    assert result.state is TrackingState.TRACK
    now = (tracker._recognition, tracker._vote, tracker._word_results)
    assert all(a is b for a, b in zip(before, now))


# --- paper identity ---


def test_same_paper_is_reported_same():
    assert _until_read(_settled()).identity.label is IdentityLabel.SAME


def test_replaced_paper_restarts_at_lock_and_is_read_fresh():
    tracker = _settled()
    tracker._reader.rec = _rec(OTHER)
    first = _until_read(tracker)
    assert first.state is TrackingState.TRACK
    assert first.identity.label is IdentityLabel.DIFFERENT
    assert np.array_equal(first.recognition.matrix, PAPER)

    second = tracker.update(GRAY, SMALL, True)
    assert second.state is TrackingState.LOCK
    assert second.did_recognition is True
    assert second.identity.label is IdentityLabel.DIFFERENT
    assert (second.grid, second.recognition, second.words, second.vote) == (None,) * 4

    for _ in range(4):
        result = tracker.update(GRAY, SMALL, True)
    assert result.state is TrackingState.TRACK
    assert np.array_equal(result.recognition.matrix, OTHER)
    assert result.identity is None
    assert tracker._reader.orientations[-1] is None


@pytest.mark.parametrize("between", [_rec(PAPER), cv2.error("x")])
def test_replacement_needs_two_different_reads_in_a_row(between):
    tracker = _settled()
    tracker._reader.rec = _rec(OTHER)
    _until_read(tracker)
    tracker._reader.rec = between
    assert tracker.update(GRAY, SMALL, True).did_recognition is True
    # The suspicion is gone: back to rare reads, and one more is not enough.
    assert tracker.update(GRAY, SMALL, True).did_recognition is False
    tracker._reader.rec = _rec(OTHER)
    assert _until_read(tracker).state is TrackingState.TRACK


# --- real T1 + T2 + T3 ---


def _real_tracking(frame):
    tracker = Tracker(GridDetector(), LetterReader())
    for _ in range(20):
        result = _real_update(tracker, frame)
    assert result.state is TrackingState.TRACK
    return tracker


def _real_update(tracker, frame):
    prepared = preprocess_image(frame)
    return tracker.update(prepared["gray_enhanced"], prepared["small_gray"], True)


def _scene(seed):
    frame, truth = render_scene(n=N, W=W, H=H, scale=0.8, seed=seed)
    return frame, truth["inner_quad"].astype(np.float32)


def test_real_hand_over_a_quarter_of_the_letters_changes_nothing(monkeypatch):
    monkeypatch.setattr(tracker_module, "_IDENTITY_INTERVAL", 3)
    frame, (tl, tr, br, bl) = _scene(3)
    tracker = _real_tracking(frame)
    letters = tracker._recognition.matrix
    skin = np.random.default_rng(0).normal(0, 1, frame.shape)
    skin = cv2.GaussianBlur(skin, (0, 0), 3) * 280 + (110, 140, 190)
    n_votes = tracker._voter.snapshot().n_frames
    for i in range(30):
        cover = 0.25 * min(1.0, (i + 1) / 10)
        hand = np.array([tl, tl + cover * (tr - tl), bl + cover * (br - bl), bl])
        mask = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.int32(hand), 255)
        view = frame.copy()
        view[mask > 0] = np.clip(skin, 0, 255).astype(np.uint8)[mask > 0]
        result = _real_update(tracker, view)
        assert result.state is TrackingState.TRACK, result.reason
    assert tracker._voter.snapshot().n_frames >= n_votes + 8
    assert (result.recognition.matrix == letters).mean() >= 0.97


def _two_papers(turned=False):
    """Two puzzles lying in exactly the same place, the second maybe upside down."""
    frame, quad = _scene(3)
    other, other_quad = _scene(4)
    if turned:
        other_quad = np.roll(other_quad, 2, axis=0)
    onto = cv2.getPerspectiveTransform(other_quad, quad)
    other = cv2.warpPerspective(other, onto, (W, H), borderMode=cv2.BORDER_REPLICATE)
    return frame, other, quad


@pytest.mark.parametrize("turned", [False, True])
def test_real_paper_slid_over_the_old_one_is_replaced(turned):
    frame, other, quad = _two_papers(turned)
    tracker = _real_tracking(frame)
    old = tracker._recognition.matrix
    (tl, tr), states = quad[:2], []
    for i in range(45):
        edge = int(tl[0] + min(1.0, (i + 1) / 25) * (tr[0] - tl[0])) + 1
        view = frame.copy()
        view[:, :edge] = other[:, :edge]
        if i >= 25:
            view = other
        result = _real_update(tracker, view)
        states.append(result.state)
    assert TrackingState.LOST not in states
    assert TrackingState.LOCK in states
    assert result.state is TrackingState.TRACK
    assert (result.recognition.matrix == old).mean() < 0.3


def test_real_paper_swapped_between_two_frames_is_lost_not_kept():
    frame, other, _ = _two_papers()
    result = _real_update(_real_tracking(frame), other)
    assert result.state is TrackingState.LOST
    assert result.validation.reason.startswith("letter_mismatch")
