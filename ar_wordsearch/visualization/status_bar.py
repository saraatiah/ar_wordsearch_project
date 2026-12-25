"""T5 status bar on the camera frame: state, FPS, and every word in its colour."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from ar_wordsearch.search.word_search import WordResult
from ar_wordsearch.visualization.ar_overlay import word_colors

NOT_FOUND_COLOR = (150, 150, 150)
_TEXT = (255, 255, 255)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_PAD, _ROW = 12, 30


def draw_status_bar(
    frame: np.ndarray,
    state: str,
    state_color: Tuple[int, int, int],
    fps: float,
    words: Optional[Sequence[WordResult]],
    note: str = "",
) -> np.ndarray:
    """Draw the bar over the top of ``frame``, in place.

    Found words use the colour of their line, with ``?`` when they were found
    with doubt. Words that are not in the grid are grey and struck through.
    """
    width = frame.shape[1]
    scale = min(1.0, max(0.5, width / 1280)) * 0.65
    items = [(state, state_color, False), (f"{fps:.0f} FPS", _TEXT, False)]
    if note:
        items.append((note, (0, 165, 255), False))
    if words:
        unique = list({w.word: w for w in words}.values())
        items.append((f"{sum(w.found for w in unique)}/{len(unique)}", _TEXT, False))
        colors = word_colors(words)
        for w in unique:
            if w.found:
                text = w.word + ("" if w.status == "found" else " ?")
                items.append((text, colors[w.word], False))
            else:
                items.append((w.word, NOT_FOUND_COLOR, True))

    # Place the items first: the height depends on how many rows they need.
    placed, x, row = [], _PAD, 0
    for text, color, struck in items:
        w = cv2.getTextSize(text, _FONT, scale, 2)[0][0]
        if x > _PAD and x + w > width - _PAD:
            x, row = _PAD, row + 1
        placed.append((text, color, struck, x, 21 + row * _ROW, w))
        x += w + 22
    height = min(frame.shape[0], (row + 1) * _ROW)
    frame[:height] = cv2.convertScaleAbs(frame[:height], alpha=0.25)
    for text, color, struck, x, y, w in placed:
        cv2.putText(frame, text, (x, y), _FONT, scale, color, 2, cv2.LINE_AA)
        if struck:
            cv2.line(frame, (x, y - 6), (x + w, y - 6), color, 2, cv2.LINE_AA)
    return frame
