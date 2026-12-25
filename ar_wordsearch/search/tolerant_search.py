"""Retry exact misses by substituting low-confidence top-3 candidates only."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from ar_wordsearch.grid.cell_map import DIRECTIONS
from ar_wordsearch.recognition.confidence import CellReading
from ar_wordsearch.search.word_search import DIR_NAMES, Placement, WordResult


# Short words turn up by chance once letters may be replaced: in our tests every
# invented word had at most 4 letters. They get one substitution, and only by a
# candidate that is practically tied with the letter that was read.
SHORT_WORD = 4
SHORT_WORD_MAX_GAP = 0.03


def search_tolerant(
    word: str,
    readings: List[List[CellReading]],
    doubtful: Sequence[Tuple[int, int]],
    max_sub: int = 2,
) -> Optional[WordResult]:
    R, C = len(readings), len(readings[0])
    L = len(word)
    dset = set(doubtful)
    max_gap = float("inf")
    if L <= SHORT_WORD:
        max_sub, max_gap = min(max_sub, 1), SHORT_WORD_MAX_GAP
    best = None
    for r in range(R):
        for c in range(C):
            for (dr, dc), name in zip(DIRECTIONS, DIR_NAMES):
                er, ec = r + dr * (L - 1), c + dc * (L - 1)
                if not (0 <= er < R and 0 <= ec < C):
                    continue
                subs, cost, ok = [], 0.0, True
                for i, ch in enumerate(word):
                    cell = (r + dr * i, c + dc * i)
                    rd = readings[cell[0]][cell[1]]
                    if rd.letter == ch:
                        cost += 1.0 - rd.confidence
                        continue
                    cand = dict(rd.candidates)
                    allowed = ch in cand and rd.confidence - cand[ch] <= max_gap
                    if cell in dset and allowed and len(subs) < max_sub:
                        subs.append((cell, rd.letter, ch))
                        cost += 1.0 - cand[ch]
                    else:
                        ok = False
                        break
                if ok and subs:
                    key = (len(subs), cost)
                    if best is None or key < best[0]:
                        cells = [(r + dr * i, c + dc * i) for i in range(L)]
                        best = (
                            key,
                            WordResult(word, "found_doubtful", [Placement((r, c), name, cells)], subs),
                        )
    return best[1] if best else None
