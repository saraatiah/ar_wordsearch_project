"""Exact 8-direction word search, including repeats, crossings, and palindromes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ar_wordsearch.grid.cell_map import DIRECTIONS

DIR_NAMES = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def clean_word(w: str) -> str:
    return "".join(ch for ch in w.upper() if "A" <= ch <= "Z")


def load_words(path: str) -> List[str]:
    words = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            word = clean_word(stripped)
            if word:
                words.append(word)
    return words


@dataclass
class Placement:
    start: Tuple[int, int]
    direction: str
    cells: List[Tuple[int, int]]


@dataclass
class WordResult:
    word: str
    status: str
    placements: List[Placement] = field(default_factory=list)
    corrections: List[Tuple[Tuple[int, int], str, str]] = field(default_factory=list)
    palindrome: bool = False

    @property
    def found(self) -> bool:
        return self.status != "not_found"

    @property
    def start(self):
        return self.placements[0].start if self.placements else None

    @property
    def direction(self):
        return self.placements[0].direction if self.placements else None

    @property
    def cells(self):
        return self.placements[0].cells if self.placements else []

    def to_dict(self) -> dict:
        return {
            "word": self.word,
            "status": self.status,
            "found": self.found,
            "palindrome": self.palindrome,
            "placements": [
                {"start": list(p.start), "direction": p.direction, "cells": [list(c) for c in p.cells]}
                for p in self.placements
            ],
            "corrections": [
                {"cell": list(c), "read": a, "expected": b} for c, a, b in self.corrections
            ],
        }


def search_exact(word: str, matrix) -> List[Placement]:
    M = np.asarray(matrix)
    R, C = M.shape
    L = len(word)
    out, seen = [], set()
    if L == 0:
        return out
    for r, c in zip(*np.where(M == word[0])):
        for (dr, dc), name in zip(DIRECTIONS, DIR_NAMES):
            er, ec = r + dr * (L - 1), c + dc * (L - 1)
            if not (0 <= er < R and 0 <= ec < C):
                continue
            cells = [(int(r + dr * i), int(c + dc * i)) for i in range(L)]
            if all(M[a, b] == ch for (a, b), ch in zip(cells, word)):
                key = frozenset(cells)
                if key not in seen:
                    seen.add(key)
                    out.append(Placement((int(r), int(c)), name, cells))
    return out


def search_words(words: Sequence[str], rec, tolerant: bool = True, n_doubtful: int = 5, max_sub: int = 2) -> List[WordResult]:
    from ar_wordsearch.search.tolerant_search import search_tolerant

    M = rec.matrix
    doubtful = rec.doubtful_cells(n_doubtful)
    cache: Dict[str, WordResult] = {}
    out = []
    for raw in words:
        w = clean_word(raw)
        if w not in cache:
            pl = search_exact(w, M) if len(w) >= 2 else []
            if pl:
                cache[w] = WordResult(w, "found", pl, palindrome=(w == w[::-1]))
            else:
                tol = search_tolerant(w, rec.readings, doubtful, max_sub) if (tolerant and len(w) >= 2) else None
                cache[w] = tol or WordResult(w, "not_found")
        out.append(cache[w])
    return out
