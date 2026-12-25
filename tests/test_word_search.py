"""T3 search engine and tolerant search (no camera)."""

from __future__ import annotations

import numpy as np

from ar_wordsearch.grid.cell_map import DIRECTIONS
from ar_wordsearch.recognition.confidence import CellReading
from ar_wordsearch.recognition.letter_reader import RecognitionResult
from ar_wordsearch.search.word_search import DIR_NAMES, clean_word, load_words, search_words


def blank(R=10, C=10, fill="Z"):
    return [[fill] * C for _ in range(R)]


def put(M, word, r, c, d):
    dr, dc = DIRECTIONS[d]
    for i, ch in enumerate(word):
        M[r + dr * i][c + dc * i] = ch


def as_rows(M):
    return ["".join(row) for row in M]


def make_rec(matrix, conf=0.95, low=None):
    low = low or {}
    M = np.array([list(row) for row in matrix])
    R, C = M.shape
    readings = []
    for r in range(R):
        row = []
        for c in range(C):
            if (r, c) in low:
                letter, cf, cand = low[(r, c)]
                M[r, c] = letter
                row.append(CellReading(r, c, letter, cf, cand[0][1] - cand[1][1], cand))
            else:
                row.append(
                    CellReading(r, c, M[r, c], conf, 0.50, [(M[r, c], conf), ("X", 0.2), ("Y", 0.1)])
                )
        readings.append(row)
    return RecognitionResult(0, False, R, C, readings, np.zeros((R, C, 2), int), [], 64)


def test_all_eight_directions():
    starts = {"N": (8, 4), "NE": (8, 1), "E": (4, 1), "SE": (1, 1), "S": (1, 4), "SW": (1, 8), "W": (4, 8), "NW": (8, 8)}
    for d, name in enumerate(DIR_NAMES):
        M = blank()
        sr, sc = starts[name]
        put(M, "CAMERA", sr, sc, d)
        res = search_words(["CAMERA"], make_rec(as_rows(M)))[0]
        exp = [(sr + DIRECTIONS[d][0] * i, sc + DIRECTIONS[d][1] * i) for i in range(6)]
        assert res.status == "found"
        assert res.start == (sr, sc)
        assert res.direction == name
        assert res.cells == exp


def test_repeated_and_crossing_and_palindrome():
    M = blank()
    put(M, "PIXEL", 0, 0, 2)
    put(M, "PIXEL", 5, 9, 4)
    r = search_words(["PIXEL"], make_rec(as_rows(M)))[0]
    assert len(r.placements) == 2

    M = blank()
    put(M, "CAMERA", 4, 0, 2)
    put(M, "ARMED", 2, 2, 4)
    res = search_words(["CAMERA", "ARMED"], make_rec(as_rows(M)))
    assert all(x.status == "found" for x in res)
    assert (4, 2) in res[0].cells and (4, 2) in res[1].cells

    M = blank()
    put(M, "LEVEL", 3, 2, 2)
    put(M, "RADAR", 1, 8, 4)
    res = search_words(["LEVEL", "RADAR"], make_rec(as_rows(M)))
    assert all(x.status == "found" and len(x.placements) == 1 and x.palindrome for x in res)

    M = blank()
    put(M, "AREMAC", 2, 1, 2)
    res = search_words(["CAMERA"], make_rec(as_rows(M)))[0]
    assert res.status == "found" and res.direction == "W"

    res = search_words(["CAMERA", "PIXEL", "CAMERA"], make_rec(as_rows(blank())))
    assert len(res) == 3 and res[0].status == res[2].status

    M = blank()
    put(M, "CAMERA", 4, 0, 2)
    res = search_words(["ZEBRA", "CAMERA"], make_rec(as_rows(M)))
    assert res[0].status == "not_found" and not res[0].found and res[0].cells == []


def test_load_words_cleans_bom_and_junk(tmp_path):
    p = tmp_path / "words.txt"
    p.write_bytes(b"\xef\xbb\xbfcamera\r\n  Pixel \n\nKERNEL\nfilter-2\n")
    assert load_words(str(p)) == ["CAMERA", "PIXEL", "KERNEL", "FILTER"]
    assert clean_word(" filter-2 ") == "FILTER"


def test_load_words_skips_hash_comments(tmp_path):
    p = tmp_path / "words.txt"
    p.write_text("# Puzzle word list\nCAMERA\nPIXEL\n", encoding="utf-8")
    assert load_words(str(p)) == ["CAMERA", "PIXEL"]
    from pathlib import Path
    project_words = load_words(str(Path(__file__).resolve().parent.parent / "words.txt"))
    assert "CAMERA" in project_words
    assert all(not w.startswith("PUZZLE") for w in project_words)


def test_tolerant_search_rules():
    M = blank()
    put(M, "CAMERA", 4, 0, 2)
    good = lambda letter, wrong: (wrong, 0.40, [(wrong, 0.40), (letter, 0.39), ("H", 0.20)])

    rec = make_rec(as_rows(M), low={(4, 2): good("M", "N")})
    r = search_words(["CAMERA"], rec)[0]
    assert r.status == "found_doubtful" and r.corrections == [((4, 2), "N", "M")]

    rec = make_rec(as_rows(M), low={(4, 2): ("N", 0.95, [("N", 0.95), ("M", 0.40), ("H", 0.2)])})
    assert search_words(["CAMERA"], rec)[0].status == "not_found"

    rec = make_rec(as_rows(M), low={(4, 2): ("N", 0.40, [("N", 0.40), ("H", 0.39), ("B", 0.2)])})
    assert search_words(["CAMERA"], rec)[0].status == "not_found"

    rec = make_rec(as_rows(M), low={(4, 1): good("A", "S"), (4, 3): good("E", "F")})
    r = search_words(["CAMERA"], rec)[0]
    assert r.status == "found_doubtful" and len(r.corrections) == 2

    rec = make_rec(
        as_rows(M),
        low={(4, 1): good("A", "S"), (4, 2): good("M", "N"), (4, 3): good("E", "F")},
    )
    assert search_words(["CAMERA"], rec)[0].status == "not_found"

    rec = make_rec(as_rows(M), low={(0, 0): ("Z", 0.40, [("Z", 0.40), ("C", 0.39), ("H", 0.2)])})
    r = search_words(["CAMERA"], rec)[0]
    assert r.status == "found" and r.corrections == []
