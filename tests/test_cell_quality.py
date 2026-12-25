"""Letter offsets inside the cells of a warped grid."""

from __future__ import annotations

import numpy as np
import pytest

from ar_wordsearch.evaluation.cell_quality import alignment, letter_offsets

CS = 64


def _grid_of_blocks(dx=0, dy=0, n=8):
    page = np.full((n * CS, n * CS), 230, np.uint8)
    for r in range(n):
        for c in range(n):
            y, x = r * CS + CS // 2 + dy, c * CS + CS // 2 + dx
            page[y - 14:y + 14, x - 10:x + 10] = 20
    return page


def test_centred_letters_have_no_offset():
    result = alignment(_grid_of_blocks(), 8, 8, CS)
    assert result["max_offset"] < 0.02
    assert result["empty_cells"] == 0


def test_shift_is_measured_in_cells():
    offsets = letter_offsets(_grid_of_blocks(dx=16, dy=-8), 8, 8, CS)
    assert np.allclose(offsets, (16 / CS, -8 / CS), atol=0.02)


def test_cells_without_a_letter_are_counted():
    page = _grid_of_blocks()
    page[:CS, :CS] = 230
    assert alignment(page, 8, 8, CS)["empty_cells"] == 1
    assert np.isnan(alignment(np.full_like(page, 230), 8, 8, CS)["max_offset"])
