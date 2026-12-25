"""Letter recognition (template matching, confidence, orientation)."""

from ar_wordsearch.recognition.confidence import (
    FEATURE_NAMES,
    CellReading,
    confusion_matrix,
    shape_features,
    top_confusions,
)
from ar_wordsearch.recognition.letter_reader import LetterReader, RecognitionResult
from ar_wordsearch.recognition.templates import (
    LETTERS,
    extract_letter,
    extract_letters_global,
    normalize_glyph,
    render_cell,
    render_hershey,
    system_fonts,
    unit_rows,
)

__all__ = [
    "FEATURE_NAMES",
    "LETTERS",
    "CellReading",
    "LetterReader",
    "RecognitionResult",
    "confusion_matrix",
    "extract_letter",
    "extract_letters_global",
    "normalize_glyph",
    "render_cell",
    "render_hershey",
    "shape_features",
    "system_fonts",
    "top_confusions",
    "unit_rows",
]
