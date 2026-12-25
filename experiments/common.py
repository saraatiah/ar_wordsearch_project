"""Small helpers shared by the experiment scripts."""

from __future__ import annotations

import csv
from pathlib import Path

from ar_wordsearch.evaluation.ground_truth import ROOT

RESULTS = ROOT / "results"


def write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, lines: list) -> None:
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    print(text)


def pick(rows: list, key: str, **where) -> list:
    """Values of ``key`` in the rows that match every ``where`` condition."""
    return [r[key] for r in rows if all(r[k] == v for k, v in where.items())]
