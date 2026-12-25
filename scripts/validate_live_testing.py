"""Check that every snapshot in the live testing log exists and is described.

    python -m scripts.validate_live_testing
"""

from __future__ import annotations

import csv

import cv2

from ar_wordsearch.evaluation.ground_truth import ROOT
from experiments.common import RESULTS, write_csv

FIELDS = ("angle_deg", "distance_cm", "lighting", "orientation", "notes")


def main():
    with open(RESULTS / "live_testing_log.csv", encoding="utf-8-sig", newline="") as f:
        log = list(csv.DictReader(f))
    rows = []
    for entry in log:
        image = cv2.imread(str(ROOT / "snapshots" / entry["filename"]))
        height, width, channels = image.shape if image is not None else (0, 0, 0)
        complete = all((entry.get(k) or "").strip() for k in FIELDS)
        rows.append({
            "image_id": entry["image_id"], "filename": entry["filename"],
            "width": width, "height": height, "channels": channels,
            "readable": image is not None, "metadata_complete": complete,
            "validation_status": "pass" if image is not None and complete else "fail",
        })
    write_csv(RESULTS / "live_testing_validation.csv", rows)
    print(f"{sum(r['validation_status'] == 'pass' for r in rows)} of {len(rows)} snapshots pass")


if __name__ == "__main__":
    main()
