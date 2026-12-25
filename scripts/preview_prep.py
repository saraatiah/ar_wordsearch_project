"""Show what each preprocessing step does to one image.

    python -m scripts.preview_prep [image] [--save out.png]
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from ar_wordsearch.preprocessing import (
    apply_clahe,
    apply_motion_blur,
    apply_threshold,
    denoise_image,
    normalize_illumination,
    preprocess_image,
    to_grayscale,
)


def sheet(image: np.ndarray, width: int = 480) -> np.ndarray:
    """All steps side by side in one picture."""
    gray = to_grayscale(image)
    views = {
        "gray": gray,
        "gaussian": denoise_image(gray),
        "background normalized": normalize_illumination(gray),
        "CLAHE": apply_clahe(gray),
        "enhanced (used by T2, T3)": preprocess_image(image)["gray_enhanced"],
        "otsu": cv2.bitwise_not(apply_threshold(gray, "otsu")),
        "adaptive": cv2.bitwise_not(apply_threshold(gray, "adaptive")),
        "motion blur 15 px": apply_motion_blur(gray, 15),
    }
    tiles = []
    for name, view in views.items():
        tile = cv2.resize(view, (width, width * view.shape[0] // view.shape[1]), interpolation=cv2.INTER_AREA)
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(tile, (0, 0), (width, 26), (255, 255, 255), -1)
        cv2.putText(tile, name, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 1, cv2.LINE_AA)
        tiles.append(tile)
    return cv2.vconcat([cv2.hconcat(tiles[:4]), cv2.hconcat(tiles[4:])])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", nargs="?", default="snapshots/snapshot_20261222_195214_973408.jpg")
    parser.add_argument("--save", help="Write the picture to a file instead of opening a window")
    args = parser.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        parser.error(f"cannot read {args.image}")
    picture = sheet(image)
    if args.save:
        cv2.imwrite(args.save, picture)
        return
    cv2.imshow("Preprocessing steps", picture)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
