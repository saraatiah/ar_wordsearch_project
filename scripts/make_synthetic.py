"""Make the test images in ``data/synthetic`` from the printed sample.

    python -m scripts.make_synthetic [output_folder]
"""

import json
import os
import sys

import cv2
import numpy as np

from ar_wordsearch.preprocessing import apply_motion_blur

rng = np.random.default_rng(1)
src = cv2.imread("data/samples/example_1.png")
sh, sw = src.shape[:2]
H, W = 720, 1280
OUT = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic"
os.makedirs(OUT, exist_ok=True)

# زوايا إطار الشبكة السوداء داخل example_1 (تقريبية، من الصورة)
GRID_CORNERS = np.float32([[89, 239], [1151, 239], [1151, 1301], [89, 1301]])


def background():
    """خلفية بنية تشبه الخشب (خطوط أفقية + ضجيج ناعم)."""
    base = np.array([80, 120, 160], np.float32)
    rows = rng.normal(0, 10, (H, 1, 1)).astype(np.float32)
    fine = rng.normal(0, 4, (H, W, 3)).astype(np.float32)
    return np.clip(base + rows + fine, 0, 255).astype(np.uint8)


def make(name, angle=0, scale=0.8, tilt=0.0, light=0.0, blur=0,
         occlude=False, noise=0, shift=(0, 0)):
    k = H * scale / sh
    w, h = sw * k, sh * k
    pts = np.float32([[-w/2, -h/2], [w/2, -h/2], [w/2, h/2], [-w/2, h/2]])

    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    pts = pts @ R.T

    if tilt > 0:   # منظور: الحافة العليا أضيق
        ymin, ymax = pts[:, 1].min(), pts[:, 1].max()
        t = (ymax - pts[:, 1]) / (ymax - ymin)
        pts[:, 0] *= (1 - tilt * t)
        pts[:, 1] *= (1 - 0.25 * tilt * t)

    pts += np.float32([W / 2 + shift[0], H / 2 + shift[1]])

    M = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]]), pts)
    warped = cv2.warpPerspective(src, M, (W, H))
    mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), M, (W, H)) > 0

    img = background()
    img[mask] = warped[mask]

    if light > 0:  # إضاءة/ظل متدرج
        ramp = (1 - light * np.linspace(0, 1, W, dtype=np.float32))[None, :, None]
        img = np.clip(img * ramp, 0, 255).astype(np.uint8)
    if occlude:    # "يد" تغطي جزء من الورقة
        c = pts.mean(axis=0) + np.float32([w * 0.15, h * 0.2])
        cv2.ellipse(img, (int(c[0]), int(c[1])), (110, 55), 30, 0, 360, (140, 170, 220), -1)
    if blur > 1:
        img = apply_motion_blur(img, blur, 20)
    if noise > 0:
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)

    cv2.imwrite(f"{OUT}/{name}.png", img)
    corners = cv2.perspectiveTransform(GRID_CORNERS.reshape(-1, 1, 2), M).reshape(-1, 2)
    return corners.tolist()


CASES = [
    ("01_straight",      dict(angle=0, scale=0.85)),
    ("02_far",           dict(angle=0, scale=0.45)),
    ("03_rot30",         dict(angle=30)),
    ("04_rot90",         dict(angle=90, scale=0.7)),
    ("05_rot180",        dict(angle=180, scale=0.7)),
    ("06_tilt_mild",     dict(angle=10, tilt=0.15)),
    ("07_tilt_strong",   dict(angle=-15, tilt=0.35)),
    ("08_dim_shadow",    dict(angle=5, tilt=0.1, light=0.6)),
    ("09_motion_blur",   dict(angle=10, tilt=0.1, blur=15)),
    ("10_noise",         dict(angle=-10, tilt=0.1, noise=25)),
    ("11_hand_occlusion", dict(angle=5, tilt=0.1, occlude=True)),
    ("12_hard_combo",    dict(angle=25, scale=0.6, tilt=0.25, light=0.5, blur=9, noise=15)),
]

truth = {}
for name, params in CASES:
    truth[name] = make(name, **params)

with open(f"{OUT}/ground_truth.json", "w") as f:
    json.dump(truth, f, indent=2)
print(f"Saved {len(CASES)} images + ground_truth.json in {OUT}")