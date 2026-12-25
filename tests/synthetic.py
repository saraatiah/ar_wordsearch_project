"""Synthetic word-search scenes with exact ground truth (for unit tests / evaluation)."""
import cv2
import numpy as np

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX]


def make_paper(n, cell=44, seed=0, frame_thickness=3, title=True, word_list=True, pad=6):
    """Returns (paper_bgr, grid_inner_rect_xyxy). Letters area = n*cell square."""
    rng = np.random.default_rng(seed)
    gw = n * cell
    margin = 70
    W = gw + 2 * margin
    top_space = 90 if title else margin
    bottom_space = 200 if word_list else margin
    H = top_space + gw + bottom_space
    paper = np.full((H, W, 3), 245, np.uint8)
    x0, y0 = margin, top_space
    font = FONTS[seed % len(FONTS)]
    scale = cell / 44.0 * 0.95
    for r in range(n):
        for c in range(n):
            ch = LETTERS[rng.integers(26)]
            scratch = np.zeros((cell * 2, cell * 2), np.uint8)
            cv2.putText(scratch, ch, (cell // 2, cell + cell // 4), font, scale, 255, 2, cv2.LINE_AA)
            ys, xs = np.nonzero(scratch > 60)
            bx, by = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0
            cx = x0 + c * cell + (cell - 1) / 2.0 + 0.5
            cy = y0 + r * cell + (cell - 1) / 2.0 + 0.5
            ox = int(round(cx - (bx - cell // 2)))
            oy = int(round(cy - (by - (cell + cell // 4))))
            cv2.putText(paper, ch, (ox, oy), font, scale, (20, 20, 20), 2, cv2.LINE_AA)
    t = frame_thickness
    cv2.rectangle(paper, (x0 - pad - t, y0 - pad - t), (x0 + gw + pad + t - 1, y0 + gw + pad + t - 1), (0, 0, 0), t)
    if title:
        cv2.putText(paper, "WORD SEARCH", (W // 2 - 110, 55), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    if word_list:
        for i, w in enumerate(["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE"]):
            cv2.putText(paper, w, (x0 + (i % 2) * 220, y0 + gw + 60 + (i // 2) * 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    inner = (x0 - 0.5, y0 - 0.5, x0 + gw - 0.5, y0 + gw - 0.5)
    return paper, inner


def make_background(h, w, rng):
    base = np.array([90, 130, 170], np.float32)
    noise = cv2.GaussianBlur(rng.normal(0, 25, (h, w, 3)).astype(np.float32), (0, 0), 3)
    grad = np.linspace(0.85, 1.1, w)[None, :, None]
    return np.clip(base * grad + noise, 0, 255).astype(np.uint8)


def render_scene(n=12, W=1280, H=720, angle=0.0, tilt=0.0, scale=0.9, seed=0,
                 noise=0.0, blur=0.0, light_gradient=0.0, with_title=True, cell=44):
    rng = np.random.default_rng(seed + 1000)
    paper, (ix0, iy0, ix1, iy1) = make_paper(n, cell, seed, title=with_title, word_list=with_title)
    ph, pw = paper.shape[:2]
    s = scale * min(W / pw, H / ph) * 0.95
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    dst = (src - [pw / 2, ph / 2]) * s
    dst[0, 0] += tilt * pw * s * 0.5 * 0.5
    dst[1, 0] -= tilt * pw * s * 0.5 * 0.5
    dst[0, 1] += tilt * ph * s * 0.08
    dst[1, 1] += tilt * ph * s * 0.08
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = dst @ R.T + [W / 2 + rng.uniform(-30, 30), H / 2 + rng.uniform(-20, 20)]
    Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    bg = make_background(H, W, rng)
    warped = cv2.warpPerspective(paper, Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT, dst=bg.copy())
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), Hm, (W, H))
    frame = bg.copy()
    frame[mask > 0] = warped[mask > 0]
    if light_gradient > 0:
        gx = np.linspace(1 - light_gradient, 1 + light_gradient * 0.3, W)[None, :, None]
        frame = np.clip(frame.astype(np.float32) * gx, 0, 255).astype(np.uint8)
    if blur > 0:
        frame = cv2.GaussianBlur(frame, (0, 0), blur)
    if noise > 0:
        frame = np.clip(frame.astype(np.float32) + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    inner = np.float32([[ix0, iy0], [ix1, iy0], [ix1, iy1], [ix0, iy1]])
    inner_img = cv2.perspectiveTransform(inner[None], Hm)[0]
    ctr = np.array([[ix0 + (c + .5) * (ix1 - ix0) / n, iy0 + (r + .5) * (iy1 - iy0) / n]
                    for r in range(n) for c in range(n)], np.float32)
    centers = cv2.perspectiveTransform(ctr[None], Hm)[0].reshape(n, n, 2)
    return frame, dict(rows=n, cols=n, inner_quad=inner_img, H=Hm, centers=centers, cell_px=(ix1 - ix0) / n * s)


def quad_error(q_det, q_gt):
    best = 1e9
    for k in range(4):
        best = min(best, np.linalg.norm(np.roll(q_det, -k, axis=0) - q_gt, axis=1).max())
    return best


def centers_error(det_centers, gt_centers):
    best = (1e9, 1e9)
    for k in range(4):
        d = np.linalg.norm(np.rot90(det_centers, k, axes=(0, 1)) - gt_centers, axis=2)
        if d.mean() < best[0]:
            best = (float(d.mean()), float(d.max()))
    return best
