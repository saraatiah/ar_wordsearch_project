"""Template-matching letter reader with orientation hypotheses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ar_wordsearch.recognition.confidence import (
    FEATURE_WEIGHTS,
    CellReading,
    shape_features,
)
from ar_wordsearch.recognition.templates import (
    BLUR_LEVELS,
    LETTERS,
    NORM,
    SLAB_I_VARIANTS,
    TEMPLATE_FONTS,
    blur_glyph,
    extract_letter,
    extract_letters_global,
    inverse_transform,
    normalize_glyph,
    render_hershey,
    render_slab_i,
    render_ttf,
    system_fonts,
    transform,
    unit_rows,
)
from ar_wordsearch.search.word_search import clean_word, search_exact


# When an image is too blurred, most cells look like the same letter and no
# candidate stands out. Measured on 90 labelled grids: the most common letter
# fills at most 16% of a good read (>= 75% correct) and at least 22% of a useless
# one (< 50% correct), and the median margin of a useless read is at most 0.025.
MAX_LETTER_SHARE = 0.20
CLEAR_MARGIN = 0.05


@dataclass
class RecognitionResult:
    rotation_deg: int
    mirrored: bool
    rows: int
    cols: int
    readings: List[List[CellReading]]
    warped_index: np.ndarray
    orientation_info: List[dict]
    cell_size: int = 64

    @property
    def k(self) -> int:
        return self.rotation_deg // 90

    @property
    def letters(self) -> List[str]:
        return ["".join(c.letter for c in row) for row in self.readings]

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[c.letter for c in row] for row in self.readings])

    @property
    def confidence_map(self) -> np.ndarray:
        return np.array([[c.confidence for c in row] for row in self.readings], np.float32)

    @property
    def reliable(self) -> bool:
        """False when the image was too blurred to tell letters apart.

        Every cell always gets a best letter, and confidence stays high because
        blurred templates also match. Such a read must be rejected as a whole.
        A clear grid that really repeats one letter is still reliable.
        """
        found = [c for row in self.readings for c in row if not c.blank]
        if not found:
            return False
        if float(np.median([c.margin for c in found])) >= CLEAR_MARGIN:
            return True
        _, counts = np.unique([c.letter for c in found], return_counts=True)
        return counts.max() / len(found) <= MAX_LETTER_SHARE

    def doubtful_cells(self, n: int = 5, margin_below: float = 0.05) -> List[Tuple[int, int]]:
        flat = sorted((c for row in self.readings for c in row), key=lambda c: c.confidence)
        cells = {(c.row, c.col) for c in flat[:n]}
        cells |= {(c.row, c.col) for c in flat if not c.blank and c.margin < margin_below}
        cells |= {(c.row, c.col) for c in flat if c.blank}
        return sorted(cells)

    def upright_centers(self, grid) -> np.ndarray:
        wi = self.warped_index
        return grid.centers[wi[..., 0], wi[..., 1]]

    def upright_warped(self, grid) -> np.ndarray:
        return inverse_transform(grid.warped, self.k, self.mirrored)

    def to_dict(self) -> dict:
        return {
            "rotation_deg": self.rotation_deg,
            "mirrored": self.mirrored,
            "rows": self.rows,
            "cols": self.cols,
            "letters": self.letters,
            "orientation_hypotheses": self.orientation_info,
            "cells": [
                {
                    "row": c.row,
                    "col": c.col,
                    "letter": c.letter,
                    "confidence": round(c.confidence, 3),
                    "margin": round(c.margin, 3),
                    "top3": [[l, round(s, 3)] for l, s in c.candidates],
                }
                for row in self.readings
                for c in row
            ],
        }


class LetterReader:
    def __init__(
        self,
        thicknesses: Sequence[int] = (3, 6, 9),
        ttf_fonts: Optional[Sequence[str]] = None,
        try_mirror: bool = False,
        ambiguity_margin: float = 0.10,
        use_features: bool = False,
    ):
        """``use_features`` re-ranks close candidates by holes, aspect ratio, and
        other shape features. It is off because it lowered accuracy in our tests:
        the features change more with blur than the template score does.
        """
        if ttf_fonts is None:
            ttf_fonts = system_fonts()
        self.try_mirror = try_mirror
        self.ambiguity_margin = ambiguity_margin
        self.use_features = use_features
        self.hypotheses = [(k, m) for m in ((False, True) if try_mirror else (False,)) for k in range(4)]
        self.font_names: List[str] = []
        self._build_templates(thicknesses, ttf_fonts)

    def _build_templates(self, thicknesses, ttf_fonts):
        glyphs: List[List[np.ndarray]] = [[] for _ in LETTERS]
        medium: List[int] = []
        for name, font in TEMPLATE_FONTS.items():
            self.font_names.append(name)
            medium.append(len(glyphs[0]) + len(thicknesses) // 2)
            for t in thicknesses:
                for i, ch in enumerate(LETTERS):
                    glyphs[i].append(render_hershey(ch, font, t))
        for path in ttf_fonts:
            ok = False
            for st in (0, 3, 6):
                col = [render_ttf(ch, path, stroke=st) for ch in LETTERS]
                if all(c is not None for c in col):
                    ok = True
                    if st < 6:
                        medium.append(len(glyphs[0]))
                    for i in range(len(LETTERS)):
                        glyphs[i].append(col[i])
            if ok:
                import os
                self.font_names.append(os.path.basename(path))
        feat_glyphs = [list(g) for g in glyphs]
        i_idx = LETTERS.index("I")
        # Blur the medium strokes only: blur hides the difference between weights.
        blur_levels = []
        for amount in BLUR_LEVELS:
            blur_levels.append(range(len(glyphs[0]), len(glyphs[0]) + len(medium)))
            for v in medium:
                for letter in glyphs:
                    letter.append(blur_glyph(letter[v], amount))
        for bw, sw, bt in SLAB_I_VARIANTS:
            sl = render_slab_i(bw, sw, bt)
            feat_glyphs[i_idx].append(sl)
            for i in range(len(LETTERS)):
                glyphs[i].append(sl if i == i_idx else glyphs[i][0])
        self.n_variants = len(glyphs[0])
        blurred = {v for level in blur_levels for v in level}
        sharp = [v for v in range(self.n_variants) if v not in blurred]
        self._levels = [sharp] + [list(level) for level in blur_levels]
        up = np.stack([[normalize_glyph(g) for g in letter] for letter in glyphs])
        self.proto = np.stack([
            np.median(np.array([shape_features(g) for g in letter]), axis=0)
            for letter in feat_glyphs
        ])
        tpl = []
        for (k, m) in self.hypotheses:
            t = np.empty_like(up)
            for i in range(26):
                for v in range(self.n_variants):
                    t[i, v] = transform(up[i, v], k, m)
            tpl.append(unit_rows(t.reshape(26, self.n_variants, -1)))
        self.templates = np.stack(tpl)
        H, L, V, D = self.templates.shape
        self._tpl_flat = np.ascontiguousarray(self.templates.reshape(H * L * V, D).T.astype(np.float32))

    def _scores(self, X: np.ndarray) -> np.ndarray:
        """Score of every letter, using the blur level that fits the image best.

        All cells share one level because they share one image. Choosing it cell
        by cell would let a hand over the grid match a blurred letter very well.
        """
        H = len(self.hypotheses)
        s = unit_rows(X).astype(np.float32) @ self._tpl_flat
        s = s.reshape(len(X), H, 26, self.n_variants)
        levels = [s[..., level].max(axis=-1) for level in self._levels]
        inked = X.any(axis=1)
        if not inked.any():
            return levels[0]
        return max(levels, key=lambda lv: float(np.median(lv[inked].max(axis=(1, 2)))))

    @staticmethod
    def prepare(cell: np.ndarray):
        crop = extract_letter(cell)
        if crop is None:
            return None, None
        return crop, normalize_glyph(crop).ravel()

    def _decide(self, scores_row: np.ndarray, crop_upright: Optional[np.ndarray]):
        order = np.argsort(-scores_row)[:3]
        sc = scores_row[order].astype(np.float64).copy()
        used = False
        if (
            self.use_features
            and crop_upright is not None
            and len(order) > 1
            and sc[0] - sc[1] < self.ambiguity_margin
        ):
            f = shape_features(crop_upright)
            pen = np.array([
                float((FEATURE_WEIGHTS * np.abs(f - self.proto[i])).sum()) for i in order
            ])
            sc = sc - pen
            o2 = np.argsort(-sc)
            order, sc, used = order[o2], sc[o2], True
        return order, sc, used

    def _readings(self, S_h, crops_up, blank, R, C, up_idx) -> List[List[CellReading]]:
        out = []
        for r in range(R):
            row = []
            for c in range(C):
                i = int(up_idx[r, c])
                if blank[i]:
                    row.append(CellReading(r, c, "?", 0.0, 0.0, [], blank=True))
                    continue
                order, sc, used = self._decide(S_h[i], crops_up[i])
                row.append(CellReading(
                    r, c, LETTERS[order[0]], float(sc[0]), float(sc[0] - sc[1]),
                    [(LETTERS[o], float(s)) for o, s in zip(order, sc)], feature_used=used,
                ))
            out.append(row)
        return out

    def classify_cells(self, cells: Sequence[np.ndarray]) -> List[CellReading]:
        crops, vecs = zip(*[self.prepare(c) for c in cells])
        blank = np.array([v is None for v in vecs])
        X = np.stack([v if v is not None else np.zeros(NORM * NORM, np.float32) for v in vecs])
        S = self._scores(X)[:, 0, :]
        res = []
        for i in range(len(cells)):
            if blank[i]:
                res.append(CellReading(0, i, "?", 0.0, 0.0, [], blank=True))
                continue
            order, sc, used = self._decide(S[i], crops[i])
            res.append(CellReading(
                0, i, LETTERS[order[0]], float(sc[0]), float(sc[0] - sc[1]),
                [(LETTERS[o], float(s)) for o, s in zip(order, sc)], feature_used=used,
            ))
        return res

    def read_grid(
        self,
        grid,
        words: Sequence[str] = (),
        orientation: Optional[Tuple[int, bool]] = None,
    ) -> RecognitionResult:
        R, C = grid.rows, grid.cols
        crops, vecs = [], []
        glob = extract_letters_global(grid.warped, R, C, grid.cell_size)
        for r in range(R):
            for c in range(C):
                cr = glob[r * C + c]
                if cr is None:
                    cr = extract_letter(grid.cell_image(r, c))
                crops.append(cr)
                vecs.append(None if cr is None else normalize_glyph(cr).ravel())
        blank = np.array([v is None for v in vecs])
        X = np.stack([v if v is not None else np.zeros(NORM * NORM, np.float32) for v in vecs])
        S = self._scores(X)
        words = [w for w in (clean_word(w) for w in words) if len(w) >= 2]
        flat = np.arange(R * C).reshape(R, C)

        if orientation is None:
            eval_hyps = list(enumerate(self.hypotheses))
        else:
            k_req, m_req = int(orientation[0]), bool(orientation[1])
            eval_hyps = [
                (h, (k, m))
                for h, (k, m) in enumerate(self.hypotheses)
                if k == k_req and m == m_req
            ]
            if not eval_hyps:
                raise ValueError(
                    f"orientation {(k_req, m_req)} is not among LetterReader hypotheses {self.hypotheses}"
                )

        info, best = [], None
        for h, (k, m) in eval_hyps:
            raw = np.where(blank, "?", np.array(list(LETTERS))[S[:, h, :].argmax(axis=1)]).reshape(R, C)
            up = inverse_transform(raw, k, m)
            n_found = sum(1 for w in set(words) if search_exact(w, up))
            mean_conf = float(S[~blank, h, :].max(axis=1).mean()) if (~blank).any() else 0.0
            info.append({
                "rotation_deg": 90 * k,
                "mirror": m,
                "words_found": n_found,
                "mean_confidence": round(mean_conf, 4),
            })
            key = (n_found, mean_conf)
            if best is None or key > best[0]:
                best = (key, h)
        h = best[1]
        k, m = self.hypotheses[h]
        up_idx = inverse_transform(flat, k, m)
        Ru, Cu = up_idx.shape
        crops_up = [None if cr is None else inverse_transform(cr, k, m) for cr in crops]
        readings = self._readings(S[:, h, :], crops_up, blank, Ru, Cu, up_idx)
        warped_index = np.stack([up_idx // C, up_idx % C], axis=-1)
        return RecognitionResult(k * 90, m, Ru, Cu, readings, warped_index, info, grid.cell_size)
