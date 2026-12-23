"""Ball detection in one grayscale (infrared) image: threshold -> blobs -> circle test -> sub-pixel center.

Works for a bright ball on a darker scene (white / retro-reflective ball under IR illumination, short exposure)
or, with polarity="dark", a dark ball in front of a bright background (e.g. the black printed test ball in front
of a white board). Searching only a window around the tracker's prediction keeps it fast and rejects most clutter.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    u: float
    v: float
    radius_px: float
    circularity: float
    score: float


class BallDetector:
    def __init__(self, polarity: str = "bright", threshold: int | None = 200, min_circularity: float = 0.6,
                 radius_tol: tuple[float, float] = (0.55, 1.6), min_radius_px: float = 2.0, method: str = "global",
                 local_kernel: int = 61, local_contrast: int = 25, min_fill: float = 0.35,
                 max_radius_px: float = 1e9, min_score: float = 0.0, background: np.ndarray | None = None,
                 min_bg_diff: float = 20.0, shadow_dir: tuple[float, float] | None = None, se_shape: str = "rect",
                 refine: bool = True, max_components: int = 0, border_px: int = 0):
        """method="global": fixed / Otsu threshold on the gray level (simulation, even IR lighting).
        method="local": morphological black-hat (dark ball) / top-hat (bright ball) = contrast against the LOCAL
        background, so uneven lighting does not matter; the ball is the largest inscribed circle of its blob, which
        also works when the ball's shadow is attached to it (local_kernel must exceed the ball + shadow size in px)."""
        self.method = method
        self._img_hw: tuple[int, int] | None = None
        # structuring element of the black-/top-hat: a square is separable (~17x faster than an ellipse of the same
        # size, 0.1 ms for a half-resolution frame) and removes the same blobs (anything smaller than the kernel)
        self.se_shape = se_shape
        # refine: sub-pixel circle fit on the edge (skip it for a coarse search); max_components: only the N blobs
        # with the strongest mean contrast are analysed (bounds the Python work in a cluttered full frame);
        # border_px: drop discs closer than this to the IMAGE border (cut-off blobs at the edge are never the ball)
        self.refine, self.max_components, self.border_px = refine, max_components, border_px
        self.local_kernel, self.local_contrast, self.min_fill = local_kernel, local_contrast, min_fill
        self.max_radius_px, self.min_score = max_radius_px, min_score
        # background: a frame of the static scene WITHOUT the ball (same camera); blobs that are already there are ignored
        self.background, self.min_bg_diff = background, min_bg_diff
        # bg_exempt: uint8 image mask (full image size); where > 0 the background check is skipped (e.g. the paddle
        # face: a ball RESTING there must stay detectable even after it has been still for a long time)
        self.bg_exempt: np.ndarray | None = None
        # Ball and shadow: with the light behind the scene the shadow falls toward the camera and sticks to the ball.
        # A merged blob is split into discs; the ball is the disc with the SHARPER free rim (a shadow has a soft
        # penumbra) and, given shadow_dir (unit image vector ball -> shadow), the disc that is not downstream.
        self.shadow_dir = None if shadow_dir is None else np.asarray(shadow_dir, float) / np.linalg.norm(shadow_dir)
        self.last_pair: tuple | None = None  # (ball xy, shadow xy) of the last split blob, to learn shadow_dir
        """threshold: fixed gray level (None = Otsu inside the search window).
        radius_tol: accepted radius range relative to the expected radius (when one is given)."""
        if polarity not in ("bright", "dark"):
            raise ValueError(polarity)
        self.polarity = polarity
        self.threshold = threshold
        self.min_circularity = min_circularity
        self.radius_tol = radius_tol
        self.min_radius_px = min_radius_px

    def detect(self, img: np.ndarray, center: tuple[float, float] | None = None, half: int = 60,
               expected_radius: float | None = None) -> Detection | None:
        """Best candidate (see detect_all), or None."""
        cands = self.detect_all(img, center, half, expected_radius)
        return cands[0] if cands else None

    def detect_all(self, img: np.ndarray, center: tuple[float, float] | None = None, half: int = 60,
                   expected_radius: float | None = None, max_n: int = 6,
                   mask: np.ndarray | None = None) -> list[Detection]:
        """All round blobs, best first. img: uint8 grayscale. center/half: search window (pixels) around a predicted
        position, or the full image. Without a prediction the caller must disambiguate (stereo + size, see tracker)."""
        h, w = img.shape[:2]
        if center is not None:
            u0, v0 = int(round(center[0])), int(round(center[1]))
            x0, x1 = max(0, u0 - half), min(w, u0 + half + 1)
            y0, y1 = max(0, v0 - half), min(h, v0 + half + 1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                return []
        else:
            x0, x1, y0, y1 = 0, w, 0, h
        roi = img[y0:y1, x0:x1]
        self._img_hw = (h, w)
        if self.method == "local":
            return self._detect_local(roi, x0, y0, center, half, expected_radius, max_n,
                                      None if mask is None else mask[y0:y1, x0:x1])
        work = roi if self.polarity == "bright" else 255 - roi
        if self.threshold is None:
            _, mask = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, mask = cv2.threshold(work, self.threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cands: list[Detection] = []
        for k in range(1, n):
            area = stats[k, cv2.CC_STAT_AREA]
            r_eq = np.sqrt(area / np.pi)
            if r_eq < self.min_radius_px:
                continue
            if expected_radius is not None and not (self.radius_tol[0] * expected_radius <= r_eq
                                                     <= self.radius_tol[1] * expected_radius):
                continue
            comp = (labels == k).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perim = max(cv2.arcLength(cnts[0], True), 1e-6)
            circ = float(4.0 * np.pi * area / perim ** 2)
            if circ < self.min_circularity:
                continue
            # intensity-weighted centroid = sub-pixel center (weights above the threshold only)
            wts = work.astype(np.float32) * comp
            if self.threshold is not None:
                wts = np.clip(wts - 0.5 * self.threshold, 0, None) * comp
            s = float(wts.sum())
            if s <= 0:
                continue
            ys, xs = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
            u = float((wts * xs).sum() / s) + x0
            v = float((wts * ys).sum() / s) + y0
            size_term = 1.0 if expected_radius is None else np.exp(-((r_eq / expected_radius - 1.0) / 0.3) ** 2)
            dist_term = 1.0 if center is None else np.exp(-(np.hypot(u - center[0], v - center[1]) / max(half, 1)) ** 2)
            score = circ * size_term * dist_term
            cands.append(Detection(u, v, float(r_eq), circ, float(score)))
        cands.sort(key=lambda c: -c.score)
        return cands[:max_n]

    def _detect_local(self, roi, x0, y0, center, half, expected_radius, max_n, mask=None) -> list[Detection]:
        k = int(self.local_kernel) | 1
        se = cv2.getStructuringElement(cv2.MORPH_RECT if self.se_shape == "rect" else cv2.MORPH_ELLIPSE, (k, k))
        op = cv2.MORPH_BLACKHAT if self.polarity == "dark" else cv2.MORPH_TOPHAT
        contrast = cv2.morphologyEx(roi, op, se)
        if mask is not None:  # only where the image changed against the background (uint8, 0 = ignore)
            contrast = cv2.bitwise_and(contrast, mask)
        _, mask = cv2.threshold(contrast, self.local_contrast, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        f = roi.astype(np.float32)
        cands: list[Detection] = []
        area_all, bw_all, bh_all = stats[:, cv2.CC_STAT_AREA], stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
        ok = ((area_all >= np.pi * self.min_radius_px ** 2) & (np.minimum(bw_all, bh_all) >= 2 * self.min_radius_px)
              & (np.maximum(bw_all, bh_all) <= 6 * self.max_radius_px))
        ok[0] = False
        idx = np.nonzero(ok)[0]
        if self.max_components and len(idx) > self.max_components:
            mean_c = np.bincount(labels.ravel(), weights=contrast.ravel(), minlength=n) / np.maximum(area_all, 1)
            idx = idx[np.argsort(-mean_c[idx])[:self.max_components]]
        H, W = self._img_hw if self._img_hw is not None else roi.shape[:2]
        for i in idx:
            area = stats[i, cv2.CC_STAT_AREA]
            bx, by, bw, bh = stats[i, :4]
            pad = 4
            sx0, sy0 = max(0, bx - pad), max(0, by - pad)
            sx1, sy1 = min(roi.shape[1], bx + bw + pad), min(roi.shape[0], by + bh + pad)
            comp = (labels[sy0:sy1, sx0:sx1] == i).astype(np.uint8)
            dt = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
            # disc centers = local maxima of the distance transform (one for a lone ball, two for ball + shadow)
            pk = (dt == cv2.dilate(dt, np.ones((5, 5), np.uint8))) & (dt >= self.min_radius_px)
            py_, px_ = np.nonzero(pk)
            discs: list[tuple[int, int, float]] = []
            for j in np.argsort(-dt[py_, px_])[:60]:
                x, y, r = int(px_[j]) + sx0, int(py_[j]) + sy0, float(dt[py_[j], px_[j]])
                if all(np.hypot(x - ox, y - oy) > 0.55 * max(r, orr) for ox, oy, orr in discs):
                    discs.append((x, y, r))
                if len(discs) == 6:
                    break
            if not discs:
                continue
            multi = len(discs) > 1
            # local patch (component bbox + margin) for all pixel operations below
            px0, py0 = max(0, sx0 - 4), max(0, sy0 - 4)
            px1, py1 = min(roi.shape[1], sx1 + 4), min(roi.shape[0], sy1 + 4)
            fp = f[py0:py1, px0:px1]
            grad = np.hypot(cv2.Sobel(fp, cv2.CV_32F, 1, 0), cv2.Sobel(fp, cv2.CV_32F, 0, 1)) if multi else None

            def box(x, y, r, m=7):
                """Slices (patch coordinates) of a small box around a disc, and its pixel grids (roi coords)."""
                bx0, bx1 = max(px0, int(x - r - m)), min(px1, int(x + r + m) + 1)
                by0, by1 = max(py0, int(y - r - m)), min(py1, int(y + r + m) + 1)
                yy, xx = np.mgrid[by0:by1, bx0:bx1]
                return (slice(by0 - py0, by1 - py0), slice(bx0 - px0, bx1 - px0)), yy, xx

            rims = []
            for x, y, r in discs:
                if not multi:
                    rims.append(1.0)
                    continue
                sl, yy, xx = box(x, y, r)
                ring = np.abs(np.hypot(xx - x, yy - y) - (r + 1.0)) < 1.5
                for ox, oy, orr in discs:
                    if (ox, oy) != (x, y):
                        ring &= np.hypot(xx - ox, yy - oy) > orr + 2
                rims.append(float(grad[sl][ring].mean()) if ring.any() else 0.0)
            rim_max = max(rims) if max(rims) > 0 else 1.0
            ranked = []
            for (x, y, r), rim in zip(discs, rims):
                if r > self.max_radius_px:
                    continue
                if self.border_px and not (r + self.border_px <= x + x0 < W - r - self.border_px
                                           and r + self.border_px <= y + y0 < H - r - self.border_px):
                    continue
                if expected_radius is not None and not (self.radius_tol[0] * expected_radius <= r
                                                         <= self.radius_tol[1] * expected_radius):
                    continue
                fill = float(np.pi * r ** 2 / area) * (len(discs) if multi else 1)
                if multi:
                    # a disc inside a merged blob (ball + its shadow + a dark region next to it): the area ratio
                    # says nothing; a real ball has a mostly FREE rim (the ring just outside it is not blob)
                    sl, yy, xx = box(x, y, r)
                    ring_c = np.abs(np.hypot(xx - x, yy - y) - (r + 3.5)) < 1.5
                    # component patch starts 4 px later than the local patch (sx0 = px0 + 4 unless clipped)
                    cy0, cx0 = sl[0].start - (sy0 - py0), sl[1].start - (sx0 - px0)
                    cpad = np.zeros(ring_c.shape, np.uint8)
                    ys0, xs0 = max(0, cy0), max(0, cx0)
                    ys1 = min(comp.shape[0], cy0 + ring_c.shape[0])
                    xs1 = min(comp.shape[1], cx0 + ring_c.shape[1])
                    if ys1 > ys0 and xs1 > xs0:
                        cpad[ys0 - cy0:ys1 - cy0, xs0 - cx0:xs1 - cx0] = comp[ys0:ys1, xs0:xs1]
                    if ring_c.any():
                        fill = max(fill, 1.0 - float(cpad[ring_c].mean()))
                if fill < self.min_fill:
                    continue
                shadow_like = 1.0
                if multi and self.shadow_dir is not None:  # downstream of another disc along the shadow direction?
                    for ox, oy, orr in discs:
                        d = np.array([x - ox, y - oy], float)
                        if (ox, oy) != (x, y) and np.linalg.norm(d) > 1e-6 and d @ self.shadow_dir / np.linalg.norm(d) > 0.5:
                            shadow_like = 0.3
                sharp = rim / rim_max if multi else 1.0
                ranked.append((x, y, r, fill, sharp * shadow_like))
            if self.background is not None:
                bg = self.background[y0 + py0:y0 + py1, x0 + px0:x0 + px1].astype(np.float32)
            cp = contrast[py0:py1, px0:px1].astype(np.float32)
            for x, y, r, fill, disc_term in ranked:
                sl, ys, xs = box(x, y, r, 2)
                disk = (xs - x) ** 2 + (ys - y) ** 2 <= (0.9 * r) ** 2
                if not disk.any():
                    continue
                exempt = (self.bg_exempt is not None
                          and self.bg_exempt[min(int(y + y0), self.bg_exempt.shape[0] - 1),
                                             min(int(x + x0), self.bg_exempt.shape[1] - 1)] > 0)
                if (self.background is not None and not exempt
                        and float(np.abs(fp[sl][disk] - bg[sl][disk]).mean()) < self.min_bg_diff):
                    continue  # already there in the empty scene
                wts = cp[sl] * disk
                sw = float(wts.sum())
                u = float((wts * xs).sum() / sw) + x0 if sw > 0 else x + x0
                v = float((wts * ys).sum() / sw) + y0 if sw > 0 else y + y0
                strength = float(cp[sl][disk].mean()) / 255.0
                size_term = 1.0 if expected_radius is None else np.exp(-((r / expected_radius - 1.0) / 0.3) ** 2)
                dist_term = 1.0 if center is None else np.exp(-(np.hypot(u - center[0], v - center[1]) / max(half, 1)) ** 2)
                score = min(fill, 1.0) * strength * size_term * dist_term * disc_term
                if score < self.min_score:
                    continue
                others = [(ox + x0, oy + y0) for ox, oy, _ in discs if (ox, oy) != (x, y)]
                fit = (refine_on_edge(roi, u - x0, v - y0, r, self.polarity, [(ox - x0, oy - y0) for ox, oy in others])
                       if self.refine else None)
                if fit is not None:
                    u, v, r = fit[0] + x0, fit[1] + y0, fit[2]
                cands.append(Detection(u, v, r, min(fill, 1.0), float(score)))
            if multi and len(ranked) >= 2:  # remember the split for learning the shadow direction
                b = max(ranked, key=lambda t: t[4]); sh = min(ranked, key=lambda t: t[4])
                self.last_pair = ((b[0] + x0, b[1] + y0), (sh[0] + x0, sh[1] + y0))
        cands.sort(key=lambda c: -c.score)
        return cands[:max_n]


def refine_on_edge(img: np.ndarray, u: float, v: float, r: float, polarity: str = "dark",
                   avoid: list[tuple[float, float]] | None = None, n_rays: int = 72):
    """Sub-pixel circle on the ball's real silhouette: along rays from (u, v), the strongest intensity step
    (dark ball -> brighter background, or the opposite for a bright ball) gives one edge point; rays pointing at
    an attached shadow / other blob (avoid) are skipped; a least-squares circle through the edge points.
    All rays are sampled with ONE cv2.remap call (vectorized). Returns (u, v, r) or None."""
    step = 0.25
    rs = np.arange(0.5 * r, 1.6 * r, step, dtype=np.float32)
    ang = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
    d = np.c_[np.cos(ang), np.sin(ang)]
    keep = np.ones(n_rays, bool)
    for ax, ay in avoid or []:
        vs = np.array([ax - u, ay - v])
        if np.linalg.norm(vs) > 1.0:
            keep &= d @ (vs / np.linalg.norm(vs)) <= 0.3
    d = d[keep]
    if len(d) < 12:
        return None
    # a local patch only (blur + remap on the whole image would cost more than the fit)
    R1 = int(np.ceil(rs[-1])) + 3
    x0, y0 = int(u) - R1, int(v) - R1
    if x0 < 0 or y0 < 0 or x0 + 2 * R1 + 1 > img.shape[1] or y0 + 2 * R1 + 1 > img.shape[0]:
        return None
    patch = cv2.GaussianBlur(img[y0:y0 + 2 * R1 + 1, x0:x0 + 2 * R1 + 1].astype(np.float32), (3, 3), 0)
    mx = (u - x0 + np.outer(d[:, 0], rs)).astype(np.float32)
    my = (v - y0 + np.outer(d[:, 1], rs)).astype(np.float32)
    prof = cv2.remap(patch, mx, my, cv2.INTER_LINEAR)
    g = np.diff(prof, axis=1) if polarity == "dark" else -np.diff(prof, axis=1)
    k = np.argmax(g, axis=1)
    rows = np.arange(len(d))
    gk = g[rows, k]
    ok = gk >= 8.0
    km1, kp1 = np.clip(k - 1, 0, g.shape[1] - 1), np.clip(k + 1, 0, g.shape[1] - 1)
    den = g[rows, km1] - 2.0 * gk + g[rows, kp1]
    inner = (k > 0) & (k < g.shape[1] - 1) & (den != 0)
    off = np.zeros(len(d))
    off[inner] = 0.5 * (g[rows, km1] - g[rows, kp1])[inner] / den[inner]
    rr = rs[0] + (k + off + 0.5) * step
    P = np.c_[u + rr * d[:, 0], v + rr * d[:, 1]][ok]
    if len(P) < 12:
        return None
    A = np.c_[2.0 * P[:, 0], 2.0 * P[:, 1], np.ones(len(P))]
    cx, cy, c = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    R = float(np.sqrt(c + cx * cx + cy * cy))
    res = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - R)
    if res.mean() > 0.8 or not (0.6 * r < R < 1.4 * r) or np.hypot(cx - u, cy - v) > 0.5 * r:
        return None
    return float(cx), float(cy), R
