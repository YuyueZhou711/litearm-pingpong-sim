"""Ball detection by SHAPE (a circle of the right size), for a ball that is not clearly brighter or darker than its
surroundings in the IR image -- e.g. an orange ping-pong ball over the lamp-lit paddle and table, which the
brightness-based StereoBallFinder misses (2026-12-05 recording: 0 of ~60 ball frames; this finder: most of them).

Left image: Hough circles (OpenCV HOUGH_GRADIENT_ALT: edge-direction based, sub-pixel center and radius, ~3 ms at
848 x 480). Right image: the left ball patch is matched along the same row (rectified pair) by normalized cross-
correlation with a sub-pixel parabola fit -> disparity to ~0.1 px (the circle fits of the two images separately
disagree by a pixel or more = 2.7 cm of depth at 0.76 m). A real ball's image radius must agree with its stereo
distance (r_px = fx * R / z): that rejects round things of the wrong size (knuckles, screw heads, arcs at the edge).
"""

from __future__ import annotations

import cv2
import numpy as np

from .camera import StereoCamera
from .detector import Detection
from .stereo_finder import Found


class CircleBallFinder:
    def __init__(self, cam: StereoCamera, ball_radius: float = 0.020, range_m: tuple[float, float] = (0.3, 1.6),
                 hough_param2: float = 0.8, ncc_min: float = 0.6, size_tol: float = 0.35, max_circles: int = 10):
        self.cam, self.R = cam, ball_radius
        self.range_m = range_m
        self.r_min = max(5, int(0.75 * cam.fx * ball_radius / range_m[1]))
        self.r_max = int(1.3 * cam.fx * ball_radius / range_m[0])
        self.p2, self.ncc_min, self.size_tol, self.max_circles = hough_param2, ncc_min, size_tol, max_circles
        self.p2_track = 0.65  # inside the small window around a tracked ball
        self.accept = None  # optional check of a 3D candidate (same as StereoBallFinder.accept)
        self.last_cands: tuple[list, list] = ([], [])

    def circles(self, img: np.ndarray, roi=None) -> np.ndarray:
        x0, y0 = 0, 0
        if roi is not None:  # (x0, y0, x1, y1): search only there (speed)
            x0, y0, x1, y1 = (int(v) for v in roi)
            x0, y0 = max(0, x0), max(0, y0)
            img = img[y0:max(y0 + 1, min(img.shape[0], y1)), x0:max(x0 + 1, min(img.shape[1], x1))]
            if img.shape[0] < 2 * self.r_min + 4 or img.shape[1] < 2 * self.r_min + 4:
                return np.zeros((0, 3))
        g = cv2.GaussianBlur(img, (5, 5), 1.2)
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=12, param1=60, param2=self.p2,
                             minRadius=self.r_min, maxRadius=min(self.r_max, 60))
        if c is None:
            return np.zeros((0, 3))
        c = c[0][: self.max_circles].copy()
        c[:, 0] += x0
        c[:, 1] += y0
        return c

    def _disparity(self, L, R, u: float, v: float, r: float):
        """Sub-pixel disparity of the ball patch (left) along row v of the right image, and the NCC peak."""
        h, w = L.shape
        half = int(round(r)) + 3
        u0, v0 = int(round(u)), int(round(v))
        if v0 - half < 0 or v0 + half >= h or u0 - half < 0 or u0 + half >= w:
            return None
        tmpl = L[v0 - half:v0 + half + 1, u0 - half:u0 + half + 1]
        if float(tmpl.std()) < 3.0:
            return None
        # expected disparity from the image size: z = fx R / r, d = fx B / z = B r / R; search 0.5x .. 1.8x of it
        d_exp = self.cam.baseline * r / self.R
        d_lo, d_hi = max(1.0, 0.5 * d_exp), min(1.8 * d_exp + 4, u0 - half)
        if d_hi <= d_lo + 2:
            return None
        x_lo, x_hi = int(u0 - d_hi) - half, int(u0 - d_lo) + half + 1
        strip = R[v0 - half:v0 + half + 1, max(0, x_lo):x_hi]
        if strip.shape[1] <= tmpl.shape[1]:
            return None
        res = cv2.matchTemplate(strip, tmpl, cv2.TM_CCOEFF_NORMED)[0]
        k = int(np.argmax(res))
        peak = float(res[k])
        dk = 0.0
        if 0 < k < len(res) - 1:  # parabola through the peak and its neighbours
            a, b, c = res[k - 1], res[k], res[k + 1]
            den = a - 2 * b + c
            dk = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
        u_r = max(0, x_lo) + k + dk + half  # center of the matched patch in the right image
        return u0 - u_r, peak  # the patch is centered on the rounded u0 in both images: disparity = u0 - u_r

    def find(self, L: np.ndarray, R: np.ndarray, p_pred: np.ndarray | None = None, roi=None) -> Found | None:
        if p_pred is not None:  # tracking: small window around the prediction, more permissive circle threshold
            uL, vL, _, _ = self.cam.project(p_pred)
            z = float(self.cam.to_cam(p_pred)[2])
            if z > 0.1 and np.isfinite(uL):
                r_exp = self.cam.fx * self.R / z
                m = 2.5 * r_exp + 25
                p2 = self.p2
                self.p2 = self.p2_track
                try:
                    hit = self._find(L, R, p_pred, (uL - m, vL - m, uL + m, vL + m))
                finally:
                    self.p2 = p2
                if hit is not None:
                    return hit
        return self._find(L, R, p_pred, roi)

    def _find(self, L: np.ndarray, R: np.ndarray, p_pred: np.ndarray | None, roi) -> Found | None:
        best, best_score = None, -1e9
        cands = []
        for u, v, r in self.circles(L, roi):
            if u < r + 2 or v < r + 2 or u > L.shape[1] - r - 2 or v > L.shape[0] - r - 2:
                continue  # cut by the image border: an arc, not a ball
            m = self._disparity(L, R, u, v, r)
            if m is None:
                continue
            d, ncc = m
            if ncc < self.ncc_min or d <= 0.5:
                continue
            z = self.cam.fx * self.cam.baseline / d
            if not self.range_m[0] <= z <= self.range_m[1]:
                continue
            size_err = abs(r / (self.cam.fx * self.R / z) - 1.0)
            if size_err > self.size_tol:
                continue
            p = self.cam.triangulate(u, v, u - d, v)
            if p is None or (self.accept is not None and not self.accept(p)):
                continue
            score = ncc - size_err
            if p_pred is not None:
                score -= 2.0 * min(float(np.linalg.norm(p - p_pred)), 0.3)  # prefer the tracked ball
            cands.append((u, v, r))
            if score > best_score:
                best_score = score
                best = Found(p, Detection(u, v, r, 1.0, ncc), Detection(u - d, v, r, 1.0, ncc), "circle", p_pred is None)
        self.last_cands = ([Detection(u, v, r, 1.0, 0.0) for u, v, r in cands], [])
        return best
