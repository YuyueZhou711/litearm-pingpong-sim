"""Pick the ball among stereo blob candidates: epipolar line, positive disparity, image size consistent with the
triangulated distance (a 40 mm ball at that range), and a plausible workspace position."""

from __future__ import annotations

import numpy as np

from .camera import StereoCamera
from .detector import Detection


def match_stereo(cam: StereoCamera, left: list[Detection], right: list[Detection], ball_radius: float,
                 max_dv_px: float = 2.0, size_tol: float = 0.35,
                 workspace=((-0.2, 1.2), (-0.8, 0.8), (0.05, 1.3))):
    """Returns (p_base, left_det, right_det) of the best consistent pair, or None."""
    best, best_score = None, -1.0
    for dl in left:
        for dr in right:
            if abs(dl.v - dr.v) > max_dv_px or dl.u - dr.u <= 0.5:
                continue
            p = cam.triangulate(dl.u, dl.v, dr.u, dr.v)
            if p is None or not all(lo <= c <= hi for c, (lo, hi) in zip(p, workspace)):
                continue
            r_exp = cam.radius_px(p, ball_radius)
            if abs(dl.radius_px / r_exp - 1.0) > size_tol or abs(dr.radius_px / r_exp - 1.0) > size_tol:
                continue
            size_fit = np.exp(-((dl.radius_px / r_exp - 1.0) / 0.15) ** 2 - ((dr.radius_px / r_exp - 1.0) / 0.15) ** 2)
            score = dl.score * dr.score * size_fit
            if score > best_score:
                best, best_score = (p, dl, dr), score
    return best
