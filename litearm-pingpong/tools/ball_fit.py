#!/usr/bin/env python3
"""Precise centre of a STILL coloured ball near a known pixel (camera calibration, reference points).

A plain HSV colour box + minimum enclosing circle is not used: under warm LED light the ball's SHADOW on the white
paddle is brownish-orange (OpenCV H 13-16, S 100-150) and passes an orange box, while the lamp-lit top of the ball is
bright yellow (H 20-25) and the lit edge loses saturation. The blob becomes "shadow + half a ball" and its enclosing
circle sits beside the ball (up to ~1 radius off).

Instead: Lab CHROMA (how colourful, sqrt(a^2 + b^2)) instead of HSV saturation -- HSV S is high for any dark pixel, so
a shadow looks "saturated"; in chroma the ball is ~50-80, its shadow ~25-40, the paddle / curtain ~10-17. The
threshold is set between the ball's own chroma and its surroundings', holes (specular highlights) are filled, and a
circle is fitted to the blob OUTLINE with RANSAC: outline pieces that belong to a shadow tail or to a highlight bite
do not lie on the ball's circle and are ignored.

    from ball_fit import fit_ball
    res = fit_ball(bgr, (u_guess, v_guess), r_guess)   # -> dict(u, v, r, inliers, rms) or None
"""

from __future__ import annotations

import cv2
import numpy as np


def chroma_hue(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
    return np.hypot(a, b), np.degrees(np.arctan2(b, a))


def circle_from_3(p):
    (x1, y1), (x2, y2), (x3, y3) = p
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    ux = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    uy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return ux, uy, float(np.hypot(x1 - ux, y1 - uy))


def circle_lsq(pts):
    """Algebraic (Kasa) circle fit, then a few Gauss-Newton steps on the geometric distance."""
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    c, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    u, v = c[0], c[1]
    r = np.sqrt(max(c[2] + u * u + v * v, 1e-9))
    for _ in range(10):
        dx, dy = x - u, y - v
        d = np.hypot(dx, dy) + 1e-9
        J = np.c_[-dx / d, -dy / d, -np.ones(len(x))]
        res = d - r
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        u, v, r = u + step[0], v + step[1], r + step[2]
        if np.abs(step).max() < 1e-4:
            break
    return float(u), float(v), float(r)


def fit_ball(bgr, guess, r_guess, hue_range=(-10.0, 115.0), rng=None, window: float = 3.0):
    """Ball centre near `guess` (pixel), radius about r_guess. hue_range = Lab hue angle (deg) of the ball:
    orange-red ~30, orange-yellow ~60-95 (the default covers both). None if no ball-like circle is found."""
    rng = rng or np.random.default_rng(0)
    H, W = bgr.shape[:2]
    R = int(max(12, window * r_guess))  # search window half size
    x0, y0 = int(max(0, guess[0] - R)), int(max(0, guess[1] - R))
    x1, y1 = int(min(W, guess[0] + R)), int(min(H, guess[1] + R))
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    C, hue = chroma_hue(crop)
    hue_ok = (hue >= hue_range[0]) & (hue <= hue_range[1])
    gx, gy = guess[0] - x0, guess[1] - y0
    yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    core = np.hypot(xx - gx, yy - gy) <= min(window, 2.2) * r_guess  # other colourful things farther away (yellow
    cand = C[hue_ok & core]                                            # arm parts, red table) must not count
    if cand.size < 20:
        return None
    c_ball = float(np.percentile(cand, 90))  # the most colourful pixels near the guess = the ball
    c_bg = float(np.median(C))  # most of the window is paddle / background
    if c_ball < c_bg + 12:  # nothing clearly more colourful than the surroundings
        return None
    thr = 0.5 * (c_ball + c_bg)
    m = ((C >= thr) & hue_ok).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    overlap = [int(((lab == k) & core).sum()) for k in range(n)]
    best = max(range(1, n), key=lambda k: overlap[k])  # the blob that fills the region around the guess
    if overlap[best] < 10:
        return None
    blob = (lab == best).astype(np.uint8) * 255
    # fill holes (specular highlights inside the ball)
    ff = blob.copy()
    cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 255)
    blob = blob | cv2.bitwise_not(ff)
    cnts = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not cnts:
        return None
    pts = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    if len(pts) < 12:
        return None
    # RANSAC circle on the outline
    best_in, best_c = None, None
    for _ in range(150):
        c = circle_from_3(pts[rng.choice(len(pts), 3, replace=False)])
        if c is None or not (0.5 * r_guess <= c[2] <= 1.8 * r_guess):
            continue
        inl = np.abs(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) - c[2]) < 1.2
        if best_in is None or inl.sum() > best_in.sum():
            best_in, best_c = inl, c
    if best_in is None or best_in.sum() < 0.35 * len(pts):
        return None
    u, v, r = circle_lsq(pts[best_in])
    d = np.hypot(pts[best_in, 0] - u, pts[best_in, 1] - v) - r
    return {"u": u + x0, "v": v + y0, "r": r, "inliers": float(best_in.mean()), "rms": float(np.sqrt(np.mean(d * d))),
            "chroma_ball": c_ball, "chroma_bg": c_bg}
