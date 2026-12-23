#!/usr/bin/env python3
"""Simple, fixed-rule colour segmentation of the ball (no prediction windows, no paddle search, no guessing).

1. learn(img, click): the user clicks the ball once. Its colour range (HSV box) is learned from the ball's own
   pixels: as loose as possible so the whole ball (also its lamp-lit side) is in, while as few other pixels of the
   image as possible (shadow, yellow arm parts, table) pass. Returns a BallColor (box + the ball's size).
2. BallColor.find(img): the SAME rule on every frame -- pixels in the box -> blobs -> keep blobs of the ball's size
   (0.4-2.5 x its area) and round (filled-ness >= 0.6) -> exactly ONE such blob = the ball, centre = its centroid
   (holes filled). Zero or several -> None + the reason ("none" / "N candidates"): never a guess.
"""

from __future__ import annotations

import cv2
import numpy as np


def hue_dist(h, h0):
    return np.abs(((h.astype(float) - h0 + 90.0) % 180.0) - 90.0)


def fill_holes(m):
    ff = m.copy()
    cv2.floodFill(ff, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 255)
    return m | cv2.bitwise_not(ff)


class BallColor:
    def __init__(self, h0, hw, s_min, v_min, area, r):
        self.h0, self.hw, self.s_min, self.v_min = float(h0), float(hw), float(s_min), float(v_min)
        self.area, self.r = float(area), float(r)

    def to_dict(self):
        return {"h0": self.h0, "hw": self.hw, "s_min": self.s_min, "v_min": self.v_min, "area": self.area, "r": self.r}

    @classmethod
    def from_dict(cls, d):
        return cls(d["h0"], d["hw"], d["s_min"], d["v_min"], d["area"], d["r"])

    def mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m = ((hue_dist(hsv[..., 0], self.h0) <= self.hw) & (hsv[..., 1] >= self.s_min)
             & (hsv[..., 2] >= self.v_min)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    def blobs(self, m):
        """Ball-like blobs: size within 0.4-2.5 x the learned ball area, filled >= 0.6 of their enclosing circle."""
        out = []
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        for k in range(1, n):
            a = st[k, cv2.CC_STAT_AREA]
            if not 0.4 * self.area <= a <= 2.5 * self.area:
                continue
            comp = fill_holes((lab == k).astype(np.uint8) * 255)
            cnts = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            c = max(cnts, key=cv2.contourArea)
            (u, v), r = cv2.minEnclosingCircle(c)
            a_f = cv2.contourArea(c)
            if a_f / (np.pi * r * r) < 0.6:
                continue
            M = cv2.moments(comp, binaryImage=True)
            out.append({"u": M["m10"] / M["m00"], "v": M["m01"] / M["m00"], "r": float(np.sqrt(a_f / np.pi)),
                        "area": float(a_f), "fill": float(a_f / (np.pi * r * r))})
        return out

    def find(self, bgr):
        """-> (ball dict or None, reason)."""
        bs = self.blobs(self.mask(bgr))
        if len(bs) == 1:
            return bs[0], "ok"
        return None, ("none" if not bs else f"{len(bs)} candidates")


def learn(bgr, click, keep_min=0.95, *, seed_hue_width=15):
    """Colour range from the ball under the clicked pixel. Returns (BallColor, info) or (None, reason)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, W = hsv.shape[:2]
    cx, cy = int(round(click[0])), int(round(click[1]))
    yy, xx = np.mgrid[0:H, 0:W]
    core = np.hypot(xx - cx, yy - cy) <= 4
    hc, sc, vc = (hsv[..., k][core] for k in range(3))
    h0 = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(hc.astype(float) * 2))))) / 2.0) % 180.0
    # the ball region: pixels around the click of similar hue and colourful enough, connected to the click
    rough = ((hue_dist(hsv[..., 0], h0) <= seed_hue_width) & (hsv[..., 1] >= 0.45 * np.median(sc))
             & (hsv[..., 2] >= 0.35 * np.median(vc))).astype(np.uint8) * 255
    rough = cv2.morphologyEx(rough, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(rough)
    k = lab[cy, cx]
    if k == 0:
        return None, "clicked pixel is not on a coloured ball"
    ball = fill_holes((lab == k).astype(np.uint8) * 255) > 0
    cnts = cv2.findContours(ball.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    c = max(cnts, key=cv2.contourArea)
    (u, v), r_enc = cv2.minEnclosingCircle(c)
    # keep the round core of that region (a shadow tail attached to it is not ball): pixels within the radius that
    # has the ball's area around the region's densest point
    r_ball = float(np.sqrt(cv2.contourArea(c) / np.pi))
    dt = cv2.distanceTransform(ball.astype(np.uint8), cv2.DIST_L2, 5)
    _, r_in, _, (px, py) = cv2.minMaxLoc(dt)
    r_ball = min(r_ball, 1.15 * r_in)
    disc = np.hypot(xx - px, yy - py) <= r_ball
    ball_px = hsv[disc & ball]
    rest = hsv[~(np.hypot(xx - px, yy - py) <= 1.6 * r_ball)][::3]
    dh_b, dh_r = hue_dist(ball_px[:, 0], h0), hue_dist(rest[:, 0], h0)
    best = None
    for hw in (6, 8, 10, 12, 15, 18, 22):
        for sq in (1, 3, 5, 10, 20):
            s_min = float(np.percentile(ball_px[:, 1], sq))
            for vq in (1, 3, 5, 10, 20):
                v_min = float(np.percentile(ball_px[:, 2], vq))
                keep = float(np.mean((dh_b <= hw) & (ball_px[:, 1] >= s_min) & (ball_px[:, 2] >= v_min)))
                if keep < keep_min:
                    continue
                fp = float(np.mean((dh_r <= hw) & (rest[:, 1] >= s_min) & (rest[:, 2] >= v_min)))
                if best is None or (fp, -keep) < (best[0], -best[1]):
                    best = (fp, keep, hw, s_min, v_min)
    if best is None:
        return None, "the ball's colour is too uneven"
    fp, keep, hw, s_min, v_min = best
    bc = BallColor(h0, hw, s_min, v_min, np.pi * r_ball ** 2, r_ball)
    found, why = bc.find(bgr)
    others = [b for b in bc.blobs(bc.mask(bgr)) if np.hypot(b["u"] - px, b["v"] - py) > r_ball]
    info = {"centre": (float(px), float(py)), "r": r_ball, "keep": keep, "other_pixels": fp, "other_ballike": len(others),
            "unique": found is not None, "box": bc.to_dict()}
    return bc, info
