#!/usr/bin/env python3
"""Record the D435i (infrared stereo 90 fps, or colour 60 fps) and the top USB camera at the same time, with the
ball found in every frame.

    python tools/two_camera_capture.py --seconds 25            # D435i infrared 90 Hz
    python tools/two_camera_capture.py --seconds 25 --d435 color
    python3 tools/two_cam_coverage.py            # analyse the newest recording (heights, detection rates, latency)
(normally started by real/goto_pose.py --backend real --record 25, which first levels the paddle)

Steps (Chinese prompts in the terminal):
  1) empty paddle, hands out of the view, Enter   -> "empty" image of each camera (median of a few frames)
  2) ball RESTING on the paddle centre, Enter     -> the difference to the empty image is the ball: its position,
     size and real colour (infrared: grey level) in each camera. The colour range (infrared: grey-level window) is
     tuned on the ball's own pixels against all other pixels of the scene, and the result says how separable the
     ball is: how many scene pixels look like the ball, and how many ball-like blobs the finder sees in the EMPTY
     scene (must be 0).
  3) Enter, then drop the ball from ~30 cm a few times -> recording.
Every frame is searched twice: "colour / brightness only" (what a live tracker can do: colour or grey level + size
+ roundness) and "+ changed" (only pixels that differ from the empty image: robust offline, used for the coverage
analysis). Infrared: the right image is searched too (stereo depth), and the ball-vs-surroundings contrast of every
detection is stored (the infrared images have no colour: the ball is only visible by being brighter or darker than
what is behind it).

Before the steps the D435i accelerometer is read (camera "up", for heights above the paddle without any robot
calibration) and the D435i exposure is set (--exposure 0 = automatic: mean brightness ~70; at most 10 ms colour,
4 ms infrared, then more gain). The infrared laser projector is switched off (its dot pattern would cover the ball).
Timestamps: D435i "t" = global timestamp of the exposure (s), "th" = host time when Python got the frame;
top camera "th" = host time after cap.read(), "tb" = V4L2 buffer time (monotonic; + "wall_minus_mono" = wall).
Ctrl+C during recording or processing keeps what was recorded / processed so far.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BOX = {"orange": (-12, 18, 100, 80), "cyan": (78, 108, 70, 45)}  # h_lo, h_hi, s_min, v_min (OpenCV H 0-180)


# ----------------------------------------------------------------------------------------------------------------
# ball finder
# ----------------------------------------------------------------------------------------------------------------
class BallFinder:
    """HSV colour box (the hue range may wrap around 0/180) + size and roundness gates around r_ref, the ball's
    radius (px) when it lies on the paddle. Picks the roundest blob of the right size, not the biggest one."""

    def __init__(self, h_lo, h_hi, s_min, v_min, r_ref=None, r_range=(4.0, 25.0)):
        self.h_lo, self.h_hi, self.s_min, self.v_min = int(h_lo), int(h_hi), int(s_min), int(v_min)
        self.r_ref = r_ref
        self.r_range = r_range

    def box(self):
        return {"h_lo": self.h_lo, "h_hi": self.h_hi, "s_min": self.s_min, "v_min": self.v_min, "r_ref": self.r_ref}

    def mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lo, hi, s, v = self.h_lo, self.h_hi, self.s_min, self.v_min
        if lo < 0:
            m = cv2.inRange(hsv, (0, s, v), (hi, 255, 255)) | cv2.inRange(hsv, (180 + lo, s, v), (180, 255, 255))
        elif hi > 179:
            m = cv2.inRange(hsv, (lo, s, v), (180, 255, 255)) | cv2.inRange(hsv, (0, s, v), (hi - 180, 255, 255))
        else:
            m = cv2.inRange(hsv, (lo, s, v), (hi, 255, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    def candidates(self, m):
        if self.r_ref:
            rs_lo, rs_hi, r_hi = 0.5 * self.r_ref, 1.7 * self.r_ref, 3.0 * self.r_ref  # a falling ball is smeared
        else:
            rs_lo, rs_hi, r_hi = self.r_range[0], self.r_range[1], 2.5 * self.r_range[1]
        a_min = max(12.0, 0.3 * np.pi * rs_lo ** 2)
        out = []
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            area = cv2.contourArea(c)
            if area < a_min or len(c) < 5:
                continue
            (u, v), r = cv2.minEnclosingCircle(c)
            (_, _), (a1, a2), _ = cv2.fitEllipse(c)
            r_s = 0.5 * min(a1, a2)
            fill = area / max(1.0, np.pi * r * r)
            if not (rs_lo <= r_s <= rs_hi and r <= r_hi and fill >= 0.4):
                continue
            size_err = abs(np.log(r_s / self.r_ref)) if self.r_ref else 0.0
            out.append({"u": float(u), "v": float(v), "r": float(r), "rs": float(r_s), "fill": float(fill),
                        "elong": float(max(a1, a2) / max(1.0, min(a1, a2))), "score": float(fill * np.exp(-size_err))})
        return out

    def find_in(self, m):
        cs = self.candidates(m)
        return max(cs, key=lambda c: c["score"]) if cs else None

    def find(self, bgr):
        return self.find_in(self.mask(bgr))


class GrayFinder(BallFinder):
    """Infrared (grey) images: grey-level window [g_lo, g_hi] + the same size and roundness gates."""

    def __init__(self, g_lo, g_hi, r_ref=None, r_range=(4.0, 25.0)):
        self.g_lo, self.g_hi = int(round(g_lo)), int(round(g_hi))
        self.r_ref = r_ref
        self.r_range = r_range

    def box(self):
        return {"g_lo": self.g_lo, "g_hi": self.g_hi, "r_ref": self.r_ref}

    def mask(self, img):
        m = cv2.inRange(img, self.g_lo, self.g_hi)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def ring_contrast(img, b):
    """Grey level inside the found ball and in a ring around it (1.4-2.2 radii): how visible it is."""
    u, v, r = b["u"], b["v"], max(2.0, b.get("rs", b["r"]))
    R = int(2.3 * r) + 2
    x0, y0 = max(0, int(u) - R), max(0, int(v) - R)
    roi = img[y0:int(v) + R + 1, x0:int(u) + R + 1]
    if roi.size == 0:
        return None, None
    yy, xx = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
    d = np.hypot(xx + x0 - u, yy + y0 - v)
    inner, ring = roi[d < 0.7 * r], roi[(d > 1.4 * r) & (d < 2.2 * r)]
    if inner.size == 0 or ring.size == 0:
        return None, None
    return float(np.median(inner)), float(np.median(ring))


def changed(img, empty, thr=None):
    """Pixels that differ from the empty-scene image (dilated a bit so a smeared ball keeps its edges)."""
    d = cv2.absdiff(img, empty)
    if d.ndim == 3:
        d = d.max(axis=2)
    m = (d > (thr or (30 if img.ndim == 3 else 15))).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.dilate(m, np.ones((7, 7), np.uint8))


def find_both(fin: BallFinder, empty, img):
    """(ball found with colour AND a change vs the empty scene, ball found with colour only). Each result carries
    n_cand = how many ball-like blobs there were: the analysis uses only frames with exactly one (no guessing)."""
    m = fin.mask(img)
    cc = fin.candidates(m)
    bc = max(cc, key=lambda c: c["score"]) if cc else None
    if bc is not None:
        bc["n_cand"] = len(cc)
    if empty is None:
        return bc, bc
    cs = fin.candidates(m & changed(img, empty))
    b = max(cs, key=lambda c: c["score"]) if cs else None
    if b is not None:
        b["n_cand"] = len(cs)
        b["cands"] = [[round(c["u"], 2), round(c["v"], 2), round(c["rs"], 2)] for c in cs]
    return b, bc


def locate_ball(empty, img):
    """The ball put on the paddle = the roundest changed blob between the two images. Returns its centre, radius
    and a mask of its inner pixels (edges removed: they mix with the background), or None."""
    d = cv2.absdiff(img, empty)
    hsv = None
    if d.ndim == 3:
        m = (d.max(axis=2) > 30).astype(np.uint8) * 255
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m &= ((hsv[..., 1] > 50).astype(np.uint8) * 255)  # the ball is coloured; its shadow on the paddle is not
    else:
        m = (d > 15).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    best = None
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(c)
        if area < 30:
            continue
        (u, v), r = cv2.minEnclosingCircle(c)
        fill = area / (np.pi * r * r)
        if fill < 0.5 or r > 80:
            continue
        if best is None or area * fill > best[0]:
            best = (area * fill, u, v, r, c)
    if best is None:
        return None
    _, u, v, r, c = best
    sel = np.zeros(m.shape, np.uint8)
    cv2.drawContours(sel, [c], -1, 255, -1)
    sel = cv2.erode(sel, np.ones((3, 3), np.uint8))
    return {"u": float(u), "v": float(v), "r": float(r), "sel": sel, "hsv": hsv}


def tune_boxes(ball_hsv, bg_hsv, keep_min=0.9):
    """HSV boxes that keep >= keep_min of the resting ball's pixels and let through at most 0.5 % of the other scene
    pixels (or the fewest possible), LOOSEST first: a smeared, falling ball is paler and darker than the resting
    one. Hue is measured around the ball's main hue (circular, OpenCV 0-180)."""
    hist = np.bincount(ball_hsv[:, 0].astype(int), minlength=180)[:180]
    k = np.convolve(np.r_[hist[-5:], hist, hist[:5]], np.ones(11), "valid")
    h0 = int(np.argmax(k))

    def dh(h):
        return ((h.astype(float) - h0 + 90) % 180) - 90

    def levels(x):
        p1 = float(np.percentile(x, 1))
        return sorted({round(c, 1) for c in [0.6 * p1, 0.8 * p1] + [float(np.percentile(x, q)) for q in (1, 3, 5, 10, 20, 30)]})

    db, dg = np.abs(dh(ball_hsv[:, 0])), np.abs(dh(bg_hsv[:, 0]))
    Sb, Vb, Sg, Vg = ball_hsv[:, 1], ball_hsv[:, 2], bg_hsv[:, 1], bg_hsv[:, 2]
    rows = []
    for hw in (5, 7, 9, 12, 15, 20, 25):
        ib, ig = db <= hw, dg <= hw
        for s_min in levels(Sb):
            sb, sg = ib & (Sb >= s_min), ig & (Sg >= s_min)
            for v_min in levels(Vb):
                keep = float(np.mean(sb & (Vb >= v_min)))
                if keep >= keep_min:
                    rows.append({"h0": h0, "hw": hw, "s_min": s_min, "v_min": v_min, "keep": keep,
                                 "fp": float(np.mean(sg & (Vg >= v_min)))})
    if not rows:
        return []
    fp_best = min(r["fp"] for r in rows)
    ok = [r for r in rows if r["fp"] <= max(0.005, fp_best)]
    return sorted(ok, key=lambda r: -(r["hw"] / 25.0 + (255.0 - r["s_min"]) / 255.0 + (255.0 - r["v_min"]) / 255.0))


def tune_gray(ball, bg, keep_min=0.9):
    """Grey-level windows [lo, hi] that keep >= keep_min of the resting ball's pixels and let through at most 0.5 %
    of the other scene pixels (or the fewest possible), WIDEST first."""
    ball, bg = ball.astype(float).ravel(), bg.astype(float).ravel()

    def p(q):
        return float(np.percentile(ball, q))

    los = sorted({max(0.0, round(x, 1)) for x in (0.0, 0.6 * p(1), 0.8 * p(1), p(1), p(3), p(5), p(10))})
    his = sorted({min(255.0, round(x, 1)) for x in (255.0, p(99) + 0.4 * (255 - p(99)), p(99) + 0.2 * (255 - p(99)),
                                                   p(99), p(97), p(95), p(90))})
    rows = []
    for lo in los:
        for hi in his:
            if hi <= lo:
                continue
            keep = float(np.mean((ball >= lo) & (ball <= hi)))
            if keep >= keep_min:
                rows.append({"lo": lo, "hi": hi, "keep": keep, "fp": float(np.mean((bg >= lo) & (bg <= hi)))})
    if not rows:
        return []
    fp_best = min(r["fp"] for r in rows)
    ok = [r for r in rows if r["fp"] <= max(0.005, fp_best)]
    return sorted(ok, key=lambda r: -(r["hi"] - r["lo"]))


def find_top_device(name: str = "5MP USB Camera"):
    """/dev/videoN of the top camera: $REBOT_TOP_CAMERA if set (another camera model: its N), else found by name
    (numbers change after a reboot)."""
    if os.environ.get("REBOT_TOP_CAMERA"):
        return int(os.environ["REBOT_TOP_CAMERA"])
    for q in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda x: int(x.name[5:])):
        try:
            if name in (q / "name").read_text():
                return int(q.name[5:])
        except OSError:
            pass
    return None


# ----------------------------------------------------------------------------------------------------------------
# cameras
# ----------------------------------------------------------------------------------------------------------------
def gravity_up(mode: str, seconds: float = 0.7):
    """Unit 'up' vector in the frame of the D435i camera used (colour, or left infrared), OpenCV axes (x right,
    y down, z forward), from the accelerometer, and |a|. (None, 0) if it cannot be read."""
    try:
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.accel)
        if mode == "color":
            cfg.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
        else:
            cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 30)
        prof = pipe.start(cfg)
        cam = prof.get_stream(rs.stream.color) if mode == "color" else prof.get_stream(rs.stream.infrared, 1)
        ext = prof.get_stream(rs.stream.accel).get_extrinsics_to(cam)
        R = np.asarray(ext.rotation, dtype=float).reshape(3, 3).T  # librealsense: column-major
        acc, t_end = [], time.time() + seconds
        try:
            while time.time() < t_end:
                for f in pipe.wait_for_frames(2000):
                    if f.is_motion_frame() and f.get_profile().stream_type() == rs.stream.accel:
                        d = f.as_motion_frame().get_motion_data()
                        acc.append([d.x, d.y, d.z])
        finally:
            pipe.stop()
        a = R @ np.mean(acc, axis=0)  # specific force at rest = -gravity = "up"
        return (a / np.linalg.norm(a)).tolist(), float(np.linalg.norm(a))
    except Exception as e:  # noqa: BLE001
        print("  (加速度计没读到：", e, ")")
        return None, 0.0


class Cams:
    """D435i (mode 'color': colour 848x480 @ 60; mode 'ir': both infrared cameras 848x480 @ 90, laser off) + top
    USB camera (1280x720 MJPG @ 30). grab() -> (exposure time s, left/colour image, right image or None)."""

    def __init__(self, mode: str, exposure: int, gain: int, top_device):
        self.mode = mode
        self.pipe, cfg = rs.pipeline(), rs.config()
        if mode == "color":
            cfg.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 60)
        else:
            cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 90)
            cfg.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 90)
        prof = self.pipe.start(cfg)
        if mode == "color":
            self.sensor = prof.get_device().first_color_sensor()
            self.sensor.set_option(rs.option.enable_auto_exposure, 0)
            self.sensor.set_option(rs.option.enable_auto_white_balance, 0)
            self.sensor.set_option(rs.option.white_balance, 4600)
            vp = prof.get_stream(rs.stream.color).as_video_stream_profile()
            self.baseline, self.fps = 0.0, 60
            self.exp_range, self.gain_max, self.exp_unit_ms = (10, 100), 128, 0.1  # colour: 0.1 ms units, <= 10 ms
        else:
            self.sensor = prof.get_device().first_depth_sensor()
            self.sensor.set_option(rs.option.emitter_enabled, 0)  # no laser dot pattern on the ball
            self.sensor.set_option(rs.option.enable_auto_exposure, 0)
            vp = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
            vp2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
            self.baseline, self.fps = float(abs(vp.get_extrinsics_to(vp2).translation[0])), 90
            self.exp_range, self.gain_max, self.exp_unit_ms = (100, 4000), 248, 0.001  # infrared: microseconds, <= 4 ms
        self.K = vp.get_intrinsics()
        # infrared defaults from tools/light_test.py (2026-12-06, BRIGHT white LEDs): 1 ms / gain 80 -> ball ~80
        # against the curtain ~47, noise ~0.5 (dim LEDs: --exposure 2000 --gain 96). NOT automatic: the scene is dark on average, an auto exposure aiming at the mean
        # brightness raises the gain until the bright ball saturates (at 3 ms / gain 248 it was lost).
        self.gain = gain if gain > 0 else (128 if mode == "color" else 80)
        self.sensor.set_option(rs.option.gain, self.gain)
        self.exposure = exposure if exposure > 0 else (60 if mode == "color" else 1000)
        self.sensor.set_option(rs.option.exposure, self.exposure)
        from calib_top_intrinsics import open_top  # retries + names the program that keeps the camera busy

        try:
            self.cap = open_top(top_device)
        except RuntimeError as e:
            self.pipe.stop()
            print(e)
            raise SystemExit(1)
        self.domain = "?"
        for _ in range(30):
            fs = self.pipe.wait_for_frames(2000)
            f = fs.get_color_frame() if mode == "color" else fs.get_infrared_frame(1)
            self.domain = str(f.get_frame_timestamp_domain())
            self.cap.read()
        if exposure <= 0 and mode == "color":
            self.auto_exposure()

    def grab(self):
        fs = self.pipe.wait_for_frames(2000)
        if self.mode == "color":
            f = fs.get_color_frame()
            return f.get_timestamp() / 1000.0, np.asanyarray(f.get_data()).copy(), None
        fl, fr = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
        return (fl.get_timestamp() / 1000.0, np.asanyarray(fl.get_data()).copy(),
                np.asanyarray(fr.get_data()).copy())

    def top(self, n: int):
        out = []
        for _ in range(n):
            ok, f = self.cap.read()
            if ok:
                out.append(f)
        return out

    def auto_exposure(self, target: float = 70.0):
        """Exposure scaled until the mean brightness is ~target, at most exp_range[1] (a falling ball smears); if
        that is still too dark, more gain."""
        lo, hi = self.exp_range
        for _ in range(7):
            for _ in range(4):
                self.grab()
            b = float(np.mean(self.grab()[1]))
            want = self.exposure * target / max(b, 1.0)
            if want > 1.2 * hi and self.gain < self.gain_max:
                self.gain = int(min(self.gain_max, 1.6 * self.gain))
                self.sensor.set_option(rs.option.gain, self.gain)
            new = int(np.clip(want, lo, hi))
            if abs(new - self.exposure) < max(3, 0.05 * self.exposure) and want <= 1.2 * hi:
                break
            self.exposure = new
            self.sensor.set_option(rs.option.exposure, self.exposure)

    def snapshot(self):
        """Median of fresh frames of each camera (old queued frames dropped first): (left, right or None, top)."""
        for _ in range(6):
            self.grab()
        self.top(3)
        fr, t = [], []
        for k in range(15):  # interleaved: both cameras see the same moment (a rolling ball otherwise differs)
            fr.append(self.grab())
            if k % 3 == 1:
                t += self.top(1)
        L = np.median(np.array([f[1] for f in fr]), axis=0).astype(np.uint8)
        R = np.median(np.array([f[2] for f in fr]), axis=0).astype(np.uint8) if self.mode == "ir" else None
        return L, R, (np.median(np.array(t), axis=0).astype(np.uint8) if t else None)

    def close(self):
        self.pipe.stop()
        self.cap.release()


def reference(cam_name: str, empty, img, color: str, r_range):
    """Find the ball (difference to the empty image), tune the colour box (infrared: grey-level window) on its own
    pixels and test it on the empty scene."""
    gray = img is not None and img.ndim == 2
    what = "亮度" if gray else "颜色"

    def default(r_ref=None):
        return (GrayFinder(0, 255, r_ref=r_ref, r_range=r_range) if gray
                else BallFinder(*DEFAULT_BOX[color], r_ref=r_ref, r_range=r_range))

    if empty is None or img is None:
        return None, default()
    loc = locate_ball(empty, img)
    if loc is None:
        print(f"  [{cam_name}] 没找到球（两张图之间没有圆形的变化：球在画面里吗？手离开了吗？）→ 用默认{what}范围")
        return {"found": False}, default()
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    dist2 = (xx - loc["u"]) ** 2 + (yy - loc["v"]) ** 2
    far = dist2 > (3.0 * loc["r"]) ** 2
    if gray:
        ball_px, bg_px = img[loc["sel"] > 0], img[far][::3]
        boxes = tune_gray(ball_px, bg_px) or tune_gray(ball_px, bg_px, keep_min=0.75)

        def make_f(bx):
            return GrayFinder(bx["lo"], bx["hi"], r_ref=loc["r"])
    else:
        hsv = loc["hsv"]
        ball_px, bg_px = hsv[loc["sel"] > 0], hsv[far][::3]
        boxes = tune_boxes(ball_px, bg_px) or tune_boxes(ball_px, bg_px, keep_min=0.75)

        def make_f(bx):
            return BallFinder(bx["h0"] - bx["hw"], bx["h0"] + bx["hw"], bx["s_min"], bx["v_min"], r_ref=loc["r"])
    if not boxes:
        print(f"  [{cam_name}] 球的{what}太杂，调不出范围 → 用默认{what}范围")
        return {"found": True, "u": loc["u"], "v": loc["v"], "r": loc["r"], "separable": False}, default(loc["r"])

    def make(bx):
        f = make_f(bx)
        return f, f.candidates(f.mask(empty))

    # binary search (boxes sorted loose -> tight) for the loosest box that finds NO ball-like blob in the empty scene
    lo, hi = 0, len(boxes) - 1
    if make(boxes[hi])[1]:  # even the tightest one sees ball-like blobs: not separable, take the cleanest box
        box = min(boxes, key=lambda x: x["fp"])
    else:
        while lo < hi:
            mid = (lo + hi) // 2
            if make(boxes[mid])[1]:
                lo = mid + 1
            else:
                hi = mid
        box = boxes[lo]
    finder, false_empty = make(box)
    hit = finder.find(img)
    on_ball = hit is not None and np.hypot(hit["u"] - loc["u"], hit["v"] - loc["v"]) < max(4.0, 0.5 * loc["r"])
    ok = not false_empty and on_ball
    info = {"found": True, "u": loc["u"], "v": loc["v"], "r": loc["r"], "box": finder.box(), "keep": box["keep"],
            "fp": box["fp"], "false_empty": len(false_empty), "on_ball": bool(on_ball), "separable": bool(ok)}
    if gray:
        ring = img[(dist2 > (1.4 * loc["r"]) ** 2) & (dist2 < (2.2 * loc["r"]) ** 2)]
        info.update(G=float(np.median(ball_px)), G_ring=float(np.median(ring)))
        print(f"  [{cam_name}] 球在 ({loc['u']:.0f}, {loc['v']:.0f}) px，半径 {loc['r']:.1f} px；亮度 {info['G']:.0f}，"
              f"周围 {info['G_ring']:.0f}（差 {info['G'] - info['G_ring']:+.0f}）")
        print(f"           调好的亮度范围 {box['lo']:.0f}..{box['hi']:.0f}：保留球的 {100 * box['keep']:.0f}% 像素；画面其余部分 "
              f"{100 * box['fp']:.2f}% 的像素也在这个亮度；空画面里像球的块 {len(false_empty)} 个；有球的画面里"
              f"{'找对了球' if on_ball else '没找对球'}")
        print(f"           → {'只看亮度就分得开' if ok else '只看亮度分不开（背景里有和球一样亮的东西）'}")
    else:
        Hm = float(np.median(((ball_px[:, 0].astype(float) - box["h0"] + 90) % 180) - 90 + box["h0"]))
        info.update(H=Hm, S=float(np.median(ball_px[:, 1])), V=float(np.median(ball_px[:, 2])))
        print(f"  [{cam_name}] 球在 ({loc['u']:.0f}, {loc['v']:.0f}) px，半径 {loc['r']:.1f} px；颜色 H {Hm:.0f} "
              f"S {info['S']:.0f} V {info['V']:.0f}")
        print(f"           调好的颜色范围 H {box['h0'] - box['hw']}..{box['h0'] + box['hw']}，S >= {box['s_min']:.0f}，"
              f"V >= {box['v_min']:.0f}：保留球的 {100 * box['keep']:.0f}% 像素；画面其余部分 {100 * box['fp']:.2f}% 的像素"
              f"也是这个颜色；空画面里像球的色块 {len(false_empty)} 个；有球的画面里{'找对了球' if on_ball else '没找对球'}")
        print(f"           → {'颜色分得开' if ok else '颜色分不开（场景里有和球同色的东西，或灯光把颜色染了）'}")
    return info, finder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--d435", choices=["ir", "color"], default="ir",
                    help="ir = both infrared cameras 848x480 @ 90 fps (global shutter, stereo); color = 848x480 @ 60")
    ap.add_argument("--exposure", type=int, default=0,
                    help="D435i exposure (colour: 0.1 ms units, infrared: microseconds); 0 = automatic")
    ap.add_argument("--gain", type=int, default=0, help="D435i gain; 0 = default (colour 128, infrared 64, raised if dark)")
    ap.add_argument("--top-device", type=int, default=None, help="/dev/videoN of the top camera (default: by name)")
    ap.add_argument("--color", choices=["orange", "cyan"], default="orange")
    ap.add_argument("--no-ref", action="store_true", help="skip the empty / ball-on-paddle reference steps")
    a = ap.parse_args()
    ir = a.d435 == "ir"
    top_dev = a.top_device if a.top_device is not None else find_top_device()
    if top_dev is None:
        print("没找到顶部相机（名字 '5MP USB Camera'）：插好了吗？可以用 --top-device N 或 REBOT_TOP_CAMERA=N 指定 /dev/videoN")
        raise SystemExit(1)
    out = ROOT / "logs" / "camera" / "two_cam" / time.strftime("%Y%m%d_%H%M%S")
    print("相机准备中（约 5 秒）...", flush=True)
    up, g = gravity_up(a.d435)
    cams = Cams(a.d435, a.exposure, a.gain, top_dev)
    K = cams.K
    d_mean = float(np.mean(cams.grab()[1]))
    t_img = cams.top(1)
    name = "D435i 红外（左右两路，90 fps，全局快门，激光投射器关）" if ir else "D435i 彩色（60 fps）"
    print(f"{name}：曝光 {cams.exposure * cams.exp_unit_ms:.2f} ms，增益 {cams.gain}，画面平均亮度 {d_mean:.0f}"
          + ("  ← 太暗：需要更多光（红外：卤素灯 / 阳光；LED 灯几乎没有红外）" if d_mean < 35 else "")
          + (f"；顶部相机 /dev/video{top_dev} 亮度 {np.mean(t_img[0]):.0f}" if t_img else "；顶部相机没有画面！"),
          flush=True)
    intr = {"fx": K.fx, "fy": K.fy, "ppx": K.ppx, "ppy": K.ppy, "w": K.width, "h": K.height, "model": str(K.model),
            "coeffs": list(K.coeffs)}
    summary = {"d435_mode": a.d435, "d435_fps": cams.fps, "d435_intrinsics": intr, "baseline_m": cams.baseline,
               "exposure_ms": cams.exposure * cams.exp_unit_ms, "gain": cams.gain, "color": a.color, "up": up,
               "accel_norm": g, "d435_timestamp_domain": cams.domain, "top_device": top_dev, "ref": {}}
    if ir:
        finders = {"d435": GrayFinder(0, 255, r_range=(4, 25)), "top": BallFinder(*DEFAULT_BOX[a.color], r_range=(4, 45))}
    else:
        finders = {"d435": BallFinder(*DEFAULT_BOX[a.color], r_range=(4, 25)),
                   "top": BallFinder(*DEFAULT_BOX[a.color], r_range=(4, 45))}
    empties = {"d435": None, "d435R": None, "top": None}
    finder_R = None
    out.mkdir(parents=True, exist_ok=True)
    try:
        if not a.no_ref:
            input("\n1) 拍子上【不要】放球，手和身体离开两个相机的画面 → 按回车 ")
            empties["d435"], empties["d435R"], empties["top"] = cams.snapshot()
            input("2) 把球【静止】放在拍子中心，手离开画面 → 按回车 ")
            ball_d, ball_dR, ball_t = cams.snapshot()
            for cam, emp, img, rr in (("d435", empties["d435"], ball_d, (4, 25)), ("top", empties["top"], ball_t, (4, 45))):
                info, finders[cam] = reference(cam, emp, img, a.color, rr)
                summary["ref"][cam] = info
                if emp is not None:
                    cv2.imwrite(str(out / f"{cam}_empty.jpg"), emp, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    cv2.imwrite(str(out / f"{cam}_ball.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ir and empties["d435R"] is not None:
                cv2.imwrite(str(out / "d435R_empty.jpg"), empties["d435R"], [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(out / "d435R_ball.jpg"), ball_dR, [cv2.IMWRITE_JPEG_QUALITY, 95])
                locR = locate_ball(empties["d435R"], ball_dR)
                refL = summary["ref"].get("d435") or {}
                if locR is not None and refL.get("found") and isinstance(finders["d435"], GrayFinder):
                    finder_R = GrayFinder(finders["d435"].g_lo, finders["d435"].g_hi, r_ref=locR["r"])
                    disp = refL["u"] - locR["u"]
                    summary["ref"]["d435_right"] = {"found": True, "u": locR["u"], "v": locR["v"], "r": locR["r"]}
                    if disp > 0.5:
                        print(f"  [d435 立体] 右图里球在 ({locR['u']:.0f}, {locR['v']:.0f}) px，视差 {disp:.1f} px → 距相机 "
                              f"{K.fx * cams.baseline / disp:.3f} m（用球的大小估计：{K.fx * 0.02 / refL['r']:.3f} m）")
                else:
                    print("  [d435 立体] 右图里没找到球：不做立体")
            from cam_check import check_against_calibration

            warns, sh = check_against_calibration({("ir" if ir else "color"): empties["d435"], "top": empties["top"]})
            summary["moved_vs_calibration"] = {k: list(v) for k, v in sh.items()}
            for w in warns:
                print("  ！" + w)
            if not warns and sh:
                print("  相机位置检查：和标定时相比 " + "，".join(f"{k} {np.hypot(v[0], v[1]):.1f} px" for k, v in sh.items()) + "（< 2 px，没动）")
            input(f"\n3) 球留在拍子上。按回车开始录制 {a.seconds:.0f} 秒；看到【开始】后数 2 秒再拿球，"
                  "在拍子正上方约 30 cm 松手，让它在拍子上弹几下再接住，尽量多来几次（5 次以上更准）")
    except (KeyboardInterrupt, EOFError):
        print("\n没有录制。")
        cams.close()
        raise SystemExit(1)

    (out / "d435").mkdir(exist_ok=True)
    (out / "top").mkdir(exist_ok=True)
    if finder_R is not None:
        (out / "d435R").mkdir(exist_ok=True)
    summary["wall_minus_mono"] = time.time() - time.monotonic()
    t0 = time.time()
    summary["t_start"] = t0
    stop = [t0 + a.seconds]
    rec = {"d435": [], "top": []}

    def top_loop():
        while time.time() < stop[0]:
            ok, f = cams.cap.read()
            t = time.time()
            if ok:
                rec["top"].append((t, cams.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, f))

    th = threading.Thread(target=top_loop)
    th.start()
    print(f"【开始】录制 {a.seconds:.0f} 秒", flush=True)
    last = None
    try:
        while time.time() < stop[0]:
            t, L, R = cams.grab()
            rec["d435"].append((t, time.time(), L, R))
            left = int(stop[0] - time.time() + 0.999)
            if left != last and left % 5 == 0 and left > 0:
                print(f"  还剩 {left} 秒", flush=True)
            last = left
    except KeyboardInterrupt:
        print("\n录制提前结束（Ctrl+C），处理已经录到的部分", flush=True)
    stop[0] = 0.0
    th.join()
    cams.close()
    print("【结束】正在找球、保存图片（约 40 秒，请等它完成）...", flush=True)
    from cam_check import image_shift

    for cam, idx in (("d435", 2), ("top", 2)):  # did a camera move DURING the recording (bumped table)?
        if empties[cam] is not None and rec[cam]:
            dx, dy, _ = image_shift(empties[cam], rec[cam][-1][idx])
            summary.setdefault("moved_during_recording", {})[cam] = [dx, dy]
            if np.hypot(dx, dy) > 2.0:
                print(f"  ！{cam} 在录制过程中移动了 {np.hypot(dx, dy):.1f} px（桌子 / 支架被碰了？）：这段录制和标定都不可靠",
                      flush=True)
    summary["interrupted"] = False
    try:
        for cam, frames in rec.items():
            fin, emp = finders[cam], empties[cam]
            found, found_c, found_r, ts, ths = [], [], [], [], []
            summary[cam] = {"frames": len(frames), "fps": 0.0, "found": 0, "found_color": 0, "brightness": 0.0,
                            ("t" if cam == "d435" else "tb"): ts, "th": ths, "detections": found,
                            "detections_color": found_c}
            if cam == "d435" and finder_R is not None:
                summary[cam]["detections_right"] = found_r
            hi_ = 1 if cam == "d435" else 0  # index of the host time
            if len(frames) > 1:
                summary[cam]["fps"] = len(frames) / max(1e-3, frames[-1][hi_] - frames[0][hi_])
                summary[cam]["brightness"] = float(np.mean([fr[2].mean() for fr in frames[::10]]))
            for i, fr in enumerate(frames):
                if cam == "d435":
                    t, t_host, f, fR = fr
                else:
                    t_host, t, f = fr  # top: "t" = V4L2 buffer time (monotonic)
                    fR = None
                b, bc = find_both(fin, emp, f)
                if f.ndim == 2:  # infrared: how bright / dark the ball is against what is around it
                    for x in (b, bc):
                        if x is not None:
                            x["gin"], x["gout"] = ring_contrast(f, x)
                if cam == "d435" and finder_R is not None:
                    bR = None
                    if b is not None:
                        csR_all = finder_R.candidates(finder_R.mask(fR) & changed(fR, empties["d435R"]))
                        csR = [c for c in csR_all if abs(c["v"] - b["v"]) < 6 and 0.0 < b["u"] - c["u"] < 250]
                        bR = dict(csR[0]) if len(csR) == 1 else None  # exactly one partner on the same image row
                        if bR is None and csR_all:
                            bR = {"u": None, "v": None}
                        if bR is not None:
                            bR["cands"] = [[round(c["u"], 2), round(c["v"], 2), round(c["rs"], 2)] for c in csR_all]
                    found_r.append(bR)
                    if bR is not None:
                        cv2.imwrite(str(out / "d435R" / f"{i:05d}_{t_host:.4f}.jpg"), fR, [cv2.IMWRITE_JPEG_QUALITY, 90])
                found.append(b)
                found_c.append(bc)
                ts.append(t)
                ths.append(t_host)
                if i % 2 == 0 or b is not None:
                    cv2.imwrite(str(out / cam / f"{i:05d}_{t_host:.4f}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 90])
            summary[cam]["found"] = sum(x is not None for x in found)
            summary[cam]["found_color"] = sum(x is not None for x in found_c)
            extra = (f"，右图也找到 {sum(x is not None for x in found_r)} 帧" if cam == "d435" and finder_R is not None
                     else "")
            what = "亮度" if (cam == "d435" and ir) else "颜色"
            print(f"{cam:5s}: {len(frames)} 帧（{summary[cam]['fps']:.0f} fps），画面亮度 {summary[cam]['brightness']:.0f}；"
                  f"找到球：{what}+变化 {summary[cam]['found']} 帧，只用{what} {summary[cam]['found_color']} 帧{extra}",
                  flush=True)
    except KeyboardInterrupt:
        summary["interrupted"] = True
        print("\n处理被中断：保存已经处理的部分", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("saved:", out)


if __name__ == "__main__":
    main()
