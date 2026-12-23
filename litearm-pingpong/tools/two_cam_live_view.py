#!/usr/bin/env python3
"""Live window with both cameras, for placing them: D435i colour (side) | top USB camera (looking down).

The plan is relative to the paddle at the bounce HOME pose (spec.BOUNCE.DEFAULT_JOINT_POS). Overlays show where
things SHOULD appear when the camera sits at the planned spot (tools/camera_layout_preview.py has the same numbers).
The paddle is drawn twice: WHITE = paddle at the home pose, YELLOW = paddle with the arm at zero (all joints 0,
8.8 cm further back and 12.2 cm lower). Arm at zero -> match the yellow outline; final check at the home pose ->
match the white one.

  D435i  the accelerometer gives its tilt; the image is turned upright automatically when the camera is mounted
         on its side (portrait). Pitch = optical axis above / below horizontal, roll = 90 deg for portrait.
         Orange: work box, white ellipse: the paddle, green circles: the ball 0-50 cm above the paddle, all drawn
         as seen from the PLANNED position (side distance / height) with the MEASURED tilt. Move the camera until
         the real paddle sits in the white ellipse: paddle too big -> too close; paddle too low -> camera too high;
         paddle left / right of it -> turn the camera.
  top    cross = image centre (= paddle centre when the camera is right above it); white circle = paddle size at
         the planned height for the given field of view (--top-hfov); orange = the work box seen from above.
         Click two points on opposite edges of the paddle to measure its diameter in pixels: with the measured lens
         height (tape) this gives the camera's real field of view.

  top, "actual" mode (default, key a): the paddle is FOUND in the top image (pale round disc) and the overlay is
         drawn around where it really is: cyan circle = found paddle, its size gives the scale (15 cm = its
         diameter), orange = work box at the paddle height, yellow = paddle with the arm at zero. The text gives
         the paddle's offset from the image centre in cm and, for the lens height --top-height, the field of view.
         "s" also saves these numbers to logs/camera/layout_live/top_paddle.json.
  D435i infrared (--d435 ir, or key i): left infrared camera 848x480 @ 90 fps, laser projector off, manual
         exposure / gain (keys e/E, g/G). The infrared image has no colour: the ball is only visible by being
         darker or brighter than what is behind it.

    python tools/two_cam_live_view.py
    python tools/two_cam_live_view.py --d435 ir
    python tools/two_cam_live_view.py --d435-dist 0.65 --d435-height 0.20 --top-height 0.95 --top-hfov 70

Keys: o overlays on/off | a top overlay: actual (found paddle) / plan | i D435i colour / infrared |
      e/E infrared exposure -/+ | g/G infrared gain -/+ | r D435i rotation (auto / 0 / 90 / -90 / 180) |
      s save both raw images (+ top paddle numbers) | q quit
"""
from __future__ import annotations

import argparse
import os
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402

PADDLE_R, BALL_R = 0.075, 0.020
_CHAIN = UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK)
P_HOME = _CHAIN.fk(spec.BOUNCE.DEFAULT_JOINT_POS)[:3, 3]
D_ZERO = _CHAIN.fk(np.zeros(len(spec.JOINT_NAMES)))[:3, 3] - P_HOME  # zero-pose paddle relative to the home paddle
ORANGE, GREEN, WHITE, YELLOW, RED = (0, 140, 255), (0, 220, 0), (255, 255, 255), (0, 230, 255), (0, 0, 255)


def find_top_device(name: str = "5MP USB Camera") -> int:
    if os.environ.get("REBOT_TOP_CAMERA"):  # another camera model: its /dev/videoN
        return int(os.environ["REBOT_TOP_CAMERA"])
    for p in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda q: int(q.name[5:])):
        try:
            if name in (p / "name").read_text():
                return int(p.name[5:])
        except OSError:
            pass
    return 2


class D435:
    """Colour 848x480 @ 60 (mode 'color') or left infrared 848x480 @ 90 with the laser projector off (mode 'ir'),
    + accelerometer; latest frame / 'up' vector kept by a callback."""

    def __init__(self, mode: str = "color", ir_exposure: int = 1500, ir_gain: int = 64):
        self.mode = mode
        self.pipe, cfg = rs.pipeline(), rs.config()
        if mode == "color":
            cfg.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 60)
        else:
            cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 90)
        cfg.enable_stream(rs.stream.accel)
        self.lock = threading.Lock()
        self.img, self.acc, self.n, self.R = None, None, 0, np.eye(3)
        self.exposure, self.gain, self.sensor = ir_exposure, ir_gain, None
        prof = self.pipe.start(cfg, self._cb)
        vs = prof.get_stream(rs.stream.color) if mode == "color" else prof.get_stream(rs.stream.infrared, 1)
        ext = prof.get_stream(rs.stream.accel).get_extrinsics_to(vs)
        self.R = np.asarray(ext.rotation, dtype=float).reshape(3, 3).T  # librealsense rotation is column-major
        self.K = vs.as_video_stream_profile().get_intrinsics()
        if mode == "ir":
            self.sensor = prof.get_device().first_depth_sensor()
            self.sensor.set_option(rs.option.emitter_enabled, 0)  # no laser dot pattern
            self.sensor.set_option(rs.option.enable_auto_exposure, 0)
            self.set_ir(ir_exposure, ir_gain)

    def set_ir(self, exposure, gain):
        if self.sensor is None:
            return
        self.exposure, self.gain = int(np.clip(exposure, 20, 10000)), int(np.clip(gain, 16, 248))
        self.sensor.set_option(rs.option.exposure, self.exposure)  # microseconds
        self.sensor.set_option(rs.option.gain, self.gain)

    def _cb(self, f):
        try:
            if f.is_frameset():
                fs = f.as_frameset()
                c = fs.get_color_frame() if self.mode == "color" else fs.get_infrared_frame(1)
                if c:
                    img = np.asanyarray(c.get_data()).copy()
                    if img.ndim == 2:
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                    with self.lock:
                        self.img, self.n = img, self.n + 1
            elif f.is_motion_frame():
                d = f.as_motion_frame().get_motion_data()
                a = np.array([d.x, d.y, d.z])
                with self.lock:
                    self.acc = a if self.acc is None else 0.97 * self.acc + 0.03 * a
        except Exception:  # noqa: BLE001  (never let the callback die)
            pass

    def latest(self):
        with self.lock:
            up = None if self.acc is None else self.R @ self.acc / np.linalg.norm(self.acc)
            return self.img, up, self.n

    def close(self):
        self.pipe.stop()


class Top:
    def __init__(self, dev: int):
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.img, self.n, self.run = None, 0, True
        self.lock = threading.Lock()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while self.run:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.img, self.n = f, self.n + 1
            else:
                time.sleep(0.01)

    def latest(self):
        with self.lock:
            return self.img, self.n

    def close(self):
        self.run = False
        self.th.join(timeout=1.0)
        self.cap.release()


def rotation_from_up(up):
    """Display rotation that turns the image upright, from 'up' in the colour camera frame (x right, y down)."""
    roll = np.degrees(np.arctan2(up[0], -up[1]))  # 0 = normal, +90 = up points to the image's right side
    if abs(roll) <= 45:
        return 0, roll
    if abs(roll) >= 135:
        return 180, roll
    return (90, roll) if roll > 0 else (-90, roll)


def rot_img(img, rot):
    return {0: img, 90: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), -90: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
            180: cv2.rotate(img, cv2.ROTATE_180)}[rot]


def rot_pt(u, v, rot, W, H):
    """Pixel of the raw image -> pixel of the rotated image (same as rot_img)."""
    if rot == 90:
        return v, W - 1 - u
    if rot == -90:
        return H - 1 - v, u
    if rot == 180:
        return W - 1 - u, H - 1 - v
    return u, v


def d435_overlay(img, up, K, rot, a):
    """Planned-position overlay drawn with the measured tilt. World: paddle centre at 0, z up, arm base towards -x,
    camera at (0, s*d, h) looking horizontally towards -s*y (yaw assumed right); s = +1 puts the arm on the
    image's right side, -1 on its left side."""
    s = 1.0 if a.arm_from == "right" else -1.0
    W, H = K.width, K.height
    h_c = np.array([0, 0, 1.0]) - up[2] * up
    h_c /= np.linalg.norm(h_c)  # horizontal forward, camera frame
    A_c = np.column_stack([up, h_c, np.cross(up, h_c)])
    zw, fw = np.array([0, 0, 1.0]), np.array([0, -s, 0])
    A_w = np.column_stack([zw, fw, np.cross(zw, fw)])
    R_wc = A_w @ A_c.T  # camera -> world
    eye = np.array([0.0, s * a.d435_dist, a.d435_height])

    def P(p):
        q = R_wc.T @ (np.asarray(p, float) - eye)
        if q[2] <= 0.05:
            return None
        u, v = K.ppx + K.fx * q[0] / q[2], K.ppy + K.fy * q[1] / q[2]
        x, y = rot_pt(u, v, rot, W, H)
        return int(round(x)), int(round(y)), q[2]

    dx, dy, zlo, zhi = a.box
    cs = [(sx * dx, sy * dy, z) for sx in (-1, 1) for sy in (-1, 1) for z in (zlo, zhi)]
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:
                p, q = P(cs[i]), P(cs[j])
                if p and q:
                    cv2.line(img, p[:2], q[:2], ORANGE, 1, cv2.LINE_AA)
    for c0, color, name in ((np.zeros(3), WHITE, "home"), (D_ZERO, YELLOW, "zero")):
        ring = [P(c0 + [PADDLE_R * np.cos(t), PADDLE_R * np.sin(t), 0.0]) for t in np.linspace(0, 2 * np.pi, 60)]
        ring = np.array([p[:2] for p in ring if p], np.int32)
        if len(ring) > 2:
            cv2.polylines(img, [ring], True, color, 2, cv2.LINE_AA)
            x_end = int(ring[:, 0].max() if s < 0 else ring[:, 0].min())
            cv2.putText(img, name, (x_end + (6 if s < 0 else -50), int(ring[:, 1].mean()) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    for hgt in np.arange(0.0, zhi + 1e-6, 0.10):
        p = P((0, 0, hgt + BALL_R))
        if p:
            cv2.circle(img, p[:2], max(2, int(K.fx * BALL_R / p[2])), GREEN, 1, cv2.LINE_AA)
            cv2.putText(img, f"{int(round(hgt * 100))}", (p[0] + int(K.fx * BALL_R / p[2]) + 4, p[1] + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREEN, 1, cv2.LINE_AA)
    arm = P((-0.25, 0, 0.0))  # the arm comes in from the base side (-x)
    c0 = P((-PADDLE_R, 0, 0.0))
    if arm and c0:
        cv2.arrowedLine(img, arm[:2], c0[:2], YELLOW, 1, cv2.LINE_AA, tipLength=0.15)


def top_overlay(img, a):
    H, W = img.shape[:2]
    f = (W / 2) / np.tan(np.radians(a.top_hfov / 2))
    c = (W // 2, H // 2)
    cv2.line(img, (c[0] - 40, c[1]), (c[0] + 40, c[1]), RED, 1, cv2.LINE_AA)
    cv2.line(img, (c[0], c[1] - 40), (c[0], c[1] + 40), RED, 1, cv2.LINE_AA)
    cv2.circle(img, c, int(f * PADDLE_R / a.top_height), WHITE, 2, cv2.LINE_AA)
    hz = a.top_height - D_ZERO[2]  # the zero-pose paddle is lower -> farther
    ex = {"down": (0, 1), "up": (0, -1), "right": (1, 0), "left": (-1, 0)}[a.top_x_dir]  # image dir of robot +x
    cz = (int(c[0] + ex[0] * f * D_ZERO[0] / hz), int(c[1] + ex[1] * f * D_ZERO[0] / hz))
    cv2.circle(img, cz, int(f * PADDLE_R / hz), YELLOW, 2, cv2.LINE_AA)
    cv2.putText(img, "zero", (cz[0] + int(f * PADDLE_R / hz) + 6, cz[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2)
    cv2.putText(img, "home", (c[0] + int(f * PADDLE_R / a.top_height) + 6, c[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
    dx, dy, zlo, zhi = a.box
    for z in (zlo, zhi):
        dist = a.top_height - z
        hx, hy = int(f * dx / dist), int(f * dy / dist)
        cv2.rectangle(img, (c[0] - hy, c[1] - hx), (c[0] + hy, c[1] + hx), ORANGE, 1, cv2.LINE_AA)
    return f


CYAN = (255, 255, 0)


def find_paddle_top(img, prev=None):
    """The paddle seen from above: the roundest big pale, unsaturated blob (about 50-300 px across). Returns
    (u, v, r) in full-resolution pixels, or None."""
    small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] > 140) & (hsv[..., 1] < 125)).astype(np.uint8) * 255  # pale; warm light makes "white" S ~100
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    best, best_s = None, 0.0
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(c)
        (u, v), r = cv2.minEnclosingCircle(c)
        if not 12 <= r <= 75:
            continue
        hull = cv2.contourArea(cv2.convexHull(c))  # a ball + its shadow lying on the paddle bite into the disc:
        roundness = hull / (np.pi * r * r)            # judge the disc by its convex hull
        if roundness < 0.75 or area < 0.5 * hull:
            continue
        score = hull * roundness ** 4
        if prev is not None and np.hypot(2 * u - prev[0], 2 * v - prev[1]) < 40:
            score *= 3.0  # keep following the same disc
        if score > best_s:
            best, best_s = (2.0 * u, 2.0 * v, 2.0 * r), score
    return best


def top_overlay_actual(img, pad, a):
    """Overlay around the FOUND paddle: its diameter (15 cm) gives the scale at the paddle height."""
    u, v, r = pad
    k = r / PADDLE_R  # px per metre at the paddle face
    ex = np.array({"down": (0, 1), "up": (0, -1), "right": (1, 0), "left": (-1, 0)}[a.top_x_dir], float)
    ey = np.array([-ex[1], ex[0]]) if a.top_x_dir in ("down", "up") else np.array([ex[1], -ex[0]])
    c = np.array([u, v])
    cv2.circle(img, (int(u), int(v)), int(r), CYAN, 2, cv2.LINE_AA)
    cv2.line(img, (int(u) - 12, int(v)), (int(u) + 12, int(v)), CYAN, 1, cv2.LINE_AA)
    cv2.line(img, (int(u), int(v) - 12), (int(u), int(v) + 12), CYAN, 1, cv2.LINE_AA)
    dx, dy = a.box[0], a.box[1]
    corners = [c + k * (sx * dx * ex + sy * dy * ey) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    cv2.polylines(img, [np.array(corners, np.int32)], True, ORANGE, 1, cv2.LINE_AA)
    hz = a.top_height - D_ZERO[2]
    kz = k * a.top_height / hz  # the zero-pose paddle is lower -> a bit smaller
    cz = c + kz * D_ZERO[0] * ex + kz * D_ZERO[1] * ey
    cv2.circle(img, (int(cz[0]), int(cz[1])), int(kz * PADDLE_R), YELLOW, 1, cv2.LINE_AA)
    cv2.putText(img, "zero", (int(cz[0] + kz * PADDLE_R) + 6, int(cz[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)
    H, W = img.shape[:2]
    cv2.drawMarker(img, (W // 2, H // 2), RED, cv2.MARKER_CROSS, 30, 1, cv2.LINE_AA)
    off = (c - np.array([W / 2, H / 2])) / k  # metres at the paddle height, image right / down
    f = 2 * r * a.top_height / (2 * PADDLE_R)  # focal length in px if the lens is top_height above the face
    hfov = np.degrees(2 * np.arctan(W / 2 / f))
    return {"u": float(u), "v": float(v), "diameter_px": float(2 * r), "px_per_cm": float(k / 100),
            "offset_right_cm": float(100 * off[0]), "offset_down_cm": float(100 * off[1]),
            "assumed_lens_height_m": a.top_height, "hfov_deg_if_height": float(hfov), "fx_px_if_height": float(f)}


def label(img, lines, color=WHITE, y0=22, scale=0.55):
    for i, t in enumerate(lines):
        y = y0 + int(24 * scale / 0.55) * i
        cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d435-dist", type=float, default=0.65, help="planned horizontal distance to the paddle centre (m)")
    ap.add_argument("--d435-height", type=float, default=0.20, help="planned lens height above the paddle face (m)")
    ap.add_argument("--arm-from", choices=["left", "right"], default="left",
                    help="side of the (upright) D435i image the arm comes in from")
    ap.add_argument("--top-height", type=float, default=0.95, help="planned top lens height above the paddle face (m)")
    ap.add_argument("--top-hfov", type=float, default=70.0, help="top camera horizontal field of view at 1280x720 (deg)")
    ap.add_argument("--top-x-dir", choices=["down", "up", "left", "right"], default="down",
                    help="direction in the top image in which the arm points (robot +x, base -> paddle)")
    ap.add_argument("--top-device", type=int, default=None, help="/dev/videoN of the top camera (default: by name)")
    ap.add_argument("--box", default="0.15,0.15,-0.05,0.50", help="work box: half x, half y, z low, z high (m)")
    ap.add_argument("--d435", choices=["color", "ir"], default="color", help="D435i image: colour 60 fps or infrared 90 fps")
    ap.add_argument("--ir-exposure", type=int, default=1000, help="infrared exposure (microseconds)")
    ap.add_argument("--ir-gain", type=int, default=80, help="infrared gain (16-248)")
    ap.add_argument("--disp-height", type=int, default=640, help="window height in pixels")
    ap.add_argument("--snap-dir", type=Path, default=ROOT / "logs" / "camera" / "layout_live")
    a = ap.parse_args()
    a.box = [float(v) for v in a.box.split(",")]

    top_dev = find_top_device() if a.top_device is None else a.top_device
    print(f"D435i colour + top camera /dev/video{top_dev}")
    d435, top = D435(a.d435, a.ir_exposure, a.ir_gain), Top(top_dev)
    win = "D435i (side) | top camera   -   o overlay  r rotation  s save  q quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    show, force_rot, clicks = True, None, []
    top_actual, pad, pad_t, pad_info = True, None, 0.0, None
    rot_modes = [None, 0, 90, -90, 180]
    t_prev, n_prev, fps = time.time(), (0, 0), (0.0, 0.0)
    layout = {"x0": 0, "scale": 1.0}

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN and x >= layout["x0"]:
            clicks.append(((x - layout["x0"]) / layout["scale"], y / layout["scale"]))
            del clicks[:-2]

    cv2.setMouseCallback(win, on_mouse)
    blank_d, blank_t = np.zeros((480, 848, 3), np.uint8), np.zeros((720, 1280, 3), np.uint8)
    try:
        while True:
            di, up, dn = d435.latest()
            ti, tn = top.latest()
            now = time.time()
            if now - t_prev > 1.0:
                fps = ((dn - n_prev[0]) / (now - t_prev), (tn - n_prev[1]) / (now - t_prev))
                t_prev, n_prev = now, (dn, tn)

            # D435i
            rot, roll = rotation_from_up(up) if up is not None else (0, 0.0)
            if force_rot is not None:
                rot = force_rot
            raw_d = di if di is not None else blank_d
            dimg = rot_img(raw_d.copy(), rot)
            if up is not None:
                pitch = np.degrees(np.arcsin(np.clip(up[2], -1, 1)))  # + = optical axis points upward
                if show:
                    d435_overlay(dimg, up, d435.K, rot, a)
                portrait = abs(abs(roll) - 90) < 3
                level = abs(pitch) < 3
                mode_s = (f"IR exp {d435.exposure / 1000:.2f} ms gain {d435.gain} (e/E g/G)" if d435.mode == "ir"
                          else "colour")
                label(dimg, [f"D435i {mode_s} {fps[0]:.0f} fps  bright {raw_d.mean():.0f}",
                             f"pitch {pitch:+.1f} deg (0..+3)",
                             f"roll {roll:+.1f} deg (portrait = +/-90)"],
                      GREEN if (portrait and level) else YELLOW)
            else:
                label(dimg, ["D435i: waiting for frames / IMU"], YELLOW)

            # top camera
            timg = (ti if ti is not None else blank_t).copy()
            if ti is not None and now - pad_t > 0.3:  # find the paddle a few times per second, smoothed
                pad_t = now
                p_new = find_paddle_top(ti, pad)
                if p_new is not None:
                    pad = p_new if pad is None or np.hypot(p_new[0] - pad[0], p_new[1] - pad[1]) > 40 else \
                        tuple(0.7 * np.array(pad) + 0.3 * np.array(p_new))
            if show and top_actual:
                if pad is not None:
                    pad_info = top_overlay_actual(timg, pad, a)
                    lines = [f"top {fps[1]:.0f} fps  bright {timg.mean():.0f}   ACTUAL (a = plan)",
                             f"paddle found: {pad_info['diameter_px']:.0f} px wide -> 1 cm = {pad_info['px_per_cm']:.2f} px at the paddle",
                             f"paddle is {pad_info['offset_right_cm']:+.1f} cm right, {pad_info['offset_down_cm']:+.1f} cm down of the image centre",
                             f"if the lens is {a.top_height:.2f} m above the paddle: hfov {pad_info['hfov_deg_if_height']:.0f} deg (--top-height)"]
                else:
                    lines = [f"top {fps[1]:.0f} fps  bright {timg.mean():.0f}   ACTUAL (a = plan)", "paddle not found"]
                label(timg, lines, WHITE, scale=0.8)
            elif show:
                f = top_overlay(timg, a)
                lines = [f"top {fps[1]:.0f} fps  bright {timg.mean():.0f}",
                         f"paddle should be ~{2 * f * PADDLE_R / a.top_height:.0f} px wide (hfov {a.top_hfov:.0f}, h {a.top_height:.2f} m)"]
                if len(clicks) == 2:
                    (x0, y0), (x1, y1) = clicks
                    cv2.line(timg, (int(x0), int(y0)), (int(x1), int(y1)), YELLOW, 2, cv2.LINE_AA)
                    dpx = float(np.hypot(x1 - x0, y1 - y0))
                    fx = dpx * a.top_height / (2 * PADDLE_R)
                    lines.append(f"clicked {dpx:.0f} px -> if lens is {a.top_height:.2f} m above paddle: "
                                 f"hfov {np.degrees(2 * np.arctan(timg.shape[1] / 2 / fx)):.0f} deg")
                label(timg, lines, WHITE, scale=0.8)

            # side by side, same height
            Hd = a.disp_height
            dd = cv2.resize(dimg, (int(dimg.shape[1] * Hd / dimg.shape[0]), Hd))
            sc = Hd / timg.shape[0]
            tt = cv2.resize(timg, (int(timg.shape[1] * sc), Hd))
            layout.update(x0=dd.shape[1] + 6, scale=sc)
            cv2.imshow(win, np.hstack([dd, np.full((Hd, 6, 3), 255, np.uint8), tt]))

            k = cv2.waitKey(15) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("o"):
                show = not show
            if k == ord("a"):
                top_actual = not top_actual
            if k == ord("i"):
                new_mode = "ir" if d435.mode == "color" else "color"
                exp_, gain_ = d435.exposure, d435.gain
                d435.close()
                d435 = D435(new_mode, exp_, gain_)
                print("D435i:", new_mode)
            if k in (ord("e"), ord("E"), ord("g"), ord("G")) and d435.mode == "ir":
                fe = {ord("e"): 0.8, ord("E"): 1.25}.get(k, 1.0)
                fg = {ord("g"): 0.8, ord("G"): 1.25}.get(k, 1.0)
                d435.set_ir(d435.exposure * fe, d435.gain * fg)
                print(f"infrared exposure {d435.exposure} us, gain {d435.gain}")
            if k == ord("r"):
                force_rot = rot_modes[(rot_modes.index(force_rot) + 1) % len(rot_modes)]
                print("D435i rotation:", "auto" if force_rot is None else force_rot)
            if k == ord("s"):
                a.snap_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%H%M%S")
                cv2.imwrite(str(a.snap_dir / f"{stamp}_d435.png"), raw_d)
                cv2.imwrite(str(a.snap_dir / f"{stamp}_top.png"), ti if ti is not None else blank_t)
                if pad_info is not None:
                    (a.snap_dir / "top_paddle.json").write_text(json.dumps({**pad_info, "when": stamp}, indent=1))
                    (a.snap_dir / f"{stamp}_top_paddle.json").write_text(json.dumps(pad_info, indent=1))
                print("saved", a.snap_dir / f"{stamp}_*.png")
    finally:
        d435.close()
        top.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
