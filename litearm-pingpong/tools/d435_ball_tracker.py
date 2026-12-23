#!/usr/bin/env python3
"""Real D435i ball + paddle tracker: IR stereo 90 fps -> ball detection (dark printed ball OR white / orange
ping-pong ball, polarity auto) -> triangulation -> EKF (position, velocity, prediction), plus the round paddle face
(center, normal, tilt), in a GRAVITY-ALIGNED frame measured with the D435i's own accelerometer.

    python tools/d435_ball_tracker.py              # window + live numbers
    python tools/d435_ball_tracker.py --headless --seconds 10  # frame-rate check
    # drop tests: record the raw stream first (no dropped frames), then track it offline frame by frame
    python tools/d435_ball_tracker.py --bag logs/camera/drop1.db3
    python tools/d435_ball_tracker.py --from-bag logs/camera/drop1.db3 --record

Threads (so that neither the camera nor the window ever waits):
  librealsense callback  copies every IR pair into a queue (~0.1 ms): the camera never drops a frame because of us
  processing thread      ball finder + EKF on EVERY frame, in order (~1-6 ms of the 11.1 ms budget)
  paddle thread          paddle face every 3rd frame (~3 ms tracking, ~30 ms full search at most twice a second)
  main thread            window at a steady ~30 Hz + keys (the GUI must live in the main thread)
The status line and the final summary count frames the CAMERA skipped (gaps in the hardware frame counter) and
frames WE skipped (queue overflow, only if the processing were slower than the camera for > 0.5 s).

A new ball track counts as "found" only after 3 consistent measurements (a hand or arm part that looks like a ball
for one frame does not start a track). While the ball is above the detected paddle, the EKF bounces it on the
paddle face; elsewhere on the table plane (z = table_z, set automatically when the ball rests on the TABLE for 0.3 s,
or with t). The paddle velocity is taken as zero: drop tests with the arm held still.

World frame W: origin at the left IR camera, z = up (opposite to gravity, from the IMU), x = camera x projected on
the horizontal plane.

Background: a running average of the scene with the tracked ball masked out (StereoBallFinder.update_background):
static look-alikes (shiny arm parts, reflections) are ignored automatically. g = restart it from the current frame.

Keys: r start/stop recording (CSV in logs/camera/track_*.csv) | g restart background | t table height
(ball resting on the table) | p trajectory prediction on/off | c candidates | b polarity auto/dark/bright |
+/- exposure | q quit
"""

from __future__ import annotations

import argparse
import collections
import csv
import faulthandler
import json
import os
import queue
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab.perception.camera import StereoCamera  # noqa: E402
from rebot_lab.perception.ekf import BallEKF, Paddle  # noqa: E402
from rebot_lab.perception.paddle_detector import PaddleDetector  # noqa: E402
from rebot_lab.perception.stereo_finder import StereoBallFinder, find_on_paddle  # noqa: E402

PADDLE_RADIUS = 0.075  # m, hardware/make_tools.py BLADE_R (Ø150 face)
# radius of the OUTLINE the camera sees (edge rounding / print tolerance / the first-edge rule): calibrated so that a
# ball resting on the paddle is one ball radius (20 mm) above the detected face (75 mm gave 29 mm)
PADDLE_VISIBLE_RADIUS = 0.0733


def measure_gravity(seconds: float = 1.0) -> tuple[np.ndarray, float]:
    """Unit 'up' vector in the left-IR camera frame (OpenCV axes) from the accelerometer, and |a| (m/s^2)."""
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.accel)
    cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 30)
    prof = pipe.start(cfg)
    ext = prof.get_stream(rs.stream.accel).get_extrinsics_to(prof.get_stream(rs.stream.infrared, 1))
    R = np.asarray(ext.rotation, dtype=float).reshape(3, 3).T  # librealsense: column-major
    acc = []
    t_end = time.time() + seconds
    try:
        while time.time() < t_end:
            fs = pipe.wait_for_frames(2000)
            for f in fs:
                if f.is_motion_frame() and f.get_profile().stream_type() == rs.stream.accel:
                    d = f.as_motion_frame().get_motion_data()
                    acc.append([d.x, d.y, d.z])
    finally:
        pipe.stop()
    a = R @ np.mean(acc, axis=0)  # specific force at rest = -gravity = "up"
    return a / np.linalg.norm(a), float(np.linalg.norm(a))


def world_from_cam(up: np.ndarray) -> np.ndarray:
    """Rotation camera -> gravity-aligned world (z up, x = camera x projected horizontally): p_w = Rw @ p_cam."""
    z = up / np.linalg.norm(up)
    x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])


Frame = collections.namedtuple("Frame", "number t_ms global_time L R")


class LiveQueue:
    """librealsense callback -> queue of copied IR pairs. The callback only copies (~0.1 ms), so the camera never
    waits for the processing; the processing thread pops frames in order."""

    def __init__(self, max_len: int):
        self.q: collections.deque[Frame] = collections.deque()
        self.cv = threading.Condition()
        self.max_len, self.n_in, self.n_overflow = max_len, 0, 0

    def callback(self, f) -> None:
        if not f.is_frameset():
            return
        fs = f.as_frameset()
        a, b = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
        if not a or not b:
            return
        fr = Frame(a.get_frame_number(), a.get_timestamp(),
                   a.get_frame_timestamp_domain() == rs.timestamp_domain.global_time,
                   np.asanyarray(a.get_data()).copy(), np.asanyarray(b.get_data()).copy())
        with self.cv:
            self.q.append(fr)
            self.n_in += 1
            while len(self.q) > self.max_len:
                self.q.popleft()
                self.n_overflow += 1
            self.cv.notify()

    def get(self, timeout: float = 2.0) -> Frame | None:
        with self.cv:
            if not self.q:
                self.cv.wait(timeout)
            return self.q.popleft() if self.q else None

    def __len__(self) -> int:
        return len(self.q)


class Tracker:
    """All per-frame state; process() runs in the processing thread, snapshot() is read by the window."""

    def __init__(self, a, cam: StereoCamera, up: np.ndarray, live: LiveQueue | None):
        self.a, self.cam, self.up, self.live = a, cam, up, live
        self.polarity = a.polarity
        self.finder = self._make_finder()
        self.finder.accept = self._accept_ball
        self.circle = None
        if getattr(a, "detector", "blob") == "circle":
            from rebot_lab.perception.circle_finder import CircleBallFinder

            self.circle = CircleBallFinder(cam, ball_radius=a.ball_radius)
            self.circle.accept = self._accept_ball
        self.finder.accept_coarse = self._accept_coarse
        self.n_flat_rejected = 0
        self.flat_spots: list[np.ndarray] = []  # in-plane offsets (m, base frame) of flat round spots on the paddle
        self.mount_spots: list[np.ndarray] = []  # 3D offsets from the face center of bright spots NEXT to the face
        self._lost_snap_t = 0.0
        self.drag_k = 1.2 * 0.5 * np.pi * a.ball_radius ** 2 / (2.0 * a.ball_mass_g / 1000.0)
        self.ekf = self._new_ekf()
        self.table_z: float | None = None
        self.paddle_det = PaddleDetector(cam, radius=PADDLE_VISIBLE_RADIUS)
        self.paddle_pool = ThreadPoolExecutor(max_workers=1)
        self.paddle_fut = None
        self.paddle = None  # last PaddleObs
        self.paddle_t = -1e9  # frame time of that observation
        self.paddle_acq_t = -1e9  # last full-image paddle search (host time)
        self.recording, self.writer, self.fcsv = False, None, None
        self.n_frames, self.n_found = 0, 0
        self.lat_hist: list[float] = []
        self.proc_hist: list[float] = []
        self.bounces, self.last_vz, self.e_hist, self.vz_before = 0, 0.0, [], None
        self.recent: list[tuple[float, np.ndarray]] = []
        self.t_zero, self.t_prev = None, 0.0
        self.last_no, self.first_no, self.n_cam_gap = None, None, 0
        self.fps, self._fps_n, self._fps_t = 0.0, 0, time.time()
        self.snap = None
        self.cmds: queue.Queue = queue.Queue()  # (name, arg) from the window thread
        self.udp = None
        self.cmd_sock = None
        self.learning = False  # paddle known to be EMPTY (controller calibration): every "ball" on it is a feature
        if a.udp:
            host, port = a.udp.rsplit(":", 1)
            self.udp = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port)))
            # back channel from the controller (port + 1): {"cmd": "learn_empty", "on": true / false}
            self.cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.cmd_sock.bind((host, int(port) + 1))
            self.cmd_sock.setblocking(False)

    def _accept_ball(self, p) -> bool:
        """Reject a 'ball' that is FLAT on the paddle face (screw hole / dark spot at the paddle root): a real
        ball's center is one radius (20 mm) above the face. Without a paddle every candidate is accepted."""
        pad = self.paddle
        if pad is None:
            return True
        d = p - pad.center
        h = float(d @ pad.normal)
        off = d - h * pad.normal
        lateral = float(np.linalg.norm(off))
        if any(np.linalg.norm(off - s_) < 0.015 for s_ in self.flat_spots):
            return False  # a known feature of the paddle
        if any(np.linalg.norm(d - s_) < 0.025 for s_ in self.mount_spots):
            return False  # a known bright spot next to the face (mount, gripper): rejected only at that 3D point
        if self.learning and lateral >= PADDLE_RADIUS + 0.012 and lateral < 0.25 and abs(h) < 0.10:
            # e.g. a spot on the paddle mount 13 cm behind the face center, 3 cm up, looks like a ball
            self.mount_spots.append(d.copy())
            print(f"bright spot next to the paddle at {np.round(100 * d, 1)} cm (paddle empty): never a ball",
                  flush=True)
            return False
        if self.learning and lateral < PADDLE_RADIUS + 0.012:
            self.flat_spots.append(off)
            print(f"paddle feature at {np.round(100 * off[:2], 1)} cm (seen while the paddle is empty): never a ball",
                  flush=True)
            self._update_exempt()
            return False
        # Only what is CLEARLY below the face (table spots seen next to / through the paddle's footprint) is
        # remembered and dropped. A height test near the face is NOT reliable enough (stereo vs paddle-shape scale:
        # the real ball measured 0-13 mm instead of 20 at some poses and got blacklisted). Flat spots ON the face
        # (the screw hole at the root) are handled by the controller, which learns them with the paddle empty.
        if lateral < PADDLE_RADIUS + 0.012 and h < -0.025:
            self.n_flat_rejected += 1
            self.flat_spots.append(off)
            self._update_exempt()
            return False
        return True

    def _accept_coarse(self, p) -> bool:
        """Coarse pair (depth +-2 cm): drop what is clearly BELOW the face inside the paddle's footprint (table
        spots seen next to the paddle) or at a known flat spot, before the expensive full-resolution refinement."""
        pad = self.paddle
        if pad is None:
            return True
        d = p - pad.center
        h = float(d @ pad.normal)
        off = d - h * pad.normal
        if np.linalg.norm(off) < PADDLE_RADIUS + 0.012 and h < -0.045:  # coarse depth is +-2 cm
            return False
        if any(np.linalg.norm(d - s_) < 0.03 for s_ in self.mount_spots):
            return False
        return not any(np.linalg.norm(off - s_) < 0.02 for s_ in self.flat_spots)

    def _make_finder(self):
        return StereoBallFinder(self.cam, ball_radius=self.a.ball_radius, polarity=self.polarity,
                                shadow_dir=self.a.shadow_dir, range_m=(0.3, 1.6))

    def _new_ekf(self):
        return BallEKF(ball_radius=self.a.ball_radius, restitution=self.a.restitution, drag_k=self.drag_k,
                       q_acc=4.0, lost_s=0.25)

    # ---- recording ------------------------------------------------------------------------------------------
    def start_rec(self):
        name = self.a.out_dir / f"track_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.fcsv = open(name, "w", newline="")
        self.writer = csv.writer(self.fcsv)
        # t_frame / t_host: s since the first frame (frame timestamp / host time when processed)
        self.writer.writerow(["t_frame", "t_host", "found", "uL", "vL", "uR", "vR", "r_px", "mx", "my", "mz",
                              "ex", "ey", "ez", "evx", "evy", "evz", "on_table", "table_z", "up_x", "up_y", "up_z",
                              "frame_no", "proc_ms", "polarity", "acquired", "confirmed",
                              "pad_x", "pad_y", "pad_z", "pad_nx", "pad_ny", "pad_nz", "pad_tilt_deg", "surface"])
        self.recording = True
        print("recording ->", name, flush=True)

    def stop_rec(self):
        if self.fcsv:
            self.fcsv.close()
            print("recording stopped", flush=True)
        self.writer, self.fcsv, self.recording = None, None, False

    # ---- commands from the window ---------------------------------------------------------------------------
    def _handle_cmds(self, est):
        while not self.cmds.empty():
            c, arg = self.cmds.get_nowait()
            if c == "rec":
                self.stop_rec() if self.recording else self.start_rec()
            elif c == "bg":
                self.finder.set_background(None, None)  # restarts from the next frame
                print("background restarted from the current frame", flush=True)
            elif c == "table" and est is not None:
                self.table_z = float(est[0][2] - self.a.ball_radius)
                print(f"table height set: z = {self.table_z:.3f} m", flush=True)
            elif c == "polarity":
                self.polarity = {"auto": "dark", "dark": "bright", "bright": "auto"}[self.polarity]
                self.finder.close()
                self.finder = self._make_finder()
                self.finder.accept = self._accept_ball
                self.finder.accept_coarse = self._accept_coarse
                print("polarity:", self.polarity, flush=True)

    # ---- paddle (own thread) --------------------------------------------------------------------------------
    def _paddle_step(self, t_frame, L, R):
        if self.paddle_fut is not None and self.paddle_fut.done():
            try:
                obs, t_obs = self.paddle_fut.result()
            except Exception as e:  # never let the paddle stop the ball tracking
                print("paddle detector error:", e, flush=True)
                obs, t_obs = None, t_frame
            if obs is not None:
                self.paddle, self.paddle_t = obs, t_obs
            elif t_frame - self.paddle_t > 1.0:  # keep the last paddle for 1 s (it only tilts a few degrees)
                if self.paddle is not None and time.time() - self._lost_snap_t > 2.0:
                    self._lost_snap_t = time.time()
                    d = self.a.out_dir / "paddle_lost"
                    d.mkdir(parents=True, exist_ok=True)
                    stamp = time.strftime("%H%M%S")
                    cv2.imwrite(str(d / f"{stamp}_L.png"), L)
                    cv2.imwrite(str(d / f"{stamp}_R.png"), R)
                    print(f"paddle lost -> frames saved to {d}/{stamp}_[LR].png", flush=True)
                self.paddle = None
            self._update_exempt()
            self.paddle_fut = None
        if self.paddle_fut is None and self.n_frames % 3 == 0:
            acquire = self.paddle_det.last is not None or time.time() - self.paddle_acq_t > 0.5
            if self.paddle_det.last is None and acquire:
                self.paddle_acq_t = time.time()
            self.paddle_fut = self.paddle_pool.submit(lambda: (self.paddle_det.detect(L, R, acquire=acquire), t_frame))

    def _update_exempt(self):
        """The paddle face (+ the height of a resting ball) is excluded from the background model: a ball lying
        still on the paddle must not fade into the background."""
        pad = self.paddle
        if pad is None:
            if self.finder.exempt is not None:
                self.finder.set_exempt(None, None)
            return
        r_px = self.cam.fx * self.a.ball_radius / max(0.2, float(self.cam.to_cam(pad.center)[2]))
        grow = 2 * 1.6 * r_px
        masks = []
        for k, ell in enumerate((pad.ellL, pad.ellR)):
            m = np.zeros((480, 848), np.uint8)
            (cx, cy), (w, h), ang = ell
            cv2.ellipse(m, ((cx, cy - 0.5 * r_px), (w + grow, h + grow), ang), 255, -1)
            for s_ in self.flat_spots:  # known flat spots stay under the background model (it absorbs them)
                uL, v, uR, _ = self.cam.project(pad.center + s_)
                cv2.circle(m, (int(round(uL if k == 0 else uR)), int(round(v))), int(np.ceil(1.8 * r_px)), 0, -1)
            masks.append(m)
        self.finder.set_exempt(*masks)

    def _surface(self, ball_p):
        """Bounce plane for the EKF: the paddle face when the ball is above it, else the table."""
        table = None if self.table_z is None else Paddle(np.r_[0.0, 0.0, self.table_z], np.array([0.0, 0.0, 1.0]),
                                                         np.zeros(3), 50.0)
        if self.paddle is not None and ball_p is not None:
            d = ball_p - self.paddle.center
            lateral = np.linalg.norm(d - (d @ self.paddle.normal) * self.paddle.normal)
            if lateral < PADDLE_RADIUS + 0.03 and d @ self.paddle.normal > -0.02:
                return Paddle(self.paddle.center, self.paddle.normal, np.zeros(3), PADDLE_RADIUS), "paddle"
        return table, ("table" if table is not None else "")

    # ---- one frame --------------------------------------------------------------------------------------------
    def process(self, fr: Frame) -> None:
        a, cam = self.a, self.cam
        if not fr.global_time:  # the first frames can still be in the device clock domain: skip them
            return
        if self.last_no is not None and fr.number > self.last_no + 1:
            self.n_cam_gap += fr.number - self.last_no - 1
        if self.first_no is None:
            self.first_no = fr.number
        self.last_no = fr.number
        t_abs = fr.t_ms / 1000.0  # host clock (global time), s since 1970
        if self.t_zero is None or abs(t_abs - self.t_zero - self.t_prev) > 1.0:  # first frame / clock jump
            self.t_zero, self.t_prev = t_abs, 0.0
            self.ekf = self._new_ekf()
            self.recent = []
        t_frame = t_abs - self.t_zero
        self.t_prev = t_frame
        L, R = fr.L, fr.R
        tp0 = time.perf_counter()
        if self.cmd_sock is not None:
            try:
                while True:
                    m = json.loads(self.cmd_sock.recv(4096))
                    if m.get("cmd") == "snap":  # raw frames (no overlay) for offline checks
                        stamp = time.strftime("%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
                        cv2.imwrite(str(self.a.out_dir / f"snap_{stamp}_L.png"), L)
                        cv2.imwrite(str(self.a.out_dir / f"snap_{stamp}_R.png"), R)
                        print(f"raw frames saved: snap_{stamp}_[LR].png", flush=True)
                    if m.get("cmd") == "learn_empty":
                        self.learning = bool(m.get("on"))
                        if self.learning:
                            self.ekf = self._new_ekf()  # drop any track (a feature of the paddle)
                        print(f"learning paddle features (paddle empty): {'ON' if self.learning else 'OFF'}, "
                              f"{len(self.flat_spots)} on the face, {len(self.mount_spots)} next to it", flush=True)
            except (BlockingIOError, ValueError):
                pass
        self.n_frames += 1
        self._fps_n += 1
        if time.time() - self._fps_t > 1.0:
            self.fps, self._fps_n, self._fps_t = self._fps_n / (time.time() - self._fps_t), 0, time.time()
        self._paddle_step(t_frame, L, R)
        ekf = self.ekf
        # --- detection: window around the EKF prediction when tracking, else the full-frame search
        pred = None
        if ekf.initialized and t_frame - ekf.last_meas_t < 0.25:
            q = ekf.query(t_frame, self._surface(ekf.x[:3])[0])
            pred = None if q is None else q[0]
        hit = None
        pad = self.paddle
        if self.circle is not None:
            # shape-based detection (orange ball: not clearly brighter than the lit paddle / table in IR)
            roi = None
            if pad is not None and t_frame - self.paddle_t < 1.0:
                (cx_, cy_), (w_, h_), _ = pad.ellL
                s_ = max(w_, h_)  # ~150 mm on the image: the bounce volume is +-25 cm around, 50 cm up
                roi = (cx_ - 1.8 * s_, cy_ - 3.0 * s_, cx_ + 1.8 * s_, cy_ + 1.2 * s_)
            hit = self.circle.find(L, R, pred, roi)
        elif pad is not None and t_frame - self.paddle_t < 0.5:
            # a ball lying on the known paddle face: the dedicated detector (lit ball = bright cap + shaded half)
            pol = "dark" if self.polarity == "dark" else "bright"
            z_pad = float(self.cam.to_cam(pad.center)[2])
            hit = find_on_paddle(self.cam, L, R, pad.ellL, pad.ellR, z_pad, polarity=pol,
                                 ball_radius=self.a.ball_radius)
            if hit is not None and not self._accept_ball(hit.p):
                hit = None
        if hit is None and self.circle is None:
            hit = self.finder.find(L, R, pred)
        if not a.no_auto_bg and self.n_frames % 3 == 1:
            self.finder.update_background(t_frame, L, R, hit)
        meas = None if hit is None else hit.p
        surface, surf_name = self._surface(meas if meas is not None else (ekf.x[:3] if ekf.initialized else None))
        if meas is not None:
            self.recent.append((t_frame, meas))
            self.recent = [(tt, pp) for tt, pp in self.recent if t_frame - tt < 0.4]
            # automatic table height: ball still for 0.3 s ON THE TABLE (not on the paddle)
            if (self.table_z is None and self.paddle is not None and surf_name != "paddle"
                    and self.recent[-1][0] - self.recent[0][0] > 0.3):
                P_ = np.array([pp for _, pp in self.recent])
                h_ = len(P_) // 2
                drift = np.linalg.norm(P_[:h_].mean(0) - P_[h_:].mean(0))
                if np.linalg.norm(P_.std(0)) < 0.006 and drift < 0.003:  # still (stereo depth noise ~2-5 mm)
                    self.table_z = float(P_[:, 2].mean() - a.ball_radius)
                    surface, surf_name = self._surface(meas)
                    ekf.reset(t_frame, meas, cam.meas_cov(meas, 0.2))
                    ekf.on_paddle = True
                    print(f"table height set automatically: z = {self.table_z:.3f} m (camera at z = 0)", flush=True)
            ekf.update(t_frame, meas, cam.meas_cov(meas, 0.2), surface)
        confirmed = ekf.initialized and ekf.n_since_reset >= 3
        if meas is not None and confirmed:
            self.n_found += 1
        # estimate only for a confirmed track seen in the last 0.25 s (no long extrapolation of a lost track)
        est = ekf.query(t_frame, surface) if confirmed and t_frame - ekf.last_meas_t < 0.25 else None
        proc_ms = 1000 * (time.perf_counter() - tp0)
        self.proc_hist.append(proc_ms)
        t_host = time.time() - self.t_zero
        self.lat_hist.append(np.nan if a.from_bag is not None else t_host - t_frame)
        # --- bounce counting + restitution from the EKF velocity across the bounce
        if est is not None:
            vz = est[1][2]
            if self.last_vz < -0.3 and vz > 0.1 and surf_name:
                self.bounces += 1
                if self.vz_before is not None and self.vz_before < -0.3:
                    self.e_hist.append(vz / -self.vz_before)
            if vz < -0.3:
                self.vz_before = vz
            self.last_vz = vz
        pad = self.paddle
        if self.recording and self.writer is not None:
            row = [f"{t_frame:.6f}", f"{t_host:.6f}", int(hit is not None)]
            row += ([f"{hit.left.u:.2f}", f"{hit.left.v:.2f}", f"{hit.right.u:.2f}", f"{hit.right.v:.2f}",
                     f"{hit.left.radius_px:.2f}", *[f"{x:.5f}" for x in hit.p]] if hit is not None else [""] * 8)
            row += ([*[f"{x:.5f}" for x in est[0]], *[f"{x:.4f}" for x in est[1]]] if est is not None else [""] * 6)
            row += [int(ekf.on_paddle), "" if self.table_z is None else f"{self.table_z:.4f}",
                    *[f"{x:.5f}" for x in self.up]]
            row += [fr.number, f"{proc_ms:.2f}", "" if hit is None else hit.polarity,
                    "" if hit is None else int(hit.acquired), int(confirmed)]
            row += ([*[f"{x:.5f}" for x in pad.center], *[f"{x:.5f}" for x in pad.normal], f"{pad.tilt_deg:.2f}"]
                    if pad is not None else [""] * 7)
            row += [surf_name]
            self.writer.writerow(row)
        if self.udp is not None:
            self._publish(t_abs, hit, est, confirmed, pad)
        self._handle_cmds(est)
        traj = ekf.trajectory(0.6, 0.01, surface) if est is not None else None
        # snapshot for the window (one tuple assignment = atomic for the other thread)
        self.snap = (L, R, hit, est, traj, pad, self.finder.last_cands, surf_name, confirmed)

    def _publish(self, t_abs, hit, est, confirmed, pad):
        """One JSON datagram per frame for the controller (real/balance_ball.py). Times are host epoch seconds
        (frame exposure time). ball_plane: the left-camera ray through the ball center intersected with the plane
        one ball radius above the paddle face: on the paddle this is far more precise than the stereo depth."""
        msg = {"t": t_abs, "frame": self.last_no, "confirmed": bool(confirmed)}
        if hit is not None and confirmed:
            msg["ball"] = [float(x) for x in hit.p]
            if pad is not None:
                cam = self.cam
                d_c = np.array([(hit.left.u - cam.cx) / cam.fx, (hit.left.v - cam.cy) / cam.fy, 1.0])
                d_w = cam.T_base_cam[:3, :3] @ d_c
                den = float(pad.normal @ d_w)
                if abs(den) > 1e-3:
                    s_ = float(pad.normal @ pad.center + self.a.ball_radius) / den
                    if s_ > 0:
                        msg["ball_plane"] = [float(x) for x in s_ * d_w]
        if est is not None:
            msg["est_p"] = [float(x) for x in est[0]]
            msg["est_v"] = [float(x) for x in est[1]]
        if pad is not None:
            msg["pad_c"] = [float(x) for x in pad.center]
            msg["pad_n"] = [float(x) for x in pad.normal]
            msg["pad_t"] = float(self.paddle_t + self.t_zero)
        try:
            self.udp[0].sendto(json.dumps(msg).encode(), self.udp[1])
        except OSError:
            pass

    def stats(self):
        n_expected = 0 if self.first_no is None else self.last_no - self.first_no + 1
        skipped = self.n_cam_gap + (self.live.n_overflow if self.live is not None else 0)
        return n_expected, skipped


def main() -> None:
    if os.environ.get("TRACKER_DEBUG_HANG"):
        faulthandler.dump_traceback_later(float(os.environ["TRACKER_DEBUG_HANG"]), exit=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fps", type=int, default=90, help="IR frame rate (848x480: 90 is the D435i maximum)")
    ap.add_argument("--exposure-us", type=float, default=2000.0)
    ap.add_argument("--gain", type=float, default=64.0)
    ap.add_argument("--polarity", choices=["auto", "dark", "bright"], default="auto",
                    help="dark = black printed ball, bright = white / orange ping-pong ball, auto = both")
    ap.add_argument("--ball-radius", type=float, default=0.020)
    ap.add_argument("--ball-mass-g", type=float, default=2.7, help="for the air drag (printed balls are heavier)")
    ap.add_argument("--restitution", type=float, default=0.85, help="initial guess for the EKF bounces")
    ap.add_argument("--shadow-dir", type=float, nargs=2, default=[0.3, 1.0],
                    help="image direction ball -> shadow (light behind the scene: shadow below the ball); measured "
                         "2026-12-04 with the desk lamp opposite the camera. Change it when the light moves.")
    ap.add_argument("--no-auto-bg", action="store_true", help="no running background model")
    ap.add_argument("--detector", choices=["blob", "circle"], default="blob",
                    help="blob: brightness (dark / bright ball); circle: shape (a ball that is neither, e.g. orange)")
    ap.add_argument("--max-queue", type=int, default=45, help="frames buffered before we skip (45 = 0.5 s)")
    ap.add_argument("--display-hz", type=float, default=30.0)
    ap.add_argument("--snap-every", type=float, default=1.0,
                    help="save the window image to <out-dir>/live.png every this many seconds (0 = off)")
    ap.add_argument("--udp", default="", help="publish ball + paddle state per frame as JSON to HOST:PORT "
                                              "(e.g. 127.0.0.1:9870 for real/balance_ball.py)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this time (0 = until q)")
    ap.add_argument("--record", action="store_true", help="record from the start")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "camera")
    ap.add_argument("--bag", type=Path, default=None,
                    help="record the raw IR stereo stream to this .db3 (librealsense 2.58 = ROS 2 bag) (no detection "
                         "while recording = no dropped frames); analyse it later with --from-bag")
    ap.add_argument("--from-bag", type=Path, default=None,
                    help="process a recorded .db3 frame by frame (offline, every frame, no real-time limit)")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    if a.from_bag is not None:
        side = json.loads(a.from_bag.with_suffix(".json").read_text())
        up, g_meas = np.asarray(side["up_cam"], float), float(side["g_meas"])
    else:
        up, g_meas = measure_gravity()
    Rw = world_from_cam(up)
    print(f"gravity from the IMU: |a| = {g_meas:.2f} m/s^2, up in camera frame = {np.round(up, 3)} "
          f"(camera looks {np.degrees(np.arcsin(max(-1.0, min(1.0, -up[2])))):.0f} deg below the horizon)")

    pipe, cfg = rs.pipeline(), rs.config()
    live = None
    depth = None
    if a.from_bag is not None:
        cfg.enable_device_from_file(str(a.from_bag), repeat_playback=False)
        prof = pipe.start(cfg)
        prof.get_device().as_playback().set_real_time(False)  # every frame, as fast as we can process
    else:
        cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, a.fps)
        cfg.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, a.fps)
        if a.bag is not None:
            a.bag.parent.mkdir(parents=True, exist_ok=True)
            cfg.enable_record_to_file(str(a.bag))
            a.bag.with_suffix(".json").write_text(json.dumps({"up_cam": up.tolist(), "g_meas": g_meas,
                                                               "exposure_us": a.exposure_us, "gain": a.gain}))
            prof = pipe.start(cfg)
        else:
            live = LiveQueue(a.max_queue)
            prof = pipe.start(cfg, live.callback)
        depth = prof.get_device().first_depth_sensor()
        depth.set_option(rs.option.emitter_enabled, 0.0)
        depth.set_option(rs.option.enable_auto_exposure, 0.0)
        depth.set_option(rs.option.exposure, a.exposure_us)
        depth.set_option(rs.option.gain, a.gain)
        if depth.supports(rs.option.global_time_enabled):
            depth.set_option(rs.option.global_time_enabled, 1.0)
    ir1 = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    ir2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
    K = ir1.get_intrinsics()
    T = np.eye(4)
    T[:3, :3] = Rw  # camera pose in the world frame: p_world = Rw @ p_cam (origin at the camera)
    cam = StereoCamera(width=848, height=480, fx=K.fx, fy=K.fy, cx=K.ppx, cy=K.ppy,
                       baseline=abs(ir1.get_extrinsics_to(ir2).translation[0]), T_base_cam=T)
    print(f"IR 848x480@{ir1.fps()}: fx {K.fx:.1f}, baseline {cam.baseline * 1000:.1f} mm, polarity {a.polarity}")
    t0_wall = time.time()

    win = "ball + paddle tracker (r rec, g background, t table, p prediction, c candidates, b polarity, +/- exposure, q quit)"
    if a.bag is not None:  # recording mode: light preview only, the recorder keeps every frame
        print(f"RECORDING raw stereo to {a.bag} (press q / Ctrl+C to stop). Detection is off while recording.", flush=True)
        n = 0
        if not a.headless:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 1272, 360)
        try:
            while not (a.seconds and time.time() - t0_wall > a.seconds):
                fs = pipe.wait_for_frames(2000)
                n += 1
                if not a.headless and n % 6 == 0:
                    vis = cv2.cvtColor(np.hstack([np.asanyarray(fs.get_infrared_frame(1).get_data()),
                                                  np.asanyarray(fs.get_infrared_frame(2).get_data())]), cv2.COLOR_GRAY2BGR)
                    cv2.putText(vis, f"REC {a.bag.name}  {n} frames  {time.time() - t0_wall:.1f} s  (q = stop)",
                                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    cv2.imshow(win, vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
        except KeyboardInterrupt:
            pass
        finally:
            pipe.stop()
            cv2.destroyAllWindows()
        wall = time.time() - t0_wall
        print(f"\n{n} frames recorded in {wall:.1f} s ({n / max(wall, 1e-6):.1f} fps)")
        return

    tr = Tracker(a, cam, up, live)
    if a.record:
        tr.start_rec()
    stop = threading.Event()
    err: list[BaseException] = []

    def worker():
        try:
            while not stop.is_set():
                if live is not None:
                    fr = live.get(2.0)
                    if fr is None:
                        raise RuntimeError("no frame from the camera for 2 s")
                else:
                    try:
                        fs = pipe.wait_for_frames(2000)
                    except RuntimeError:
                        break  # end of the recording
                    fl, frr = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
                    fr = Frame(fl.get_frame_number(), fl.get_timestamp(),
                               fl.get_frame_timestamp_domain() == rs.timestamp_domain.global_time,
                               np.asanyarray(fl.get_data()).copy(), np.asanyarray(frr.get_data()).copy())
                tr.process(fr)
        except BaseException as e:  # noqa: BLE001
            err.append(e)
        finally:
            stop.set()

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    show_pred, show_cands = True, False
    exposure = a.exposure_us
    if not a.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1272, 360)
    t_status = time.time()
    t_snap = 0.0
    period = 1.0 / a.display_hz
    try:
        while not stop.is_set():
            t_loop = time.time()
            if a.seconds and t_loop - t0_wall > a.seconds:
                break
            n_expected, skipped = tr.stats()
            ph = tr.proc_hist[-180:]
            if a.headless:
                if t_loop - t_status > 2.0 and ph:
                    t_status = t_loop
                    pad = tr.paddle
                    print(f"{tr.fps:5.1f} fps processed | camera frames {n_expected}, missing {skipped} | queue "
                          f"{len(live) if live is not None else 0} | proc p50 {np.median(ph):.1f} ms p99 "
                          f"{np.percentile(ph, 99):.1f} ms | ball found {100 * tr.n_found / max(tr.n_frames, 1):.0f}% | "
                          + ("paddle -" if pad is None else f"paddle ({pad.center[0]:+.3f},{pad.center[1]:+.3f},"
                             f"{pad.center[2]:+.3f}) m tilt {pad.tilt_deg:.1f} deg"), flush=True)
                time.sleep(0.05)
                continue
            snap = tr.snap
            if snap is None:
                time.sleep(0.01)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
                continue
            L, R, hit, est, traj, pad, cands, surf_name, confirmed = snap
            vis = [cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) for img in (L, R)]
            if pad is not None:
                tr.paddle_det.draw(vis[0], vis[1], pad)
            if show_cands:
                for img, cc in zip(vis, cands):
                    for c in cc:
                        cv2.circle(img, (int(c.u), int(c.v)), int(c.radius_px), (0, 200, 255), 1)
            ball_txt = ""
            if hit is not None:
                col = (0, 0, 255) if confirmed else (0, 140, 255)
                for img, dd in zip(vis, (hit.left, hit.right)):
                    cv2.circle(img, (int(round(dd.u * 4)), int(round(dd.v * 4))), int(round(dd.radius_px * 4)),
                               col, 1, cv2.LINE_AA, shift=2)
                # exposure helper: ball vs local background gray level (aim: no saturation, big difference)
                u, v, r = int(round(hit.left.u)), int(round(hit.left.v)), max(2, int(hit.left.radius_px))
                y0, y1, x0, x1 = max(0, v - 3 * r), min(480, v + 3 * r + 1), max(0, u - 3 * r), min(848, u + 3 * r + 1)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                d2 = (xx - hit.left.u) ** 2 + (yy - hit.left.v) ** 2
                patch = L[y0:y1, x0:x1]
                inner, ring = patch[d2 < (0.7 * r) ** 2], patch[(d2 > (1.6 * r) ** 2) & (d2 < (2.6 * r) ** 2)]
                if inner.size and ring.size:
                    bv, gv = float(np.percentile(inner, 90)), float(np.median(ring))
                    ball_txt = (f" | ball {bv:.0f} / bg {gv:.0f}" + (" SATURATED, lower exposure" if bv >= 250 else "")
                                + (" LOW CONTRAST" if abs(bv - gv) < 40 else ""))
            if traj is not None and show_pred:  # EKF prediction of the next 0.6 s, projected into the left image
                pts = []
                for pw in traj:
                    uL, v, _, _ = cam.project(pw)
                    if 0 <= uL < 848 and 0 <= v < 480:
                        pts.append((int(uL), int(v)))
                for q1, q2 in zip(pts, pts[1:]):
                    cv2.line(vis[0], q1, q2, (0, 255, 0), 1, cv2.LINE_AA)
            lat = tr.lat_hist[-90:]
            lat = 1000 * np.nanmedian(lat) if np.isfinite(lat).any() else float("nan")
            lines = [f"{tr.fps:5.1f} fps | missing {skipped}/{n_expected} | proc {np.median(ph) if ph else 0:.1f} ms | "
                     f"latency {lat:4.1f} ms | found {100 * tr.n_found / max(tr.n_frames, 1):4.1f}% | {tr.polarity}"
                     f"{'' if hit is None else ' (' + hit.polarity + ')'} | table "
                     f"{'-' if tr.table_z is None else f'{tr.table_z:+.3f}'} m | {'REC' if tr.recording else ''}"]
            if est is not None:
                p, vv = est
                h = ""
                if surf_name == "paddle" and pad is not None:
                    h = f" | above paddle {100 * ((p - pad.center) @ pad.normal - tr.a.ball_radius):5.1f} cm"
                elif tr.table_z is not None:
                    h = f" | above table {100 * (p[2] - tr.a.ball_radius - tr.table_z):5.1f} cm"
                lines.append(f"ball ({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) m | v ({vv[0]:+.2f},{vv[1]:+.2f},{vv[2]:+.2f}) "
                             f"|v| {np.linalg.norm(vv):.2f} m/s{h} | bounces {tr.bounces}"
                             + (f" | e {tr.e_hist[-1]:.2f}" if tr.e_hist else ""))
            if pad is not None:
                lines.append(f"paddle ({pad.center[0]:+.3f},{pad.center[1]:+.3f},{pad.center[2]:+.3f}) m | tilt "
                             f"{pad.tilt_deg:4.1f} deg | normal ({pad.normal[0]:+.3f},{pad.normal[1]:+.3f},"
                             f"{pad.normal[2]:+.3f}) | {np.linalg.norm(pad.center):.2f} m from camera")
            else:
                lines.append("paddle: not found")
            lines.append(f"exposure {exposure:.0f} us{ball_txt}")
            for i, txt in enumerate(lines):
                cv2.putText(vis[0], txt, (8, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.imshow(win, np.hstack(vis))
            if a.snap_every > 0 and time.time() - t_snap > a.snap_every:
                t_snap = time.time()
                cv2.imwrite(str(a.out_dir / "live.png"), np.hstack(vis))
            key = cv2.waitKey(max(1, int(1000 * (period - (time.time() - t_loop))))) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                tr.cmds.put(("rec", None))
            if key == ord("g"):
                tr.cmds.put(("bg", None))
            if key == ord("t"):
                tr.cmds.put(("table", None))
            if key == ord("b"):
                tr.cmds.put(("polarity", None))
            if key == ord("p"):
                show_pred = not show_pred
            if key == ord("c"):
                show_cands = not show_cands
            if key in (ord("+"), ord("=")) and depth is not None:
                exposure = min(exposure * 1.25, 10000.0)
                depth.set_option(rs.option.exposure, exposure)
            if key == ord("-") and depth is not None:
                exposure = max(exposure / 1.25, 100.0)
                depth.set_option(rs.option.exposure, exposure)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        th.join(timeout=3.0)
        tr.stop_rec()
        pipe.stop()
        tr.finder.close()
        tr.paddle_pool.shutdown(wait=False)
        if not a.headless:
            cv2.destroyAllWindows()
    if err and not isinstance(err[0], KeyboardInterrupt):
        print("processing thread stopped:", repr(err[0]))
    wall = time.time() - t0_wall
    lat = np.array(tr.lat_hist, dtype=float) * 1000
    pm = np.array(tr.proc_hist) if tr.proc_hist else np.zeros(1)
    n_expected, _ = tr.stats()
    n_over = live.n_overflow if live is not None else 0
    print(f"\n{tr.n_frames} frames processed in {wall:.1f} s; ball found (confirmed track) in "
          f"{100 * tr.n_found / max(tr.n_frames, 1):.1f}%")
    print(f"camera frame counter: {n_expected} frames produced, {tr.n_cam_gap} never delivered (USB / camera), "
          f"{n_over} skipped by us (queue overflow) -> "
          f"{100 * (n_expected - tr.n_cam_gap - n_over) / max(n_expected, 1):.2f}% of the camera's frames processed")
    print(f"processing per frame: median {np.median(pm):.2f} ms, p95 {np.percentile(pm, 95):.2f}, p99 "
          f"{np.percentile(pm, 99):.2f}, max {pm.max():.2f} ms (budget at {ir1.fps()} fps: {1000 / ir1.fps():.1f} ms)")
    if np.isfinite(lat).any():
        print(f"latency (frame timestamp -> processed) median {np.nanmedian(lat):.1f} ms, p95 {np.nanpercentile(lat, 95):.1f} ms")
    if tr.paddle is not None:
        p = tr.paddle
        print(f"paddle: center {np.round(p.center, 4)} m, normal {np.round(p.normal, 3)}, tilt {p.tilt_deg:.2f} deg, "
              f"stereo radius {1000 * p.radius:.1f} mm")


if __name__ == "__main__":
    main()
