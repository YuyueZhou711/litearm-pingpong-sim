#!/usr/bin/env python3
"""Run a bounce policy on the real arm, or in MuJoCo through EXACTLY the same code path (sim2sim before the robot).

    # MuJoCo (simulated D435i with latency / noise, joint zero errors, friction): watch it, or measure 10 balls
    python real/deploy_bounce.py --backend mujoco --policy deploy/policies/X.npz --viewer
    python real/deploy_bounce.py --backend mujoco --policy deploy/policies/X.npz --episodes 10

    # real arm (--cams calib, the default): tools/ball_stream.py running in another terminal (D435i
    # infrared stereo -> ball in the BASE frame from logs/calib/cams_to_base.json); no camera calibration here
    python real/deploy_bounce.py --backend real --policy deploy/policies/X.npz --mode shadow --no-wrist
    python real/deploy_bounce.py --backend real --policy deploy/policies/X.npz --no-wrist     # bounce
    # --cams tracker: tools/d435_ball_tracker.py --udp 127.0.0.1:9870 (sees the white paddle face, the
    # camera -> base transform is measured here with 9 paddle points)

Chain (50 Hz): D435i ball points (camera gravity frame, exposure time stamps) -> camera-to-base transform (measured
here with the paddle: tracker paddle centers vs forward kinematics) -> BallEKF in the base frame (flight with drag,
impacts on the paddle from the encoders' FK) -> latency-compensated ball state "now" -> 24-dim observation ->
policy -> EMA joint targets (same as Isaac Lab) -> driver (spline playback, friction feed-forward, rate cap).

Leveling: the real paddle's orientation differs from the model's by the joint zero errors and the mounting (the
camera measured 8.9 deg at home where the model with gravity sag says ~6). That difference is measured once at home
and turned into a joint offset d on joints 4 / 6: the policy sees q + d and the motors get target - d, so the policy
lives in the model's world. (The gravity sag itself is not compensated: the policy was trained with it.)

Safety: the policy's joint window (spec.BOUNCE.JOINT_LIMITS), target rate cap (= training), the ball must be seen
(lost > 0.3 s, below the paddle or > 25 cm away -> back to home), Ctrl+C -> home -> rest pose -> motors off.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT / "source"))

import balance_ball as bb  # noqa: E402

from rebot_lab import spec  # noqa: E402
from rebot_lab.carry import PaddleIK, frame_from_normal  # noqa: E402
from rebot_lab.perception.ekf import BallEKF, Paddle  # noqa: E402
from rebot_lab.policy_io import EmaJointTargets, NumpyMLPPolicy  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402

V = spec.BOUNCE_V5
HOME = spec.BOUNCE.DEFAULT_JOINT_POS.copy()
CAL_FILE = ROOT / "logs" / "bounce" / "camera_to_base.json"
J4, J6 = 3, 5


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Model:
    """Forward kinematics of the paddle face (center, normal) from joint angles."""

    def __init__(self):
        self.chain = UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK)
        self.ik = PaddleIK(self.chain, spec.URDF_JOINT_LIMITS)

    def paddle(self, q):
        T = self.chain.fk(np.asarray(q, float))
        return T[:3, 3].copy(), T[:3, 2].copy()

    def level_offset(self, q, n_true_b, iters: int = 3) -> np.ndarray:
        """d (joints 4, 6 only) such that FK(q + d) has the face normal n_true_b."""
        d = np.zeros(6)
        for _ in range(iters):
            n0 = self.paddle(q + d)[1]
            J = np.zeros((2, 2))
            for k, j in enumerate((J4, J6)):
                dq = np.zeros(6)
                dq[j] = 1e-3
                J[:, k] = (self.paddle(q + d + dq)[1] - n0)[:2] / 1e-3
            step = np.linalg.solve(J, (n_true_b - n0)[:2])
            d[J4] += step[0]
            d[J6] += step[1]
        return d


# camera -> robot base, and paddle leveling
def move_and_hold(arm, src, now_fn, q_to, seconds: float, q_from=None):
    """Minimum-jerk move to q_to, hold, and collect (tracker pad_c, pad_n, measured q) over the last 60 %."""
    q_from = np.asarray(arm._target if q_from is None else q_from, float).copy()
    T_move = max(0.4, 1.875 * float(np.max(np.abs(q_to - q_from))) / 0.3)
    t0 = now_fn()
    rows = []
    while now_fn() - t0 < T_move + seconds:
        u = min(1.0, (now_fn() - t0) / T_move)
        arm.command(q_from + (q_to - q_from) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5))
        arm.tick()
        for m in src.messages(now_fn()):
            if now_fn() - t0 > T_move + 0.4 * seconds and "pad_c" in m:
                rows.append((np.array(m["pad_c"]), np.array(m["pad_n"]), arm.state()[1].copy()))
    return rows


def calibrate(arm, src, now_fn, model: Model, level_bias_cam=np.zeros(2)):
    """Paddle at 9 points around home (face kept level by IK): tracker centers (camera gravity frame) vs FK centers
    (base frame) -> yaw + translation (both frames have z up: the camera's from its IMU). Then the leveling offset."""
    p_home, n_home = model.paddle(HOME)
    R_level = frame_from_normal(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    offsets = [(0, 0, 0), (0.06, 0, 0), (-0.05, 0, 0), (0, 0.07, 0), (0, -0.07, 0), (0, 0, 0.05), (0, 0, -0.04),
               (0.04, 0.05, 0.03), (-0.04, -0.05, -0.02)]
    C, P, N, Q = [], [], [], []
    q_prev = HOME.copy()
    for k, off in enumerate(offsets):
        q_goal, err = model.ik.solve(q_prev, p_home + np.array(off), R_level, iters=30)
        if np.linalg.norm(err[:3]) > 0.003:
            print(f"  point {k}: out of reach, skipped")
            continue
        rows = move_and_hold(arm, src, now_fn, q_goal, 1.5)
        if len(rows) < 10:
            print(f"  point {k}: paddle not seen by the camera ({len(rows)} frames), skipped")
            q_prev = q_goal
            continue
        c = np.median([r[0] for r in rows], 0)
        n = np.mean([r[1] for r in rows], 0)
        q = np.mean([r[2] for r in rows], 0)
        C.append(c)
        N.append(n / np.linalg.norm(n))
        Q.append(q)
        P.append(model.paddle(q)[0])
        q_prev = q_goal
        print(f"  point {k + 1}/{len(offsets)}: {len(rows)} frames", flush=True)
    if len(C) < 5:
        raise RuntimeError("too few calibration points: is the tracker running and the paddle in the camera view?")
    C, P, N, Q = map(np.array, (C, P, N, Q))
    d = np.zeros(6)
    for _ in range(3):  # (yaw, t) with the current leveling offset, then the offset with the new yaw
        Pm = np.array([model.paddle(q + d)[0] for q in Q])
        cc, pc = C - C.mean(0), Pm - Pm.mean(0)
        yaw = np.arctan2(np.sum(cc[:, 0] * pc[:, 1] - cc[:, 1] * pc[:, 0]), np.sum(cc[:, 0] * pc[:, 0] + cc[:, 1] * pc[:, 1]))
        R = rot_z(yaw)
        t = Pm.mean(0) - R @ C.mean(0)
        # leveling at home (point 0): true face normal in the base frame vs the model's
        n_cam = N[0].copy()
        n_cam[:2] -= level_bias_cam  # camera IMU 'level' vs true level (learned by the balancing task)
        n_b = R @ (n_cam / np.linalg.norm(n_cam))
        d = model.level_offset(Q[0], n_b)
    res = np.linalg.norm((C @ R.T + t) - np.array([model.paddle(q + d)[0] for q in Q]), axis=1)
    tilt_model = np.degrees(np.arccos(np.clip(model.paddle(Q[0])[1][2], -1, 1)))
    tilt_true = np.degrees(np.arccos(np.clip(n_b[2], -1, 1)))
    cal = {"yaw_deg": float(np.degrees(yaw)), "t": t.tolist(), "level_offset_deg": np.degrees(d).tolist(),
           "rms_mm": float(1000 * np.sqrt(np.mean(res ** 2))), "max_mm": float(1000 * res.max()), "n_points": len(C),
           "tilt_at_home_model_deg": float(tilt_model), "tilt_at_home_camera_deg": float(tilt_true),
           "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(f"camera -> base: yaw {cal['yaw_deg']:.1f} deg, t {np.round(t, 3)} m, fit RMS {cal['rms_mm']:.1f} mm "
          f"(max {cal['max_mm']:.1f} mm, {len(C)} points)")
    print(f"paddle at home: tilt {tilt_true:.2f} deg (camera) vs {tilt_model:.2f} deg (model with the measured joint "
          f"angles) -> offset joint4 {np.degrees(d[J4]):+.2f} deg, joint6 {np.degrees(d[J6]):+.2f} deg")
    move_and_hold(arm, src, now_fn, HOME, 0.3)
    return cal


def load_cal(cal):
    return rot_z(np.radians(cal["yaw_deg"])), np.array(cal["t"]), np.radians(np.array(cal["level_offset_deg"]))


# the bounce loop
class Bouncer:
    def __init__(self, arm, src, now_fn, policy, model: Model, cal, a, log=None):
        self.arm, self.src, self.now, self.policy, self.model, self.a, self.log = arm, src, now_fn, policy, model, a, log
        self.Rcb, self.tcb, self.d = load_cal(cal)
        self.ema = EmaJointTargets(spec.BOUNCE.JOINT_LIMITS, spec.BOUNCE.EMA_ALPHA)
        self.ekf = BallEKF(ball_radius=spec.BOUNCE.BALL_RADIUS, restitution=a.ekf_restitution, gravity=a.ekf_gravity)
        self.meas_sigma = a.meas_sigma_mm / 1000.0
        self.pad_prev = None
        self.n_meas = 0
        self.last_meas = -1e9
        self.log_err = [] if (getattr(a, "sim_truth_ball", False) or getattr(a, "sim_err_log", None)) else None
        self.black_pf: list[np.ndarray] = []  # static false detections, paddle frame (move with the arm: mount, gripper)
        self.black_b: list[np.ndarray] = []  # ... and base frame (scene objects)
        self.raw_log = None  # csv writer: every ball measurement and what was done with it
        self.relay_log = None  # csv writer: relay balance / wait steps (wrist offset, filter state, integral, tilt)
        self.lam = float(cal.get("stereo_scale", 1.0))  # stereo distance factor (learned with the ball on the face)
        self.wr = None  # wrist camera (balance_ball.WristPrimary): ball offset in the paddle frame
        self.wrist_new: list = []
        self.last_wrist = -1e9
        from collections import deque

        self.q_hist: deque = deque(maxlen=60)  # (time, virtual q): paddle pose at a measurement's time
        self.pad_hist: deque = deque(maxlen=40)  # (time, center, normal, velocity) for BallEKF (paddle_fn)
        self.phase = "wait"
        self.recent: list[float] = []  # times of accepted measurements (start condition)

    def to_base(self, m):
        """(base-frame ball point, unit camera->ball ray in the base frame) of a message, or None.
        'ball_base' (tools/ball_stream.py): already in the base frame; 'ball' (old tracker): camera gravity frame."""
        if "ball_base" in m:
            return np.asarray(m["ball_base"], float), np.asarray(m.get("ray", (0.0, 1.0, 0.0)), float)
        if "ball" in m:
            b = np.asarray(m["ball"], float)
            return self.Rcb @ (self.lam * b) + self.tcb, self.Rcb @ (b / max(np.linalg.norm(b), 1e-6))
        return None

    def flush(self) -> None:
        """Drop what the tracker sent while nobody listened (arm moves, yes/no prompts): seconds-old data."""
        self.src.messages(self.now())

    def pad_frame(self, q_virtual):
        T = self.model.chain.fk(q_virtual)
        return T[:3, 3].copy(), T[:3, :3].copy()

    def learn_static(self, seconds: float) -> None:
        """Paddle EMPTY at home: whatever the tracker reports as a ball now is a static spot (bright metal on the mount
        or gripper, a screw hole, ...). Remember it in the paddle frame and the base frame and never use it."""
        pts_pf, pts_b = [], []
        self.flush()
        t_end = self.now() + seconds
        while self.now() < t_end:
            self.send(HOME, True)
            self.arm.tick()
            qv, _ = self.state_q()
            c, Rp = self.pad_frame(qv)
            for m in self.src.messages(self.now()):
                zr = self.to_base(m)
                if zr is not None and self.now() - float(m["t"]) < 0.15:
                    z = zr[0]
                    pts_pf.append(Rp.T @ (z - c))
                    pts_b.append(z)
                    if self.raw_log is not None:
                        self.raw_log.writerow([f"{m['t']:.4f}", f"{self.now():.4f}", "learn", *np.round(z, 4), "static"])
        if getattr(self.a, "no_blacklist", False):
            pts_pf, pts_b = [], []
        for pts, out in ((pts_pf, self.black_pf), (pts_b, self.black_b)):
            pts = list(pts)
            while pts:  # greedy clusters of 2 cm; keep the ones seen in >= 5 frames
                c0 = pts[0]
                near = [x for x in pts if np.linalg.norm(x - c0) < 0.02]
                pts = [x for x in pts if np.linalg.norm(x - c0) >= 0.02]
                if len(near) >= 5:
                    out.append(np.mean(near, 0))
        if self.black_pf:
            print(f"static spots the tracker reports as a ball (ignored from now on), paddle frame (cm): "
                  f"{[np.round(100 * x, 1).tolist() for x in self.black_pf]}", flush=True)
        else:
            print("no static false detections", flush=True)

    def level_pose(self) -> np.ndarray:
        """Model-world joint target (virtual q) that holds the face TRULY level at the home position: IK for a level
        face, then closed on the MEASURED joint angles (the PD sags under gravity; FK of q + d = the true face).
        Moves the arm there; computed once and cached."""
        if getattr(self, "_q_level", None) is not None:
            move_and_hold(self.arm, self.src, self.now, self._q_level - self.d, 0.3)
            return self._q_level
        p_home = self.model.paddle(HOME)[0]
        R_level = frame_from_normal(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        q_lev, _ = self.model.ik.solve(HOME, p_home, R_level, iters=30)
        move_and_hold(self.arm, self.src, self.now, q_lev - self.d, 0.3)
        for _ in range(4):
            qv, _ = self.state_q()
            n_meas = self.model.paddle(qv)[1]
            corr = self.model.level_offset(qv, np.array([0.0, 0.0, 1.0])) if abs(n_meas[2]) < 0.99999 else np.zeros(6)
            q_lev = q_lev + corr
            move_and_hold(self.arm, self.src, self.now, q_lev - self.d, 0.4)
        n_meas = self.model.paddle(self.state_q()[0])[1]
        print(f"  face level: tilt {np.degrees(np.arccos(np.clip(n_meas[2], -1, 1))):.2f} deg", flush=True)
        self._q_level = q_lev
        return q_lev

    def learn_scale(self, seconds: float) -> bool:
        """Ball lying on the face: its stereo point and its 'ball_plane' point should be the same, so the stereo
        distance factor is |ball_plane| / |ball| (camera frame, origin at the camera)."""
        ratios = []
        print("  leveling the paddle first (a few seconds, keep the ball in your hand) ...", flush=True)
        q_lev = self.level_pose()  # at home the face hangs ~6-7 deg: the ball would roll off at once
        print(f"  >>> PUT THE BALL ON THE PADDLE NOW (near the middle), then take your hand away -- {seconds:.0f} s",
              flush=True)
        if getattr(self, "on_level", None) is not None:
            self.on_level()
        self.flush()
        n_msg = n_pad = n_ball = n_bp = 0
        t_end = self.now() + seconds
        next_cd = self.now() + 2.0
        while self.now() < t_end:
            if self.now() >= next_cd:
                print(f"     ... {t_end - self.now():.0f} s left", flush=True)
                next_cd += 2.0
            self.arm.command(q_lev - self.d)
            self.arm.tick()
            qv, _ = self.state_q()
            c, Rp = self.pad_frame(qv)
            for m in self.src.messages(self.now()):
                n_msg += 1
                n_pad += "pad_c" in m
                n_ball += "ball" in m
                n_bp += "ball_plane" in m
                if "ball" in m and "ball_plane" in m:
                    b, bp = np.asarray(m["ball"], float), np.asarray(m["ball_plane"], float)
                    rel = Rp.T @ (self.Rcb @ bp + self.tcb - c)
                    if np.hypot(rel[0], rel[1]) < 0.07:
                        ratios.append(np.linalg.norm(bp) / max(np.linalg.norm(b), 1e-6))
        print(f"  camera: {n_msg} frames, paddle seen in {n_pad}, a ball in {n_ball}, ball on the face plane in {n_bp}, "
              f"over the face {len(ratios)}", flush=True)
        move_and_hold(self.arm, self.src, self.now, HOME - self.d, 0.2)
        if len(ratios) < 40:
            print(f"  only {len(ratios)} frames of a ball on the face: stereo factor not learned (still {self.lam:.3f})")
            return False
        lam = float(np.median(ratios))
        spread = float(np.percentile(ratios, 84) - np.percentile(ratios, 16)) / 2
        if not 0.85 < lam < 1.15:
            print(f"  stereo factor {lam:.3f} is implausible: not used")
            return False
        self.lam = lam
        print(f"  stereo distance factor {lam:.3f} (+-{spread:.3f} = +-{1000 * spread * 0.76:.0f} mm at 0.76 m) "
              f"from {len(ratios)} frames", flush=True)
        return True

    def plausible(self, z, c, Rp) -> str | None:
        """None if z can be the ball in play, else the reason."""
        rel = Rp.T @ (z - c)  # paddle frame: x, y on the face, z up from it
        if any(np.linalg.norm(rel - x) < 0.03 for x in self.black_pf) or any(np.linalg.norm(z - x) < 0.03 for x in self.black_b):
            return "static"
        if np.hypot(rel[0], rel[1]) > 0.35 or rel[2] < -0.10:
            return "far"
        if rel[2] < 0.05 and np.hypot(rel[0], rel[1]) > 0.085:
            return "beside the face"  # at paddle height but not over the face: mount, gripper, hand
        return None

    def paddle_now(self, q_virtual, now):
        c, n = self.model.paddle(q_virtual)
        v = np.zeros(3) if self.pad_prev is None or now <= self.pad_prev[0] else (c - self.pad_prev[1]) / (now - self.pad_prev[0])
        self.pad_prev = (now, c, v)
        self.pad_hist.append((now, c, n, v))
        return Paddle(center=c, normal=n, velocity=v)

    def paddle_fn(self, t: float) -> Paddle:
        """The face at a past time t: linear interpolation of the recorded poses (BallEKF propagates measurement-to-
        measurement against where the paddle WAS, not where it is now)."""
        H = self.pad_hist
        if not H or t >= H[-1][0]:
            tq, c, n, v = H[-1]
            return Paddle(center=c + v * max(0.0, t - tq), normal=n, velocity=v)
        if t <= H[0][0]:
            return Paddle(center=H[0][1], normal=H[0][2], velocity=H[0][3])
        k = len(H) - 1
        while k > 0 and H[k - 1][0] > t:
            k -= 1
        (t0, c0, n0, v0), (t1, c1, n1, v1) = H[k - 1], H[k]
        w = (t - t0) / max(t1 - t0, 1e-6)
        n = (1 - w) * n0 + w * n1
        return Paddle(center=(1 - w) * c0 + w * c1, normal=n / np.linalg.norm(n), velocity=(1 - w) * v0 + w * v1)

    def measurement(self, m, c, Rp):
        """(base-frame point, covariance, kind) from one tracker message.
        Near the face: 'ball_plane' (camera ray through the ball center meets the plane one radius above the face):
        precise, and from the same paddle pose the calibration used. In the air: the stereo point, scaled by the
        learned distance factor, with a large error ALONG the camera ray (one pixel of disparity ~ 2.7 cm at 0.76 m)."""
        z_st, u = self.to_base(m)
        rel_st = Rp.T @ (z_st - c)
        if "ball_plane" in m and "ball" in m:
            z_bp = self.Rcb @ np.asarray(m["ball_plane"], float) + self.tcb
            rel_bp = Rp.T @ (z_bp - c)
            # only for a ball LYING / ROLLING on the face: for a ball in the air (also 2-6 cm above the face, just
            # before / after a bounce) the ray-plane point is wrong, and that broke the estimate at every bounce
            on_face = np.hypot(rel_bp[0], rel_bp[1]) < 0.08 and rel_st[2] < 0.06
            if on_face:
                if self.ekf.x is None:
                    on_face = True  # nothing better known: a ball seen low at the face for the first time
                else:
                    h = float(Rp[:, 2] @ (self.ekf.x[:3] - c))
                    v_rel = self.ekf.x[3:] - (self.pad_prev[2] if self.pad_prev is not None else 0.0)
                    on_face = bool(self.ekf.on_paddle) or (h < 0.03 and float(np.linalg.norm(v_rel)) < 0.3)
            if on_face:
                return z_bp, np.eye(3) * 0.003 ** 2, "plane"
        R = np.eye(3) * self.meas_sigma ** 2 + np.outer(u, u) * (self.a.ray_sigma_mm / 1000.0) ** 2
        return z_st, R, "stereo"

    def sense(self, now, pad: Paddle, q_virtual):
        c, Rp = self.pad_frame(q_virtual)
        for m in self.src.messages(now):
            if "ball" not in m and "ball_base" not in m:
                continue
            if now - float(m["t"]) > 0.15:  # stale (the loop was busy): useless for a bouncing ball
                if self.raw_log is not None:
                    self.raw_log.writerow([f"{m['t']:.4f}", f"{now:.4f}", self.phase, "", "", "", "stale"])
                continue
            z, R, kind = self.measurement(m, c, Rp)
            why = self.plausible(z, c, Rp)
            if why is None:
                why = kind if self.ekf.update(float(m["t"]), z, R, self.paddle_fn) else "ekf outlier"
                if why != "ekf outlier":
                    self.n_meas += 1
                    self.last_meas = max(self.last_meas, float(m["t"]))
                    self.recent.append(now)
            if self.raw_log is not None:
                self.raw_log.writerow([f"{m['t']:.4f}", f"{now:.4f}", self.phase, *np.round(z, 4), why])
        self.wrist_new = []
        if self.wr is not None:
            for t, e in self.wr.poll():
                if np.linalg.norm(e) > 0.08:
                    continue
                self.wrist_new.append((t, e))
                self.last_wrist = max(self.last_wrist, t)
                # into the ball filter only for a ball low over the face and slow: the wrist offset assumes the ball
                # ON the face (scale from its own size), and it is ~60 ms late (fused as if it were in order)
                use = self.ekf.x is None
                if not use:
                    h = float(Rp[:, 2] @ (self.ekf.x[:3] - c))
                    use = h < 0.04 and float(np.linalg.norm(self.ekf.x[3:] - pad.velocity)) < 0.5
                if not use:
                    continue
                c_t, Rp_t = self.pad_at(t)
                z = c_t + Rp_t @ np.array([e[0], e[1], spec.BOUNCE.BALL_RADIUS])
                Rw = Rp_t @ np.diag([0.005 ** 2, 0.005 ** 2, 0.004 ** 2]) @ Rp_t.T
                ok = self.ekf.update(max(float(t), self.ekf.t if self.ekf.x is not None else float(t)), z, Rw, self.paddle_fn)
                if ok:
                    self.n_meas += 1
                    self.last_meas = max(self.last_meas, float(t))
                    self.recent.append(now)
                if self.raw_log is not None:
                    self.raw_log.writerow([f"{t:.4f}", f"{now:.4f}", self.phase, *np.round(z, 4),
                                           "wrist" if ok else "wrist outlier"])
        self.recent = [x for x in self.recent if now - x < 0.25]
        return self.ekf.query(now, self.paddle_fn)

    def pad_at(self, t: float):
        """Paddle face (center, rotation) at a past time t, from the recorded joint angles."""
        q = self.q_hist[-1][1] if self.q_hist else HOME
        for tq, qq in reversed(self.q_hist):
            q = qq
            if tq <= t:
                break
        return self.pad_frame(q)

    def state_q(self):
        _, q, dq = self.arm.state()
        self.q_hist.append((self.now(), q + self.d))
        return q + self.d, dq  # model-world joint angles (leveling offset), velocities

    def send(self, q_target_virtual, shadow: bool):
        self.arm.command(HOME - self.d if shadow else q_target_virtual - self.d)

    def episode(self, max_s: float, shadow: bool, wait_s: float, sim=None):
        """Wait for a ball over the paddle, then run the policy until the ball is lost. Returns stats."""
        now = self.now
        t_wait_end = now() + wait_s
        self.flush()
        self.n_meas = 0
        self.phase = "wait"
        self.ekf = BallEKF(ball_radius=spec.BOUNCE.BALL_RADIUS, restitution=self.a.ekf_restitution, gravity=self.a.ekf_gravity)
        # ---- wait: hold home until the ball is seen in play: over the face (not beside it), tracked steadily
        t_low = None
        while True:
            if now() > t_wait_end:
                return None
            qv, _ = self.state_q()
            pad = self.paddle_now(qv, now())
            est = self.sense(now(), pad, qv)
            self.send(HOME, True)
            self.arm.tick()
            # 4 detections in the last 0.25 s: at 45 fps a dropped ball is on the paddle ~0.25 s after it is first
            # seen; waiting for 8 started the policy too late (first hit missed) or never
            if est is not None and len(self.recent) >= 4 and now() - self.last_meas < 0.1:
                p, v = est
                rel = p - pad.center
                over = np.linalg.norm(rel[:2]) < 0.06
                # start only with a RELEASED ball (as in training): falling over the face, or lying / rolling low on
                # it. A ball still held in the hand above the paddle must not start the policy (it is a state the
                # policy never saw, and it reacted with large moves)
                falling = over and 0.02 < rel[2] < 0.6 and v[2] < -0.4
                low = over and -0.005 < rel[2] < 0.05 and float(np.linalg.norm(v - pad.velocity)) < 0.3
                t_low = (t_low or now()) if low else None
                if falling or (t_low is not None and now() - t_low > 0.25):
                    break
        self.phase = "run"
        # ---- run
        qv, _ = self.state_q()
        self.ema.reset(qv)
        t0 = now()
        hits, apex, prev_vz, top = 0, [], None, -1e9
        reason = "time"
        while now() - t0 < max_s:
            qv, dq = self.state_q()
            pad = self.paddle_now(qv, now())
            est = self.sense(now(), pad, qv)
            if est is None or now() - self.last_meas > 0.3:
                reason = "ball lost (camera)"
                break
            p, v = est
            if sim is not None and self.log_err is not None:  # debug: estimate vs truth (and optionally use the truth)
                p_true, v_true = sim.d.qpos[sim.bq:sim.bq + 3].copy(), sim.d.qvel[sim.bv:sim.bv + 3].copy()
                h_true = float((p_true - pad.center) @ pad.normal) - spec.BOUNCE.BALL_RADIUS
                self.log_err.append((now(), h_true, *(p - p_true), *(v - v_true), v_true[2]))
                if self.a.sim_truth_ball:
                    p, v = p_true, v_true
            rel = p - pad.center
            if rel[2] < -0.05:
                reason = "ball below the paddle"
                break
            if np.linalg.norm(p[:2] - self.model.paddle(HOME)[0][:2]) > 0.25:
                reason = "ball out of reach"
                break
            obs = np.concatenate([qv - HOME, dq, p, v, self.ema.last_raw]).astype(np.float32)
            raw = self.policy(obs)
            target = self.ema(raw)
            self.send(target, shadow)
            # stats: impacts (vz flips up near the paddle), apex heights above the face
            top = max(top, rel[2])
            if prev_vz is not None and prev_vz < -0.3 and v[2] > 0.3 and rel[2] < 0.06:
                hits += 1
            if prev_vz is not None and prev_vz > 0 >= v[2] and rel[2] > 0.03:
                apex.append(rel[2] - spec.BOUNCE.BALL_RADIUS)
            prev_vz = v[2]
            if self.log is not None:
                self.log.writerow([f"{now():.4f}", int(shadow), *np.round(qv, 4), *np.round(target, 4),
                                   *np.round(p, 4), *np.round(v, 3), *np.round(raw, 3)])
            self.arm.tick()
        dur = now() - t0
        # back to home smoothly (EMA from the last target)
        q_from = self.arm._target.copy()
        self.phase = "home"
        for i in range(1, 51):
            u = i / 50
            self.arm.command(q_from + (HOME - self.d - q_from) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5))
            self.arm.tick()
            qv, _ = self.state_q()
            self.sense(now(), self.paddle_now(qv, now()), qv)  # keep reading the camera (no stale backlog)
        return {"seconds": dur, "hits": hits, "apex_mean": float(np.mean(apex)) if apex else 0.0,
                "apex_std": float(np.std(apex)) if apex else 0.0, "reason": reason}


    def relay(self, total_s: float, shadow: bool, sim=None) -> dict:
        """Catch -> center -> launch -> bounce -> (ball back on the paddle) -> catch ... for total_s seconds.

        wait     paddle held truly level; the wrist camera has not seen a ball yet
        balance  the wrist-camera ball-on-plate controller (real/balance_ball.py, the one that already catches a
                 dropped ball and settles it) brings the ball to the face center
        bounce   ball centered and still for 0.6 s -> the bounce policy takes over from that resting state (= the
                 training's "ball put on the paddle" start); it ends when the ball comes back to rest on the face
                 (the policy did not launch / stopped), or is lost -> balance again (if the wrist sees the ball)
        shadow: the bounce policy only computes; the arm keeps balancing (balance and wait are real motion)."""
        from rebot_lab.balance import BalanceGains, BallPlateController

        now = self.now
        q_level = self.level_pose()
        Jp = bb.tilt_jacobian(self.model.ik, q_level)
        a = self.a
        # i_max 0.25 (balance_ball: 0.17 = 2.5 deg with ki 1.5): a ball that came to rest in the texture of the printed
        # face needs ~2.5-6 deg to roll out of it (observed: stuck 2.3 cm off-center at 1.8 deg for 48 s)
        gains = BalanceGains(kp=4.0, kd=3.5, ki=1.5, i_max=0.25, max_tilt=np.radians(8.0), act_delay=0.04)
        ctrl = BallPlateController(gains, sigma_meas=0.006, q_acc=0.3)
        self.flush()
        if self.wr is not None:
            self.wr.poll()
        self.ekf = BallEKF(ball_radius=spec.BOUNCE.BALL_RADIUS, restitution=a.ekf_restitution, gravity=a.ekf_gravity)
        state, t_state, t_still = "wait", now(), None
        from collections import deque

        wrist_hist: deque = deque(maxlen=60)  # (time, raw wrist offset): the hand-over test
        blend = None  # (q_from, t0): smooth hand-over to the balance pose after a bounce
        stats = {"launches": 0, "hits": 0, "bounce_s": 0.0, "longest_s": 0.0, "catches": 0, "ends": []}
        hits_now, prev_vz, t_rest = 0, None, None
        t_end = now() + total_s
        last_print = 0.0
        print("relay: put the ball on the paddle (or drop it onto it): balance -> center -> bounce", flush=True)
        while now() < t_end:
            qv, dq = self.state_q()
            pad = self.paddle_now(qv, now())
            self.phase = state
            est = self.sense(now(), pad, qv)
            for t, e in self.wrist_new:
                ctrl.measure(t, e)
                wrist_hist.append((t, np.asarray(e, float)))
            wrist_seen = now() - self.last_wrist < 0.15
            if state == "wait":
                if wrist_seen:
                    state, t_state, t_still = "balance", now(), None
                    ctrl.reset(keep_integral=True)
                    stats["catches"] += 1
                    print(f"[{now() - t_end + total_s:6.1f} s] ball on the paddle -> balance", flush=True)
            elif state == "balance":
                if now() - self.last_wrist > 0.5:
                    state, t_state = "wait", now()
                    print(f"[{now() - t_end + total_s:6.1f} s] ball lost -> wait", flush=True)
                else:
                    # hand over a ball RESTING within 3 cm of the center (the policy was trained to launch a resting ball
                    # anywhere within +-4 cm). "Resting" from the RAW wrist positions (spread < 6 mm over 0.5 s): the
                    # filter's velocity is fooled when the ball sticks in the face texture (it expects the tilt to
                    # move it: showed 4.8 cm/s for a ball that did not move at all), and a resting ball is often not
                    # closer than ~2 cm (it settles where the texture holds it)
                    recent_w = [e for t_, e in wrist_hist if self.last_wrist - t_ < 0.5]
                    still = False
                    if len(recent_w) >= 8:
                        E = np.array(recent_w)
                        mean_e = E.mean(0)
                        still = float(np.linalg.norm(mean_e)) < 0.03 and float(np.max(np.linalg.norm(E - mean_e, axis=1))) < 0.006
                    if still and now() - t_state > 1.0:
                        state, t_state = "bounce", now()
                        self.ema.reset(qv)
                        hits_now, prev_vz, t_rest = 0, None, None
                        stats["launches"] += 1
                        print(f"[{now() - t_end + total_s:6.1f} s] ball centered -> BOUNCE (policy)", flush=True)
            if state in ("wait", "balance"):
                delta = ctrl.command(now()) if state == "balance" else ctrl.idle(now())
                st = ctrl.state
                # the face as the joints really hold it (FK of the measured angles + d; level_pose made this ~0 at
                # level: the COMMANDED level pose itself is not level in the model, it pre-compensates the sag)
                tilt_meas = bb.paddle_tilt(self.model.ik, qv)
                if self.relay_log is not None:
                    we = self.wrist_new[-1][1] if self.wrist_new else (np.nan, np.nan)
                    self.relay_log.writerow([f"{now():.4f}", state, f"{we[0]:.4f}", f"{we[1]:.4f}",
                                             *(["", "", "", ""] if st is None else
                                               [f"{st[0][0]:.4f}", f"{st[0][1]:.4f}", f"{st[1][0]:.4f}", f"{st[1][1]:.4f}"]),
                                             f"{ctrl.integ[0]:.4f}", f"{ctrl.integ[1]:.4f}",
                                             f"{np.degrees(delta[0]):.3f}", f"{np.degrees(delta[1]):.3f}",
                                             f"{np.degrees(tilt_meas[0]):.3f}", f"{np.degrees(tilt_meas[1]):.3f}"])
                if now() - last_print > 1.0:
                    last_print = now()
                    if state == "balance" and st is not None:
                        rw = [e for t_, e in wrist_hist if self.last_wrist - t_ < 0.5]
                        raw = (np.mean(rw, 0), np.max(np.linalg.norm(np.array(rw) - np.mean(rw, 0), axis=1))) if rw else None
                        raw_s = "" if raw is None else (f"raw ({100 * raw[0][0]:+5.1f}, {100 * raw[0][1]:+5.1f}) cm "
                                                        f"moving {1000 * raw[1]:3.0f} mm/0.5s, ")
                        print(f"   [{now() - t_end + total_s:6.1f} s] balance: {raw_s}filter ({100 * st[0][0]:+5.1f}, "
                              f"{100 * st[0][1]:+5.1f}) cm {100 * np.linalg.norm(st[1]):4.1f} cm/s, tilt cmd "
                              f"({np.degrees(delta[0]):+4.1f}, {np.degrees(delta[1]):+4.1f}) real "
                              f"({np.degrees(tilt_meas[0]):+4.1f}, {np.degrees(tilt_meas[1]):+4.1f}) deg | wrist "
                              f"{100 * self.wr.n_found / max(self.wr.n_msgs, 1):.0f}% found", flush=True)
                    elif state == "wait":
                        print(f"   [{now() - t_end + total_s:6.1f} s] waiting for a ball on the paddle (wrist camera)",
                              flush=True)
                dqt = np.linalg.solve(Jp, delta)
                q_cmd = q_level.copy()
                q_cmd[J4] += dqt[0]
                q_cmd[J6] += dqt[1]
                if blend is not None:
                    u = min(1.0, (now() - blend[1]) / 0.4)
                    q_cmd = blend[0] + (q_cmd - blend[0]) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
                    if u >= 1.0:
                        blend = None
                self.arm.command(q_cmd - self.d)
            else:  # bounce
                end = None
                if est is None or now() - self.last_meas > 0.3:
                    end = "ball lost (cameras)"
                else:
                    p, v = est
                    rel = p - pad.center
                    if rel[2] < -0.05:
                        end = "ball below the paddle"
                    elif np.linalg.norm(p[:2] - self.model.paddle(HOME)[0][:2]) > 0.25:
                        end = "ball out of reach"
                    resting = rel[2] < 0.03 and float(np.linalg.norm(v - pad.velocity)) < 0.15
                    t_rest = (t_rest or now()) if resting else None
                    if t_rest is not None and now() - t_rest > 1.0:
                        end = "ball at rest on the face"
                if end is None:
                    obs = np.concatenate([qv - HOME, dq, p, v, self.ema.last_raw]).astype(np.float32)
                    target = self.ema(self.policy(obs))
                    if prev_vz is not None and prev_vz < -0.3 and v[2] > 0.3 and rel[2] < 0.06:
                        hits_now += 1
                    prev_vz = v[2]
                    if shadow:  # the arm keeps balancing
                        delta = ctrl.command(now())
                        dqt = np.linalg.solve(Jp, delta)
                        q_cmd = q_level.copy()
                        q_cmd[J4] += dqt[0]
                        q_cmd[J6] += dqt[1]
                        self.arm.command(q_cmd - self.d)
                    else:
                        self.arm.command(target - self.d)
                    if self.log is not None:
                        self.log.writerow([f"{now():.4f}", int(shadow), *np.round(qv, 4), *np.round(target, 4),
                                           *np.round(p, 4), *np.round(v, 3), *np.round(self.policy(obs), 3)])
                else:
                    dur = now() - t_state
                    stats["hits"] += hits_now
                    stats["bounce_s"] += dur
                    stats["longest_s"] = max(stats["longest_s"], dur)
                    stats["ends"].append(end)
                    print(f"[{now() - t_end + total_s:6.1f} s] bounce over after {dur:.1f} s, {hits_now} hits: {end}",
                          flush=True)
                    blend = (self.arm._target + self.d, now())
                    ctrl.reset(keep_integral=True)
                    state, t_state, t_still = ("balance" if wrist_seen else "wait"), now(), None
            self.arm.tick()
        if state == "bounce":
            dur = now() - t_state
            stats["hits"] += hits_now
            stats["bounce_s"] += dur
            stats["longest_s"] = max(stats["longest_s"], dur)
            stats["ends"].append("time")
        return stats


def run_relay(bouncer: Bouncer, a, sim, shadow: bool) -> dict:
    """Real arm: one relay run. MuJoCo: the ball is put back onto the paddle whenever it is gone (like a person)."""
    if sim is None:
        return bouncer.relay(a.relay_s, shadow)
    total = {"launches": 0, "hits": 0, "bounce_s": 0.0, "longest_s": 0.0, "catches": 0, "ends": []}
    rng = sim.relay_rng
    for k in range(a.episodes):
        bouncer.level_pose()
        drop = a.start == "drop" or (a.start == "mix" and rng.random() < 0.5)
        c = sim.d.xpos[sim.pid].copy()
        h = rng.uniform(*a.drop_height) if drop else 0.002
        pos = c + np.r_[rng.uniform(-0.04, 0.04, 2), spec.BOUNCE.BALL_RADIUS + h]
        sim.d.qpos[sim.bq:sim.bq + 7] = [*pos, 1, 0, 0, 0]
        sim.d.qvel[sim.bv:sim.bv + 6] = 0.0
        print(f"\n--- ball {k + 1}: {'dropped from %.0f cm' % (100 * h) if drop else 'put on the paddle'}", flush=True)
        st = bouncer.relay(a.max_s, shadow, sim)
        for key in ("launches", "hits", "bounce_s", "catches"):
            total[key] += st[key]
        total["longest_s"] = max(total["longest_s"], st["longest_s"])
        total["ends"] += st["ends"]
        sim.park_ball()
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mujoco", "real"], default="mujoco")
    ap.add_argument("--policy", type=Path, required=True, help=".npz (tools/onnx_to_npz.py) or .onnx with a .npz next to it")
    ap.add_argument("--mode", choices=["run", "shadow", "relay", "relay-shadow"], default="run",
                    help="shadow: the policy runs on the real ball but the arm holds home (check the actions first); "
                         "relay: wrist-camera balance catches and centers the ball, then the policy bounces it, and "
                         "balance takes over again when it comes back to rest (relay-shadow: policy computes only)")
    ap.add_argument("--relay-s", type=float, default=120.0, help="relay: how long to run")
    ap.add_argument("--wrist-udp-port", type=int, default=9873)
    ap.add_argument("--no-wrist", action="store_true", help="do not use the wrist camera")
    ap.add_argument("--episodes", type=int, default=5, help="balls (mujoco: drops; real: one per ball you put in)")
    ap.add_argument("--max-s", type=float, default=30.0, help="max seconds per ball")
    ap.add_argument("--wait-s", type=float, default=60.0, help="real: how long to wait for a ball")
    ap.add_argument("--max-joint-speed", type=float, default=V.MAX_TARGET_RATE, help="target rate cap (= training)")
    ap.add_argument("--friction-ff", type=float, default=0.7)
    ap.add_argument("--servo", choices=["train", "spline"], default="train",
                    help="train (default): exactly what Isaac Lab trained with -- each 50 Hz target is a step, rate-"
                         "limited to --max-joint-speed, velocity target 0 (the kd term brakes). spline: smooth playback "
                         "with velocity feed-forward (smoother, but NOT the dynamics the policy learned)")
    ap.add_argument("--spline-delay-ms", type=float, default=25.0)
    ap.add_argument("--cams", choices=["calib", "tracker"], default="calib",
                    help="calib (default, 2026-12-06 setup): tools/ball_stream.py sends the ball in the base frame "
                         "(extrinsics from real/calibrate_cams.py), the joint leveling offset comes from "
                         f"{CAL_FILE.relative_to(ROOT)}; nothing is calibrated here. tracker: the old D435i tracker "
                         "(camera gravity frame, paddle seen by the camera, 9-point calibration here)")
    ap.add_argument("--recalibrate", action="store_true", help="tracker: measure camera -> base and leveling again")
    ap.add_argument("--level-file", type=Path, default=ROOT / "logs" / "balance" / "level_correction.json")
    ap.add_argument("--ekf-restitution", type=float, default=0.82)
    ap.add_argument("--ekf-gravity", type=float, default=None,
                    help="the ball's free-fall acceleration in the filter (default: real 9.59 = measured ping-pong ball "
                         "in air; mujoco: = --sim-ball-geff)")
    ap.add_argument("--meas-sigma-mm", type=float, default=4.0)
    ap.add_argument("--ray-sigma-mm", type=float, default=20.0, help="stereo error along the camera ray")
    ap.add_argument("--learn-scale", action="store_true",
                    help="(again) learn the stereo distance factor with the ball lying on the paddle")
    ap.add_argument("--udp-port", type=int, default=9870)
    ap.add_argument("--zero-tol", type=float, default=0.15)
    ap.add_argument("--yes", action="store_true", help="mujoco only: no confirmations")
    g = ap.add_argument_group("mujoco")
    g.add_argument("--start", choices=["drop", "launch", "mix"], default="mix",
                   help="drop: from --drop-height; launch: ball put on the paddle; mix: 3:1")
    g.add_argument("--drop-height", type=float, nargs=2, default=(0.15, 0.40))
    g.add_argument("--sim-latency-ms", type=float, default=15.0)
    g.add_argument("--sim-cmd-delay-ms", type=float, default=5.0)
    g.add_argument("--sim-ball-noise-mm", type=float, default=3.0)
    g.add_argument("--sim-camera-yaw-deg", type=float, default=-149.0)
    g.add_argument("--sim-zero-error-deg", type=float, default=3.0)
    g.add_argument("--sim-joint-friction", type=float, default=0.3)
    g.add_argument("--sim-imu-error-deg", type=float, default=0.0)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--viewer", action="store_true")
    g.add_argument("--sim-truth-ball", action="store_true", help="debug: give the policy the true ball state")
    g.add_argument("--sim-err-log", type=Path, default=None, help="debug: save estimate-vs-truth errors (.npy)")
    g.add_argument("--sim-mount-phantom", action="store_true",
                   help="the simulated tracker also reports a static spot on the mount as the ball (as on the real setup)")
    g.add_argument("--no-blacklist", action="store_true", help="test: do not learn / reject static spots")
    g.add_argument("--sim-ball-damping", type=float, default=90.0,
                   help="ball contact damping: 25 -> restitution 0.89, 90 -> 0.81, 140 -> 0.75, 200 -> 0.68")
    g.add_argument("--sim-drop", type=float, default=0.02, help="fraction of camera frames without a detection")
    g.add_argument("--sim-stereo-scale", type=float, default=1.0, help="stereo distance error of the simulated D435i")
    g.add_argument("--sim-ray-noise-mm", type=float, default=0.0, help="simulated stereo noise along the camera ray")
    g.add_argument("--sim-gravity-tilt-deg", type=float, nargs=2, default=(0.0, 0.0), metavar=("TX", "TY"),
                   help="gravity leans this much toward +x / +y in the robot base frame (a tilted base / table)")
    g.add_argument("--sim-ball-geff", type=float, default=9.81,
                   help="the ball's free-fall acceleration (real ping-pong ball: 9.59, buoyancy + added mass)")
    g.add_argument("--sim-level-error-deg", type=float, default=0.0,
                   help="--cams calib: the stored joint leveling offset is wrong by this much (joint 4)")
    g.add_argument("--sim-cam-pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="simulated D435i position in the base frame (default 0.2 -0.6 0.9 = the old layout, looking "
                        "down; the 2026-12-06 layout: 0.466 -0.565 0.488, level, from the side)")
    a = ap.parse_args()
    if a.ekf_gravity is None:
        a.ekf_gravity = 9.59 if a.backend == "real" else a.sim_ball_geff

    pol_path = a.policy if a.policy.suffix == ".npz" else a.policy.with_suffix(".npz")
    if not pol_path.exists():
        raise SystemExit(f"{pol_path} missing: run tools/onnx_to_npz.py {a.policy} in the Isaac Lab python first")
    policy = NumpyMLPPolicy(pol_path)

    def ask(prompt: str) -> bool:
        if a.backend == "mujoco" and a.yes:
            return True
        try:
            return input(f"{prompt} [type yes] ").strip().lower() == "yes"
        except EOFError:
            return False

    sim = None
    if a.backend == "mujoco":
        a.max_joint_speed = a.max_joint_speed
        a.sim_phantom, a.sim_wrist_latency_ms, a.sim_wrist_flip_x = False, 60.0, False
        sim = bb.SimRig(a)
        sim.ball_view = 0.6
        if a.sim_mount_phantom:
            sim.mount_phantom = (-0.13, 0.0, 0.03)
        sim.stereo_scale, sim.ray_noise = a.sim_stereo_scale, a.sim_ray_noise_mm / 1000.0
        if a.sim_cam_pos is not None:
            sim.cam_pos = np.array(a.sim_cam_pos, float)
        sim.base_frame_msgs = a.cams == "calib"  # like tools/ball_stream.py: the ball in the base frame, no paddle
        tx, ty = np.radians(a.sim_gravity_tilt_deg)
        gdir = np.array([np.tan(tx), np.tan(ty), -1.0])
        sim.m.opt.gravity[:] = 9.81 * gdir / np.linalg.norm(gdir)
        bid = sim.m.body("ball").id
        # buoyancy + added mass: the ball falls at sim_ball_geff (constant force against gravity on the ball only)
        sim.d.xfrc_applied[bid, :3] = -float(sim.m.body_mass[bid]) * (9.81 - a.sim_ball_geff) * gdir / np.linalg.norm(gdir)
        sim.drop_prob = a.sim_drop
        sim.fric_scale = a.friction_ff
        arm, src, now_fn = sim, sim, (lambda: sim.d.time)
    else:
        from drivers import RealRebotDriver

        arm = RealRebotDriver(hw_yaml=str(bb.ARM_ONLY_YAML), max_joint_speed=a.max_joint_speed)
        arm.fric_scale = a.friction_ff
        src, now_fn = bb.VisionUDP(a.udp_port), time.time
    model = Model()
    log_path = ROOT / "logs" / "bounce" / f"bounce_{a.backend}_{a.mode}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flog = open(log_path, "w", newline="")
    log = csv.writer(flog)
    log.writerow(["t", "shadow", *[f"q{i}" for i in range(1, 7)], *[f"target{i}" for i in range(1, 7)],
                  "bx", "by", "bz", "bvx", "bvy", "bvz", *[f"raw{i}" for i in range(1, 7)]])
    arm.start()
    try:
        _, q0, _ = arm.state()
        if a.backend == "real" and np.any(np.abs(q0) > a.zero_tol):
            print(f"REFUSING: the arm is not at the zero pose (|q| > {a.zero_tol} rad). Put it back and run again.")
            return
        if not ask("move slowly (0.3 rad/s) to the bounce home pose? Keep a hand on the emergency stop."):
            return
        arm.ramp_to(HOME, max_vel=0.3)
        # calibration moves: smooth playback; the bounce itself: --servo
        bb.apply_servo(arm, False, spec.MIT_KD, smooth=True)
        # ---- calibration (camera -> base, leveling)
        bias = np.zeros(2)
        if a.level_file.exists() and a.backend == "real":
            bias = np.radians(np.asarray(json.loads(a.level_file.read_text())["bias_deg"], float))
        if a.cams == "calib":
            # the ball arrives in the base frame (tools/ball_stream.py, extrinsics from real/calibrate_cams.py, made
            # with FK(q + d)): no camera transform. d = the joint leveling offset measured earlier (joint space: still
            # valid as long as the motors were not re-zeroed); in MuJoCo the true zero error (+ --sim-level-error-deg)
            if sim is not None:
                d_deg = np.degrees(sim.q_off)
                d_deg[J4] += a.sim_level_error_deg
            elif CAL_FILE.exists():
                d_deg = np.array(json.loads(CAL_FILE.read_text())["level_offset_deg"], float)
            else:
                d_deg = np.zeros(6)
                print(f"！{CAL_FILE.name} 不存在：没有关节调平偏移（按 0 处理）")
            cal = {"yaw_deg": 0.0, "t": [0.0, 0.0, 0.0], "level_offset_deg": [float(x) for x in d_deg],
                   "stereo_scale": 1.0, "rms_mm": 0.0, "when": "cams_to_base"}
            print(f"camera: ball in the base frame (tools/ball_stream.py); joint leveling offset "
                  f"{np.round(d_deg, 2).tolist()} deg", flush=True)
        elif a.backend == "real" and CAL_FILE.exists() and not a.recalibrate:
            cal = json.loads(CAL_FILE.read_text())
            print(f"camera -> base from {CAL_FILE.name} ({cal['when']}, RMS {cal['rms_mm']:.1f} mm); "
                  "--recalibrate if the camera or the paddle moved")

        else:
            if not ask("calibration: the paddle moves to 9 points around home (a few cm, face level), NO ball."):
                return
            if sim is not None:
                sim.park_ball()
            else:  # the paddle is empty now: the tracker learns its static round spots (screw holes) as "not a ball"
                bb.tell_tracker({"cmd": "learn_empty", "on": True})
            try:
                cal = calibrate(arm, src, now_fn, model, bias)
            finally:
                if sim is None:
                    bb.tell_tracker({"cmd": "learn_empty", "on": False})
            if cal["rms_mm"] > 15:
                print("calibration RMS > 15 mm: check that the tracker sees the paddle well; not using it")
                return
            if a.backend == "real":
                CAL_FILE.write_text(json.dumps(cal, indent=1))
        bb.apply_servo(arm, a.servo == "spline", spec.MIT_KD, smooth=a.servo == "spline")
        arm._player.delay = a.spline_delay_ms / 1000.0
        bouncer = Bouncer(arm, src, now_fn, policy, model, cal, a, log)
        relay = a.mode.startswith("relay")
        if relay:
            flog_relay = open(log_path.with_name(log_path.stem + "_relay.csv"), "w", newline="")
            bouncer.relay_log = csv.writer(flog_relay)
            bouncer.relay_log.writerow(["t", "state", "wrist_ex", "wrist_ey", "kf_ex", "kf_ey", "kf_vx", "kf_vy",
                                        "integ_x", "integ_y", "tilt_x_deg", "tilt_y_deg", "real_tilt_x_deg", "real_tilt_y_deg"])
        if relay or not a.no_wrist:
            if sim is not None:
                bouncer.wr = bb.WristPrimary(sim, None, ref_px=bb.SimRig.SIM_REF)
            elif not a.no_wrist:
                bouncer.wr = bb.WristPrimary(bb.VisionUDP(a.wrist_udp_port), ROOT / "logs" / "camera" / "wrist_face.json")
        if relay and bouncer.wr is None:
            raise SystemExit("relay mode needs the wrist camera")
        flog_raw = open(log_path.with_name(log_path.stem + "_meas.csv"), "w", newline="")
        bouncer.raw_log = csv.writer(flog_raw)
        bouncer.raw_log.writerow(["t_meas", "t_now", "phase", "x", "y", "z", "what"])
        print("paddle must be EMPTY for 3 s: learning static spots that look like a ball ...", flush=True)
        if sim is not None:
            sim.park_ball()
        else:
            bb.tell_tracker({"cmd": "learn_empty", "on": True})
        try:
            bouncer.learn_static(3.0)
        finally:
            if sim is None:
                bb.tell_tracker({"cmd": "learn_empty", "on": False})
        if "stereo_scale" not in cal or a.learn_scale:
            if sim is not None:
                bouncer.on_level = lambda: sim.place_ball(np.array([0.01, -0.01]))
                ok_scale = True
            else:
                ok_scale = ask("stereo factor: put the ball ON the paddle (near the middle) and keep your hand away")
            if ok_scale:
                print("learning the stereo distance factor ...", flush=True)
                if bouncer.learn_scale(8.0):
                    cal["stereo_scale"] = bouncer.lam
                    if a.backend == "real":
                        CAL_FILE.write_text(json.dumps(cal, indent=1))
                if sim is None:
                    print("  >>> TAKE THE BALL OFF THE PADDLE NOW", flush=True)
            if sim is not None:
                sim.park_ball()
        shadow = a.mode in ("shadow", "relay-shadow")
        if a.backend == "real":
            what = "SHADOW mode: the arm stays at home, the policy only computes" if shadow else \
                "the arm will BOUNCE the ball (fast moves within the training window)"
            if not ask(f"{what}. Ready?"):
                return
        rng = np.random.default_rng(a.seed)
        results = []
        if relay:
            if sim is not None:  # MuJoCo: ball put on (or dropped onto) the leveled paddle at random spots, again and again
                sim.relay_rng = rng
            st = run_relay(bouncer, a, sim, shadow)
            print(f"\nrelay: {st['catches']} catches, {st['launches']} launches, {st['hits']} hits, "
                  f"{st['bounce_s']:.1f} s bouncing (longest {st['longest_s']:.1f} s); ends: "
                  f"{dict((e, st['ends'].count(e)) for e in set(st['ends']))}")
            return
        for ep in range(a.episodes):
            if sim is not None:
                launch = a.start == "launch" or (a.start == "mix" and rng.random() < 0.25)
                c = sim.d.xpos[sim.pid].copy()
                h = rng.uniform(0.03, 0.05) if launch else rng.uniform(*a.drop_height)
                p = c + np.r_[rng.uniform(-0.03, 0.03, 2), spec.BOUNCE.BALL_RADIUS + h]
                sim.d.qpos[sim.bq:sim.bq + 7] = [*p, 1, 0, 0, 0]
                sim.d.qvel[sim.bv:sim.bv + 6] = 0.0
                print(f"\nball {ep + 1}: {'put on the paddle' if launch else f'dropped from {100 * h:.0f} cm'}", flush=True)
            else:
                print(f"\nball {ep + 1}: hold the ball 15-30 cm above the paddle center and let it go"
                      " (or put it on the paddle)", flush=True)
            r = bouncer.episode(a.max_s, shadow, a.wait_s if sim is None else 3.0, sim)
            if r is None:
                if sim is not None:
                    print("  the ball was never in play (not seen steadily over the face)")
                    sim.park_ball()
                    continue
                print("  no ball seen: stopping")
                break
            results.append(r)
            print(f"  {r['seconds']:.1f} s, {r['hits']} hits, apex {100 * r['apex_mean']:.1f} +- "
                  f"{100 * r['apex_std']:.1f} cm -> {r['reason']}", flush=True)
            if sim is not None:
                sim.park_ball()
        if results:
            T = np.array([r["seconds"] for r in results])
            H = np.array([r["hits"] for r in results])
            print(f"\n{len(results)} balls: {np.mean(T >= a.max_s - 0.05):.0%} lasted {a.max_s:.0f} s, "
                  f"mean {T.mean():.1f} s, {H.mean():.1f} hits per ball")
    except KeyboardInterrupt:
        print("\nCtrl+C")
    finally:
        if sim is not None and a.sim_err_log is not None and "bouncer" in locals() and bouncer.log_err:
            np.save(a.sim_err_log, np.array(bouncer.log_err))
        flog.close()
        if "flog_raw" in locals():
            flog_raw.close()
        if "flog_relay" in locals():
            flog_relay.close()
        print("log:", log_path)
        if a.backend == "real":
            try:
                arm.ramp_to(HOME, max_vel=0.3)
            except Exception:  # noqa: BLE001
                pass
        arm.shutdown()


if __name__ == "__main__":
    main()
