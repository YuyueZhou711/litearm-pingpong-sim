#!/usr/bin/env python3
"""Stage 2 & 3 — LiteArm SE 7-DOF bounce deployment (shadow mode & live closed-loop) on MuJoCo or real robot.

Runs the exact 50 Hz NumPy policy interface trained in Isaac Lab Newton:
  obs (27) = [q_believed - ready (7), dq (7), ball_pos - READY_CENTER (3), ball_vel (3), last_clipped_action (7)]
  act (7)  -> clip(-1, 1) -> EMA(alpha=0.3) in [ready - 0.065, ready + 0.065] -> slew limit -> driver

Safety:
  - Always test `--backend mujoco` first.
  - On `--backend real`, run `--mode shadow` first (arm stays frozen at ready while policy & EKF run).
  - Level the empty face and check the camera background before accepting a ball.
  - Default real speed cap is 0.75 rad/s (training ceiling 1.0 rad/s).
  - End the run for this ball on >300 ms without a measurement, drop or drift >25 cm
    (a mid-flight track reset re-initializes the EKF instead of aborting, matching rebot-b601-pingpong).
  - Ctrl+C / SIGTERM / error smoothly parks the arm back to its safe start pose before disabling motors.

Usage:
    # Dry-run 5 balls in MuJoCo through the exact real deployment code:
    python real/litearm_deploy_bounce.py --backend mujoco --episodes 5 --yes

    # Real robot shadow mode (with tools/ball_stream.py running on UDP 9870):
    python real/litearm_deploy_bounce.py --backend real --mode shadow

    # Real robot live bouncing (conservative 0.75 rad/s cap):
    python real/litearm_deploy_bounce.py --backend real --mode live --max-speed 0.75 --episodes 3
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import socket
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT / "source"))

from litearm_driver import (  # noqa: E402
    DEFAULT_DEPLOY_SPEED,
    LEVEL_TOLERANCE_DEG,
    level_ready,
    tilt_deg,
    MAX_DEPLOY_SPEED,
    LiteArmMujocoDriver,
    RealLiteArmDriver,
    load_level_offset,
    load_model_pose,
)
from litegrip_hold import check_grip
from rebot_lab import litearm as arm_cfg, spec  # noqa: E402
from rebot_lab.policy_io import EmaJointTargets, NumpyMLPPolicy  # noqa: E402


def _load_ekf_module():
    """Load pure-NumPy ekf.py directly without importing perception/__init__.py (which requires cv2)."""
    path = ROOT / "source" / "rebot_lab" / "perception" / "ekf.py"
    mod_spec = importlib.util.spec_from_file_location("_litearm_ball_ekf", path)
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_spec.name] = mod
    mod_spec.loader.exec_module(mod)
    return mod


_ekf_mod = _load_ekf_module()
BallEKF, Paddle = _ekf_mod.BallEKF, _ekf_mod.Paddle

DEFAULT_POLICY = ROOT / "deploy" / "policies" / "litearm_bounce_penhold139g_rx180_v3_7750.npz"
CALIB_FILE = ROOT / "logs" / "litearm" / "real_calib.json"
LOG_DIR = ROOT / "logs" / "litearm" / "deploy"
BALL = spec.BOUNCE
MAX_MEAS_AGE = 0.150  # reject UDP packets older than 150 ms (matches rebot-b601-pingpong)
MAX_TRACK_GAP = 0.150  # EKF reset gap > 150 ms (matches BallEKF lost_s)
BALL_LOST_TIMEOUT = 0.300  # end episode after 300 ms without a measurement
MAX_CAND_DISAMBIG_GAP = 0.060  # only disambiguate multi-candidate frames across short gaps
MAX_ACQUIRE_GAP = 0.025  # at 90 Hz, tolerate one missing frame
DROP_STALE_S = 0.040
OUT_OF_REACH_M = 0.25
BELOW_PADDLE_M = -0.05
WAIT_TILT_HARD_DEG = 0.50  # immediate wait abort on a real bump/slip
WAIT_TILT_LIMIT_TICKS = 10  # 0.20 s consecutive > LEVEL_TOLERANCE_DEG at 50 Hz
CAMERA_COMMAND = ("127.0.0.1", 9871)
DEFAULT_MEAS_SIGMA_MM = 4.0
DEFAULT_RAY_SIGMA_MM = 20.0
DEFAULT_DROP_VXY_MAX = 0.60
MEAS_COV = np.eye(3) * (DEFAULT_MEAS_SIGMA_MM / 1000.0) ** 2


class UdpBallSource:
    """Non-blocking UDP receiver for tools/ball_stream.py (JSON lines with timestamped base-frame 3D ball)."""

    def __init__(self, port: int = 9870):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))
        self.sock.setblocking(False)

    def poll(self):
        out = []
        while True:
            try:
                raw, _ = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            try:
                msg = json.loads(raw.decode("utf-8"))
                if "cands" in msg and isinstance(msg["cands"], list) and 2 <= len(msg["cands"]) <= 6:
                    t_meas = float(msg["t"])
                    if not np.isfinite(t_meas):
                        continue
                    cands = []
                    for c in msg["cands"]:
                        p = np.asarray(c.get("ball_base"), dtype=float)
                        if p.shape != (3,) or not np.isfinite(p).all():
                            cands = []
                            break
                        r = None
                        if "ray" in c:
                            r = np.asarray(c["ray"], dtype=float)
                            if r.shape != (3,) or not 0.99 <= np.linalg.norm(r) <= 1.01:
                                cands = []
                                break
                        cands.append((p, r))
                    if cands:
                        out.append((t_meas, None, None, int(msg.get("n", -1)), cands))
                    continue
                pos = msg.get("ball_base") or msg.get("p") or msg.get("pos") or msg.get("ball")
                if pos is None or len(pos) != 3:
                    continue
                t_meas = float(msg["t"])
                point = np.asarray(pos, dtype=float)
                if point.shape != (3,) or not np.isfinite(point).all() or not np.isfinite(t_meas):
                    continue
                ray = None
                if "ray" in msg:
                    ray = np.asarray(msg["ray"], dtype=float)
                    if ray.shape != (3,) or not 0.99 <= np.linalg.norm(ray) <= 1.01:
                        continue
                out.append((t_meas, point, ray, int(msg.get("n", -1)), None))
            except (ValueError, KeyError, AttributeError, TypeError, OverflowError):
                continue
        return out

    def show_phase(self, phase: str, episode: int, total: int) -> None:
        """Advisory status for the camera window. A missing update must not delay control."""
        msg = {"cmd": "bounce_phase", "phase": phase, "ep": episode, "total": total, "sent": time.monotonic()}
        try:
            self.sock.sendto(json.dumps(msg).encode(), CAMERA_COMMAND)
        except OSError:
            pass  # the window defaults to NO DROP when updates expire

    def close(self) -> None:
        self.sock.close()


class PaddleHistory:
    """Interpolated paddle pose & midpoint velocity history for latency-compensated BallEKF updates."""

    def __init__(self, pose: arm_cfg.LiteArmPose, level_offset: np.ndarray, maxlen: int = 64):
        self.pose = pose
        self.level_offset = level_offset
        self.buf: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=maxlen)

    def push(self, t: float, q: np.ndarray) -> Paddle:
        c, R = self.pose.face(q + self.level_offset)
        n = R[:, 2].copy()
        v = np.zeros(3)
        if self.buf:
            t_prev, c_prev, _, _ = self.buf[-1]
            dt = t - t_prev
            if dt > 1e-4:
                v = (c - c_prev) / dt
        self.buf.append((t, c, n, v))
        return Paddle(center=c, normal=n, velocity=v, radius=arm_cfg.FACE_RADIUS)

    def at(self, t_query: float) -> Paddle:
        if not self.buf:
            return Paddle(arm_cfg.READY_CENTER.copy(), np.array([0.0, 0.0, 1.0]), np.zeros(3), arm_cfg.FACE_RADIUS)
        if len(self.buf) == 1 or t_query <= self.buf[0][0]:
            _, c, n, v = self.buf[0]
            return Paddle(c.copy(), n.copy(), v.copy(), arm_cfg.FACE_RADIUS)
        if t_query >= self.buf[-1][0]:
            tq, c, n, v = self.buf[-1]
            return Paddle(c + v * max(0.0, t_query - tq), n.copy(), v.copy(), arm_cfg.FACE_RADIUS)
        H = self.buf
        k = len(H) - 1
        while k > 0 and H[k - 1][0] > t_query:
            k -= 1
        (t0, c0, n0, _), (t1, c1, n1, v1) = H[k - 1], H[k]
        w = (t_query - t0) / max(t1 - t0, 1e-6)
        n = (1.0 - w) * n0 + w * n1
        # A finite difference describes the interval midpoint; interpolate between adjacent midpoints.
        a = k if w > 0.5 else k - 1
        v = v1
        if 1 <= a < len(H) - 1:
            ta, tb, tc = H[a - 1][0], H[a][0], H[a + 1][0]
            u = (2.0 * t_query - ta - tb) / max(tc - ta, 1e-6)
            v = H[a][3] + u * (H[a + 1][3] - H[a][3])
        return Paddle((1.0 - w) * c0 + w * c1, n / max(np.linalg.norm(n), 1e-9), v, arm_cfg.FACE_RADIUS)


def _cluster_static(points: list[np.ndarray], radius: float = 0.02, min_count: int = 5) -> list[np.ndarray]:
    """Greedy clustering matching rebot-b601-pingpong learn_static()."""
    pts = list(points)
    out: list[np.ndarray] = []
    while pts:
        c0 = pts[0]
        near = [x for x in pts if np.linalg.norm(x - c0) < radius]
        pts = [x for x in pts if np.linalg.norm(x - c0) >= radius]
        if len(near) >= min_count:
            out.append(np.mean(near, axis=0))
    return out


def static_min_count(seconds: float, fps: float = 90.0, min_fraction: float = 0.30) -> int:
    """Require a spot to persist across >=30% of the empty-paddle sample window (prevents poisoning apex with a brief ball/hand)."""
    return max(10, int(round(seconds * fps * min_fraction)))


def check_wait_tilt(tilt: float, bad_ticks: int) -> tuple[int, bool]:
    """Allow brief single-tick noise above LEVEL_TOLERANCE_DEG during WAIT."""
    if tilt > WAIT_TILT_HARD_DEG:
        return bad_ticks + 1, True
    if tilt > LEVEL_TOLERANCE_DEG:
        bad_ticks += 1
        return bad_ticks, bad_ticks >= WAIT_TILT_LIMIT_TICKS
    return 0, False


class BounceTrack:
    """One continuous trajectory. A replacement track cannot inherit policy control."""

    def __init__(self, ready_at: float, paddle_at, *,
                 meas_sigma_mm: float = DEFAULT_MEAS_SIGMA_MM,
                 ray_sigma_mm: float = DEFAULT_RAY_SIGMA_MM,
                 drop_vxy_max: float | None = DEFAULT_DROP_VXY_MAX,
                 black_pf: list[np.ndarray] | None = None,
                 black_b: list[np.ndarray] | None = None):
        self.ekf = BallEKF(ball_radius=BALL.BALL_RADIUS, restitution=0.83, gravity=9.59,
                           lost_s=MAX_TRACK_GAP, impact_gate_s=0.1, require_overlap=True)
        self.ready_at = ready_at
        self.paddle_at = paddle_at
        self.meas_cov = np.eye(3) * (meas_sigma_mm / 1000.0) ** 2
        self.ray_var = (ray_sigma_mm / 1000.0) ** 2
        self.drop_vxy_max = drop_vxy_max
        self.black_pf = list(black_pf) if black_pf else []
        self.black_b = list(black_b) if black_b else []
        self.last_seen = -np.inf
        self.streak = 0
        self.recent = deque()
        self.rest_samples = deque(maxlen=90)
        self.last_hit = -np.inf
        self.hits = 0
        self.last_rebound = -np.inf
        self.rebounds = 0

    def _is_static(self, p: np.ndarray, pad: Paddle) -> bool:
        if not self.black_pf and not self.black_b:
            return False
        if any(np.linalg.norm(p - x) < 0.03 for x in self.black_b):
            return True
        if self.black_pf:
            # Paddle-frame check approximates rotation around face normal when only Paddle pose is stored.
            rel_z = float((p - pad.center) @ pad.normal)
            rel_xy = float(np.linalg.norm((p - pad.center) - rel_z * pad.normal))
            for x in self.black_pf:
                if abs(rel_z - x[2]) < 0.03 and abs(rel_xy - float(np.hypot(x[0], x[1]))) < 0.03:
                    return True
        return False

    def rest_gate(self, now: float) -> str:
        """Confirm a stationary, centered ball from measured positions, never predicted contact."""
        if not self.rest_samples or not 0 <= now - self.rest_samples[-1][0] <= DROP_STALE_S:
            return "no_rest"
        if self.rest_samples[-1][0] - self.rest_samples[0][0] < 0.60:
            return "settling"
        points = np.array([p for _, p in self.rest_samples])
        middle = len(points) // 2
        drift = np.median(points[middle:], axis=0) - np.median(points[:middle], axis=0)
        if np.linalg.norm(drift) > 0.004 or np.linalg.norm(np.std(points, axis=0)) > 0.008:
            return "rolling"
        return "rest"

    def drop_gate(self, now: float, vz: float, vxy: float = 0.0) -> str:
        """Classify the last four consecutive observations before engaging the policy."""
        if self.streak < 4 or len(self.recent) < 4:
            return "unconfirmed"
        if not 0 <= now - self.ekf.last_meas_t <= DROP_STALE_S:
            return "stale"
        _, start, height, _ = self.recent[-4]
        # A ball being placed on or lifted off the face can also give a long, stable track.
        if height <= 0.080:
            return "too_low"
        if start[2] - self.recent[-1][1][2] <= 0.025:
            return "no_descent"
        if vz >= -0.5:
            return "not_falling"
        if self.drop_vxy_max is not None and vxy > self.drop_vxy_max:
            return "too_fast_xy"
        return "drop"

    def choose_active_candidate(self, now: float, t: float, cands) -> tuple[np.ndarray, np.ndarray | None] | None:
        """Disambiguate multi-candidate frames only while actively tracking a confirmed ball."""
        if (not self.ekf.initialized or not self.recent or t < self.ready_at or t <= self.last_seen
                or not 0 <= now - t <= MAX_MEAS_AGE):
            return None
        gap = t - self.ekf.last_meas_t
        if gap > MAX_CAND_DISAMBIG_GAP:
            return None
        pad = self.paddle_at(t)
        last_p = self.recent[-1][1]
        gate = 0.025 + 4.5 * gap
        hits = []
        for p, ray in cands:
            if self._is_static(p, pad):
                continue
            rel = p - pad.center
            height = float(rel @ pad.normal)
            lateral = float(np.linalg.norm(rel - height * pad.normal))
            if height < BALL.BALL_RADIUS - 0.015 or (height < 0.05 and lateral > pad.radius + BALL.BALL_RADIUS):
                continue
            if float(np.linalg.norm(p - last_p)) <= gate:
                hits.append((p, ray))
        return hits[0] if len(hits) == 1 else None

    def update(self, now: float, t: float, p: np.ndarray, ray: np.ndarray | None, active: bool) -> str:
        """Return the log decision. Only start/reset/accepted have fused a sample."""
        decision = self._fuse(now, t, p, ray, active)
        if active or decision != "accepted" or self.streak == 1:
            self.rest_samples.clear()
        if not active and decision in ("start", "reset", "accepted"):
            _, point, height, lateral = self.recent[-1]
            if abs(height - BALL.BALL_RADIUS) <= 0.008 and lateral <= 0.025:
                self.rest_samples.append((t, point))
                while t - self.rest_samples[0][0] > 0.65:
                    self.rest_samples.popleft()
            else:
                self.rest_samples.clear()
        return decision

    def _fuse(self, now, t, p, ray, active):
        if t < self.ready_at or t <= self.last_seen:
            return "old"
        if not 0 <= now - t <= MAX_MEAS_AGE:
            return "stale" if now >= t else "future"
        self.last_seen = t
        pad = self.paddle_at(t)
        if self._is_static(p, pad):
            return "static"
        rel = p - pad.center
        height = float(rel @ pad.normal)
        lateral = np.linalg.norm(rel - height * pad.normal)
        ekf = self.ekf
        gap = t - ekf.last_meas_t if ekf.initialized else np.inf
        if gap > MAX_ACQUIRE_GAP:
            self.streak = 0
        if height < BALL.BALL_RADIUS - 0.015 or (height < 0.05 and lateral > pad.radius + BALL.BALL_RADIUS):
            self.streak = 0
            return "below_or_beside_face"
        cov = self.meas_cov
        if ray is not None and self.ray_var > 0:
            cov = cov + np.outer(ray, ray) * self.ray_var
        if gap > MAX_TRACK_GAP:
            decision = "reset" if ekf.initialized else "start"
            ekf.reset(t, p, cov)
        else:
            # Reject target swaps even while the EKF velocity covariance is large.
            if np.linalg.norm(p - self.recent[-1][1]) > 0.025 + 4.5 * gap:
                self.streak = 0
                return "jump"
            if not ekf.update(t, p, cov, self.paddle_at):
                self.streak = 0
                return "outlier"
            decision = "reset" if ekf.n_since_reset == 1 else "accepted"
        if decision != "accepted":
            self.recent.clear()
            self.streak = 0
        self.streak += 1
        self.recent.append((t, p, height, lateral))
        while t - self.recent[0][0] > 0.080:
            self.recent.popleft()
        if active:
            # Require a measured descent and rebound around a low point over the face.
            # A query() prediction alone can never score a hit.
            low_t, low_p, low_h, low_r = min(self.recent, key=lambda sample: sample[1][2])
            if (low_h <= BALL.BALL_RADIUS + 0.025 and low_r <= pad.radius
                    and p[2] - low_p[2] >= 0.015
                    and any(t0 < low_t and p0[2] - low_p[2] >= 0.015 for t0, p0, _, _ in self.recent)):
                if low_t - self.last_rebound >= 0.15:
                    self.rebounds += 1
                    self.last_rebound = low_t
                if t - self.last_hit >= 0.15 and ekf.x[5] >= BALL.HIT_MIN_UP_SPEED:
                    self.hits += 1
                    self.last_hit = t
        return decision


def check_camera_calibration(path: Path) -> None:
    if not path.is_file():
        raise RuntimeError("Missing LiteArm camera calibration")
    data = json.loads(path.read_text())
    camera = data.get("d435", {})
    if (data.get("face_normal_grasp_tcp") != arm_cfg.TCP_TO_FACE_ROT[:, 2].tolist()
            or data.get("simulation", False) or not camera.get("ir1")
            or not 0 <= camera.get("loo_mm_max", float("inf")) <= 3.0):
        raise RuntimeError("Missing or incompatible Rx180 camera calibration. Run litearm_calibrate_cams.py.")


def policy_bounce_span(policy_path: Path) -> np.ndarray:
    """Resolve the exact 7-DOF action span embedded in .npz metadata, falling back safely for legacy checkpoints."""
    with np.load(policy_path) as z:
        if "bounce_span" in z.files:
            span = np.asarray(z["bounce_span"], dtype=float).reshape(7)
            return span
    legacy_tags = ("rx180_400", "realgains_699", "139g_500", "penhold139g_500", "bounce_79")
    if any(tag in policy_path.name for tag in legacy_tags):
        return np.full(7, arm_cfg.LEGACY_BOUNCE_SPAN, dtype=float)
    return np.broadcast_to(np.asarray(arm_cfg.BOUNCE_SPAN, dtype=float), (7,)).copy()


def run_mujoco_episodes(driver: LiteArmMujocoDriver, actor: NumpyMLPPolicy, pose: arm_cfg.LiteArmPose,
                        episodes: int, max_s: float, max_speed: float, mode: str,
                        sim_noise: bool, rest_start: bool, seed: int,
                        action_scale: float = 1.0, bounce_span: np.ndarray | None = None) -> None:
    rng = np.random.default_rng(seed)
    span = np.broadcast_to(arm_cfg.BOUNCE_SPAN, (7,)) if bounce_span is None else bounce_span
    limits = np.column_stack((pose.ready - span, pose.ready + span))
    ema = EmaJointTargets(limits, BALL.EMA_ALPHA)
    steps = int(round(max_s / spec.CONTROL_DT))
    rate = spec.CONTROL_DT * max_speed

    for ep in range(episodes):
        goal = level_ready(driver, pose, np.zeros(7))
        if rest_start:
            center, rotation = pose.face(driver.state()[1])
            pos = center + rotation @ np.array([*rng.uniform(-0.02, 0.02, 2), BALL.BALL_RADIUS + 0.0005])
            vel = np.zeros(3)
        else:
            pos = arm_cfg.READY_CENTER + np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03),
                                                   BALL.BALL_RADIUS + rng.uniform(0.15, 0.40)])
            vel = np.array([rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), rng.uniform(-0.20, 0.05)])
        driver.reset_ball(pos, vel)
        ema.reset(goal)
        target = goal.copy()
        delay_frames = int(rng.integers(0, 3)) if sim_noise else 0
        hist = deque([np.concatenate((pos, vel))] * (delay_frames + 1), maxlen=delay_frames + 1)

        hits = 0
        peaks: list[float] = []
        rising = False
        prev_vz = float(vel[2])
        reason = "time"
        t0 = driver.state()[0]
        peak_speed = 0.0

        for _ in range(steps):
            t_now, q, dq = driver.state()
            peak_speed = max(peak_speed, float(np.max(np.abs(dq))))
            meas = hist[0].copy()
            if sim_noise:
                meas[:3] += rng.normal(0.0, 0.003, 3)
                meas[3:] += rng.normal(0.0, 0.06, 3)
            obs = np.concatenate((q - pose.ready, dq, meas[:3] - arm_cfg.READY_CENTER,
                                  meas[3:], ema.last_raw)).astype(np.float32)
            raw_act = np.clip(actor(obs) * action_scale, -1.0, 1.0)
            filtered = ema(raw_act)
            target = target + np.clip(filtered - target, -rate, rate)
            driver.command(goal if mode == "shadow" else target)
            driver.tick()

            bpos, bvel = driver.ball_state()
            hist.append(np.concatenate((bpos, bvel)))
            face_c, _ = pose.face(driver.state()[1])
            vz = float(bvel[2])
            if (np.linalg.norm(bpos - face_c) < 0.12 and vz - prev_vz > 0.8 and vz >= BALL.HIT_MIN_UP_SPEED):
                hits += 1
                rising = True
            elif rising and vz <= 0.0:
                peaks.append(float(bpos[2] - arm_cfg.READY_CENTER[2] - BALL.BALL_RADIUS))
                rising = False
            prev_vz = vz

            if bpos[2] < arm_cfg.READY_CENTER[2] - 0.12:
                reason = "ball below paddle"
                break
            if np.linalg.norm(bpos[:2] - arm_cfg.READY_CENTER[:2]) > 0.20:
                reason = "ball out of reach"
                break

        dur = driver.state()[0] - t0
        apex_str = f"{100 * np.mean(peaks):.1f} +- {100 * np.std(peaks):.1f} cm" if peaks else "n/a"
        print(f"[ep {ep + 1}/{episodes}] {dur:4.1f} s, {hits:2d} hits, apex {apex_str}, "
              f"peak_dq={peak_speed:.2f} rad/s -> {reason}")


def learn_empty(driver: RealLiteArmDriver, q_ready_hw: np.ndarray) -> None:
    """Hold Ready until ball_stream has installed the newly measured background."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as cmd:
        cmd.setblocking(False)
        cmd.sendto(b'{"cmd":"learn_empty","on":true}', CAMERA_COMMAND)
        try:
            for _ in range(round(0.8 / spec.CONTROL_DT)):
                driver.command(q_ready_hw)
                driver.tick()
        finally:
            cmd.sendto(b'{"cmd":"learn_empty","on":false,"ack":true}', CAMERA_COMMAND)
        for _ in range(round(2.0 / spec.CONTROL_DT)):
            driver.command(q_ready_hw)
            driver.tick()
            try:
                reply, peer = cmd.recvfrom(128)
            except BlockingIOError:
                continue
            if peer == CAMERA_COMMAND and reply == b"empty_ready":
                return
        raise RuntimeError("未收到空拍面背景确认，停止本次部署。请检查 ball_stream.py 版本和 UDP 9871。")


def learn_static(driver: RealLiteArmDriver, src: UdpBallSource, pose: arm_cfg.LiteArmPose,
                 level_offset: np.ndarray, q_ready_hw: np.ndarray,
                 seconds: float = 3.0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Collect repeated false-positive spots while the paddle is empty and stationary at Ready."""
    if seconds <= 0:
        return [], []
    pts_pf: list[np.ndarray] = []
    pts_b: list[np.ndarray] = []
    src.poll()
    t_end = time.time() + seconds
    while time.time() < t_end:
        driver.command(q_ready_hw)
        driver.tick()
        _, q_hw, _ = driver.state()
        c, R = pose.face(q_hw + level_offset)
        now = time.time()
        for t_m, p_m, _, _, cands in src.poll():
            if cands is not None or p_m is None or not 0 <= now - t_m <= MAX_MEAS_AGE:
                continue
            pts_pf.append(R.T @ (p_m - c))
            pts_b.append(p_m)
    min_count = static_min_count(seconds)
    black_pf = _cluster_static(pts_pf, min_count=min_count)
    black_b = _cluster_static(pts_b, min_count=min_count)
    if black_pf or black_b:
        print(f"已忽略静态误检点（>= {min_count} 帧，拍子系 {len(black_pf)} 个，基座系 {len(black_b)} 个）: "
              f"{[np.round(100 * x, 1).tolist() for x in black_pf]} cm", flush=True)
    else:
        print("未发现静态误检点。", flush=True)
    return black_pf, black_b


def run_real_episodes(driver: RealLiteArmDriver, actor: NumpyMLPPolicy, pose: arm_cfg.LiteArmPose,
                      level_offset: np.ndarray, udp_port: int, episodes: int, max_s: float,
                      max_speed: float, mode: str, rest_start: bool = False, *,
                      meas_sigma_mm: float = DEFAULT_MEAS_SIGMA_MM,
                      ray_sigma_mm: float = DEFAULT_RAY_SIGMA_MM,
                      drop_vxy_max: float | None = DEFAULT_DROP_VXY_MAX,
                      learn_static_s: float = 3.0,
                      action_scale: float = 0.85,
                      bounce_span: np.ndarray | None = None) -> None:
    if rest_start:
        raise RuntimeError("真机静球自启（--rest-start）已暂停锁定：等待补齐可证明无人进入运动范围的安全联锁。")
    src = UdpBallSource(udp_port)
    span = np.broadcast_to(arm_cfg.BOUNCE_SPAN, (7,)) if bounce_span is None else bounce_span
    limits = np.column_stack((pose.ready - span, pose.ready + span))
    ema = EmaJointTargets(limits, BALL.EMA_ALPHA)
    pad_hist = PaddleHistory(pose, level_offset)
    rate = spec.CONTROL_DT * max_speed

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"bounce_{mode}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    raw_path = log_path.with_name("measurements_" + log_path.name)
    try:
        with log_path.open("w", newline="") as f, raw_path.open("w", newline="") as raw:
            measurements = csv.writer(raw)
            measurements.writerow(["ep", "t_control", "t_exposure", "n", "x", "y", "z",
                                   "ray_x", "ray_y", "ray_z", "age_ms", "decision", "streak", "hits", "rebounds"])
            writer = csv.writer(f)
            writer.writerow(["t", "ep", "active", "hits",
                             *[f"q{i}" for i in range(1, 8)],
                             *[f"tgt{i}" for i in range(1, 8)],
                             "bx", "by", "bz", "bvx", "bvy", "bvz",
                             *[f"a{i}" for i in range(1, 8)], "age_ms", "streak", "stop_reason", "drop_gate",
                             "rebounds", "tilt_deg"])

            for ep in range(episodes):
                src.show_phase("preparing", ep + 1, episodes)
                print(f"\n[ep {ep + 1}/{episodes}] ({mode}) 准备中，请勿落球。", flush=True)
                q_ready_hw = level_ready(driver, pose, level_offset)
                learn_empty(driver, q_ready_hw)
                black_pf, black_b = learn_static(driver, src, pose, level_offset, q_ready_hw, learn_static_s)
                # Discard detections made during the ramp and background capture.
                src.poll()
                track = BounceTrack(time.time(), pad_hist.at,
                                    meas_sigma_mm=meas_sigma_mm,
                                    ray_sigma_mm=ray_sigma_mm,
                                    drop_vxy_max=drop_vxy_max,
                                    black_pf=black_pf,
                                    black_b=black_b)
                ekf = track.ekf
                target_model = q_ready_hw + level_offset
                ema.reset(target_model)
                active = False
                peaks: list[float] = []
                rising = False
                ep_t0: float | None = None
                reason = ""
                wait_tilt_bad = 0
                track_resets = 0
                prompt = "仅用外部装置将一球放在拍心，静止后自动启动" if rest_start else "可落一球"
                print(f"[ep {ep + 1}/{episodes}] Ready 已就绪，{prompt}。请保持在运动范围外。", flush=True)
                next_prompt = 0.0

                while True:
                    _, q_hw, dq = driver.state()
                    q_model = q_hw + level_offset
                    pad = pad_hist.push(time.time(), q_hw)
                    tilt = tilt_deg(pad.normal)
                    if not active:
                        wait_tilt_bad, abort_tilt = check_wait_tilt(tilt, wait_tilt_bad)
                        if abort_tilt:
                            raise RuntimeError(
                                f"等待时倾角 {tilt:.3f}° 超差（连续 {wait_tilt_bad} 帧，"
                                f"单帧硬限 {WAIT_TILT_HARD_DEG:.2f}°），取消启动。"
                            )
                    batch = src.poll()
                    t_wall = time.time()
                    prev_hits = track.hits
                    for t_m, p_m, ray, frame, cands in batch:
                        if cands is not None:
                            if not active:
                                continue
                            picked = track.choose_active_candidate(t_wall, t_m, cands)
                            if picked is None:
                                measurements.writerow([ep + 1, f"{t_wall:.6f}", f"{t_m:.6f}", frame, "", "", "",
                                                       "", "", "", round(1000 * (t_wall - t_m), 2), "ambiguous",
                                                       track.streak, track.hits, track.rebounds])
                                continue
                            p_m, ray = picked
                        decision = track.update(t_wall, t_m, p_m, ray, active)
                        measurements.writerow([ep + 1, f"{t_wall:.6f}", f"{t_m:.6f}", frame, *p_m,
                                               *(ray if ray is not None else ("", "", "")),
                                               round(1000 * (t_wall - t_m), 2), decision, track.streak, track.hits,
                                               track.rebounds])
                        if active and decision == "reset":
                            # Match rebot-b601-pingpong: keep flying through brief gaps/resets
                            # and stop only on BALL_LOST_TIMEOUT, below paddle, out of reach, or max_s.
                            track_resets += 1

                    age = t_wall - ekf.last_meas_t if ekf.initialized else np.inf
                    ball_ok = 0 <= age <= BALL_LOST_TIMEOUT
                    bpos = np.zeros(3)
                    bvel = np.zeros(3)
                    raw_act = np.zeros(7)
                    gate = "tracking" if active else "no_track"

                    if ball_ok:
                        bpos, bvel = ekf.query(t_wall, pad_hist.at)
                        if not active:
                            in_box = (bpos[2] >= arm_cfg.READY_CENTER[2] + BELOW_PADDLE_M
                                      and np.linalg.norm(bpos[:2] - arm_cfg.READY_CENTER[:2]) <= OUT_OF_REACH_M)
                            if not in_box:
                                gate = "out_of_reach"
                            elif rest_start:
                                gate = track.rest_gate(t_wall)
                            else:
                                gate = track.drop_gate(t_wall, bvel[2], float(np.hypot(bvel[0], bvel[1])))
                        if gate in ("drop", "rest"):
                            if gate == "rest":
                                bpos = np.median([p for _, p in track.rest_samples], axis=0)
                                bvel = np.zeros(3)
                                ekf.reset(ekf.last_meas_t, bpos, track.meas_cov)
                                # Keep only the last actual observation for the jump and rebound checks.
                                last_observation = track.recent[-1]
                                track.recent.clear()
                                track.recent.append(last_observation)
                            active = True
                            ep_t0 = t_wall
                            src.show_phase("tracking", ep + 1, episodes)
                            print(f"  触发 {gate} {np.round(bpos * 100, 1)} cm，跟踪中，请勿再放球。", flush=True)

                    if active:
                        assert ep_t0 is not None
                        if not ball_ok:
                            reason = reason or "ball lost (camera)"
                        elif bpos[2] < arm_cfg.READY_CENTER[2] + BELOW_PADDLE_M:
                            reason = "ball below paddle"
                        elif np.linalg.norm(bpos[:2] - arm_cfg.READY_CENTER[:2]) > OUT_OF_REACH_M:
                            reason = "ball out of reach"
                        elif max_s > 0 and t_wall - ep_t0 >= max_s:
                            reason = "time"

                    if active and not reason:
                        obs = np.concatenate((q_model - pose.ready, dq, bpos - arm_cfg.READY_CENTER,
                                              bvel, ema.last_raw)).astype(np.float32)
                        raw_act = np.clip(actor(obs) * action_scale, -1.0, 1.0)
                        filtered = ema(raw_act)
                        target_model = target_model + np.clip(filtered - target_model, -rate, rate)
                        q_cmd_hw = q_ready_hw if mode == "shadow" else (target_model - level_offset)
                        driver.command(q_cmd_hw)

                        if track.hits > prev_hits:
                            rising = True
                        elif rising and bvel[2] <= 0.0:
                            peaks.append(float(bpos[2] - arm_cfg.READY_CENTER[2] - BALL.BALL_RADIUS))
                            rising = False
                    elif not active:
                        driver.command(q_ready_hw)
                        if time.monotonic() >= next_prompt:
                            src.show_phase("rest_ready" if rest_start else "ready", ep + 1, episodes)
                            next_prompt = time.monotonic() + 0.1

                    writer.writerow([f"{t_wall:.4f}", ep + 1, int(active and not reason), track.hits,
                                     *np.round(q_hw, 5), *np.round(target_model - level_offset, 5),
                                     *np.round(bpos, 4), *np.round(bvel, 3), *np.round(raw_act, 4),
                                     round(1000 * age, 2) if ekf.initialized else "", track.streak, reason, gate,
                                     track.rebounds, round(tilt, 4)])
                    if reason:
                        break
                    driver.tick()

                dur = (time.time() - ep_t0) if ep_t0 is not None else 0.0
                apex_str = f"{100 * np.mean(peaks):.1f} +- {100 * np.std(peaks):.1f} cm" if peaks else "n/a"
                reset_str = f" ({track_resets} resets)" if track_resets else ""
                print(f"[ep {ep + 1}/{episodes}] {dur:4.1f} s, {track.rebounds} rebounds, "
                      f"{track.hits:2d} hits, apex {apex_str} -> {reason}{reset_str}")
    finally:
        src.show_phase("parking", 0, episodes)
        src.close()
        print("停止落球。即将执行回停流程，请远离机械臂。", flush=True)
        print(f"Telemetry saved to {log_path} and {raw_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["mujoco", "real"], default="mujoco")
    parser.add_argument("--mode", choices=["shadow", "live"], default=None,
                        help="shadow = hold ready pose and log policy without moving; live = closed-loop bounce")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--port", default=None, help="Real LiteArm serial device or tcp://host:port")
    parser.add_argument("--udp-port", type=int, default=9870, help="UDP port for tools/ball_stream.py")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-s", type=float, default=35.0, help="Max duration per ball in seconds (<= 0 = unlimited)")
    parser.add_argument("--max-speed", type=float, default=DEFAULT_DEPLOY_SPEED,
                        help=f"Joint target slew limit rad/s (default {DEFAULT_DEPLOY_SPEED}, max {MAX_DEPLOY_SPEED})")
    parser.add_argument("--action-scale", type=float, default=0.85,
                        help="Scale raw policy action before EMA (default 0.85 reduces lag overshoot; 1.0 = unscaled)")
    parser.add_argument("--calib", type=Path, default=CALIB_FILE)
    parser.add_argument("--no-payload", action="store_true",
                        help="Skip writing combined LiteGrip+paddle RAM payload (0.7163 kg)")
    parser.add_argument("--kp-scale", type=float, default=1.0)
    parser.add_argument("--kd-scale", type=float, default=1.0)
    parser.add_argument("--meas-sigma-mm", type=float, default=DEFAULT_MEAS_SIGMA_MM,
                        help=f"Isotropic measurement sigma in mm (default {DEFAULT_MEAS_SIGMA_MM})")
    parser.add_argument("--ray-sigma-mm", type=float, default=DEFAULT_RAY_SIGMA_MM,
                        help=f"Stereo depth sigma along camera ray in mm (default {DEFAULT_RAY_SIGMA_MM})")
    parser.add_argument("--drop-vxy-max", type=float, default=DEFAULT_DROP_VXY_MAX,
                        help=f"Max horizontal ball speed (m/s) allowed to trigger drop during WAIT (default {DEFAULT_DROP_VXY_MAX})")
    parser.add_argument("--learn-static-s", type=float, default=3.0,
                        help="Seconds to sample empty paddle for static false-positive blacklist (0 disables)")
    parser.add_argument("--sim-noise", action="store_true", help="mujoco: add 3 mm/0.06 m/s noise + 0-40 ms delay")
    parser.add_argument("--rest-start", action="store_true", help="start from a ball resting on the level paddle")
    parser.add_argument("--remote-feed", action="store_true",
                        help="confirm external feeder and no human entry during real rest-start")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation")
    args = parser.parse_args()
    if args.mode is None:
        args.mode = "shadow" if args.backend == "real" else "live"
    if args.backend == "real" and args.rest_start:
        parser.error("真机静球自启（--rest-start）已暂停锁定：等待补齐可证明无人进入运动范围的安全联锁。离线验证请用 --backend mujoco --rest-start。")
    if args.remote_feed and not args.rest_start:
        parser.error("--remote-feed requires --rest-start")

    if not 0 < args.max_speed <= MAX_DEPLOY_SPEED:
        parser.error(f"--max-speed must be in (0, {MAX_DEPLOY_SPEED}] rad/s")
    if not 0 < args.action_scale <= 1.0:
        parser.error("--action-scale must be in (0, 1.0]")
    if args.drop_vxy_max is not None and not 0 < args.drop_vxy_max < np.inf:
        parser.error("--drop-vxy-max must be finite and > 0")
    if args.learn_static_s < 0:
        parser.error("--learn-static-s must be >= 0")

    actor = NumpyMLPPolicy(args.policy)
    bounce_span = policy_bounce_span(args.policy)
    pose, _ = load_model_pose()
    level_offset = np.zeros(7)
    if args.backend == "real":
        if args.policy.name == "litearm_bounce_realgains_699.npz":
            parser.error("The legacy 699 policy uses the Rx90 mount and cannot control this Rx180 setup.")
        check_camera_calibration(ROOT / "logs" / "calib" / "cams_to_base.json")
        level_offset = load_level_offset(args.calib, pose.ready)
        print("LiteGrip:", check_grip())
    max_s_str = "unlimited" if args.max_s <= 0 else f"{args.max_s:.0f}s"
    print(f"Policy: {args.policy.name} | backend={args.backend} | mode={args.mode} | "
          f"max_speed={args.max_speed} rad/s | action_scale={args.action_scale:.2f} | max_s={max_s_str} | "
          f"span={np.round(bounce_span, 3).tolist()}")
    if np.any(level_offset != 0):
        print(f"Loaded leveling offset (deg): {np.round(np.degrees(level_offset), 2)}")

    if args.backend == "real" and not args.yes:
        ans = input(f"Type 'yes' to enable real LiteArm ({args.mode} mode, max_speed={args.max_speed} rad/s): ").strip().lower()
        if ans != "yes":
            print("Aborted.")
            return

    if args.backend == "real":
        driver = RealLiteArmDriver(
            motion_check=check_grip,
            port=args.port,
            max_joint_speed=args.max_speed,
            kp_scale=args.kp_scale,
            kd_scale=args.kd_scale,
            set_paddle_payload=not args.no_payload,
        )
        with driver:
            run_real_episodes(driver, actor, pose, level_offset, args.udp_port,
                              args.episodes, args.max_s, args.max_speed, args.mode, args.rest_start,
                              meas_sigma_mm=args.meas_sigma_mm,
                              ray_sigma_mm=args.ray_sigma_mm,
                              drop_vxy_max=args.drop_vxy_max,
                              learn_static_s=args.learn_static_s,
                              action_scale=args.action_scale,
                              bounce_span=bounce_span)
    else:
        driver = LiteArmMujocoDriver(with_ball=True, max_joint_speed=args.max_speed, realtime=args.realtime)
        with driver:
            run_mujoco_episodes(driver, actor, pose, args.episodes, args.max_s, args.max_speed,
                                args.mode, args.sim_noise, args.rest_start, args.seed,
                                action_scale=args.action_scale,
                                bounce_span=bounce_span)


if __name__ == "__main__":
    main()
