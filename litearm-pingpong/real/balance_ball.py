#!/usr/bin/env python3
"""Ball-on-plate: put the ball ANYWHERE on the paddle, the arm tilts the paddle (joint4 / joint6) to bring it to the
center and keep it there. Control law and filter: source/rebot_lab/balance.py. Vision: tools/d435_ball_tracker.py
(ball + paddle, published over UDP).

    # 1) MuJoCo test (no hardware): arm + paddle + ball, simulated camera (90 fps, 25 ms latency, noise), unknown
    #    camera yaw and a 5 deg joint zero error -- the same calibration and controller as on the real arm
    python real/balance_ball.py --backend mujoco --episodes 10 [--viewer]

    # 2) real arm: terminal A = camera (keep it running), terminal B = controller (system python: motor SDK)
    python tools/d435_ball_tracker.py --udp 127.0.0.1:9870
    python real/balance_ball.py --backend real

Real-arm sequence (you confirm every motion by typing yes; Ctrl+C at any time = slow move back to zero + disable):
  1. the arm must start at the zero pose; it moves slowly (0.3 rad/s) to the catch pose
  2. calibration WITHOUT the ball: the camera measures the paddle tilt, joint4 and joint6 each move 0.05 rad (3 deg)
     and back -> the map joint -> tilt; the paddle is then leveled with the camera's gravity (IMU) frame
  3. put the ball on the paddle, anywhere: it is brought to the center and held there. Take it off / it falls:
     the paddle goes level and waits for the ball again.
Safety: only joint4 and joint6 move during balancing, at most --max-tilt deg from level; motor 7 is never touched
(arm-only SDK config); no ball for 0.4 s -> level.
"""

from __future__ import annotations

import argparse
import csv
import json
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))

from drivers import BaseDriver, SplinePlayer, _ramp_step, _ramp_velocity, friction_ff  # noqa: E402

from rebot_lab import spec  # noqa: E402
from rebot_lab.balance import (BalanceGains, BallPlateController, TiltShaper, ball_offset,  # noqa: E402
                               check_tilt_map, tilt_map)

ARM_ONLY_YAML = ROOT / "real" / "config" / "rebotarm_rs_arm_only.yaml"
J4, J6 = 3, 5  # joint indices that tilt the paddle at the catch pose
Q_BASE = spec.CATCH.DEFAULT_JOINT_POS.copy()


# vision sources (same message format: dict with t, ball_plane / ball, pad_c, pad_n)
class VisionUDP:
    def __init__(self, port: int):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.2)
        self.q: deque = deque(maxlen=2000)
        self.lock = threading.Lock()
        self.alive = True
        threading.Thread(target=self._rx, daemon=True).start()

    def _rx(self):
        while self.alive:
            try:
                data, _ = self.sock.recvfrom(65536)
            except socket.timeout:
                continue
            try:
                m = json.loads(data)
            except ValueError:
                continue
            with self.lock:
                self.q.append(m)

    def messages(self, now: float | None = None) -> list[dict]:
        with self.lock:
            out = list(self.q)
            self.q.clear()
        return out


# MuJoCo rig: arm + paddle + ball, MIT-like PD, simulated camera
class WristLink:
    """Wrist camera (tools/wrist_ball_cam.py, UDP): ball pixel on the paddle -> the same paddle-plane offset the
    D435i gives (camera gravity frame, m). The map is LEARNED while the D435i is balancing: every wrist sample is
    paired with the D435i sample at the same time, an affine map e = A [u, v] + b is fitted, and the wrist latency
    is found as the time shift with the smallest fit error. Used once the fit is good (RMS < rms_ok)."""

    def __init__(self, port: int, rms_ok: float = 0.004, min_spread: float = 0.008):
        self.src = VisionUDP(port)
        self.ref: deque = deque(maxlen=900)  # (t, e) from the D435i (10 s)
        self.raw: deque = deque(maxlen=400)  # (t, u, v) from the wrist
        self.A = self.b = None
        self.lag = 0.0  # extra latency found by the fit (s), added to the wrist's own estimate
        self.rms = np.inf
        self.rms_ok, self.min_spread = rms_ok, min_spread
        self.t_fit = -1e9

    def add_ref(self, t, e):
        self.ref.append((t, np.asarray(e, float)))

    @property
    def ready(self) -> bool:
        return self.A is not None and self.rms < self.rms_ok

    def poll(self):
        out = []
        for m in self.src.messages():
            if m.get("found") and "px" in m:
                self.raw.append((float(m["t"]), m["px"][0], m["px"][1]))
                if self.ready:
                    e = self.A @ np.array(m["px"]) + self.b
                    out.append((float(m["t"]) - self.lag, e))
        return out

    def try_fit(self, now: float) -> None:
        if now - self.t_fit < 1.0 or len(self.raw) < 40 or len(self.ref) < 40:
            return
        self.t_fit = now
        tr = np.array([r[0] for r in self.ref])
        er = np.array([r[1] for r in self.ref])
        best = None
        for lag in np.arange(-0.04, 0.12, 0.01):
            X, Y = [], []
            for t, u, v in self.raw:
                i = int(np.searchsorted(tr, t - lag))
                if 0 < i < len(tr) and min(abs(tr[i] - (t - lag)), abs(tr[i - 1] - (t - lag))) < 0.012:
                    j = i if abs(tr[i] - (t - lag)) < abs(tr[i - 1] - (t - lag)) else i - 1
                    X.append([u, v, 1.0])
                    Y.append(er[j])
            if len(X) < 30:
                continue
            X, Y = np.array(X), np.array(Y)
            if np.min(Y.std(0)) < self.min_spread / 2 or np.linalg.norm(Y.std(0)) < self.min_spread:
                continue  # the ball has not moved enough to fit
            W, *_ = np.linalg.lstsq(X, Y, rcond=None)
            rms = float(np.sqrt(np.mean(np.sum((X @ W - Y) ** 2, axis=1))))
            if best is None or rms < best[0]:
                best = (rms, lag, W)
        if best is None:
            return
        rms, lag, W = best
        first = not self.ready
        self.rms, self.lag, self.A, self.b = rms, lag, W[:2].T, W[2]
        if self.ready and first:
            print(f"wrist camera calibrated from the D435i: RMS {1000 * rms:.1f} mm, extra latency {1000 * lag:.0f} ms "
                  "-> wrist measurements in use", flush=True)


class SimRig(BaseDriver):
    def __init__(self, a):
        super().__init__(spec.URDF_JOINT_LIMITS, a.max_joint_speed)
        import mujoco

        sys.path.insert(0, str(ROOT / "tools"))
        import mujoco_bounce_scene as scene

        self.mj = mujoco
        self.m = scene.build_model(ball_damp=getattr(a, "sim_ball_damping", scene.BALL_DAMPING), with_ball=True,
                                   urdf=getattr(a, "sim_urdf", None))
        self.pre_step = None  # optional callback before every physics step (e.g. air forces on the ball)
        self.view = None  # optional camera frustum for the base-frame messages (dict: R, t, fx, fy, cx, cy, B, W, H, margin)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.qadr = np.array([m.joint(n).qposadr[0] for n in spec.JOINT_NAMES])
        self.vadr = np.array([m.joint(n).dofadr[0] for n in spec.JOINT_NAMES])
        self.act = np.array([m.actuator(f"{n}_motor").id for n in spec.JOINT_NAMES])
        m.dof_frictionloss[self.vadr] = a.sim_joint_friction
        bid = m.body("ball").id
        bj = m.body_jntadr[bid]
        self.bq, self.bv = m.jnt_qposadr[bj], m.jnt_dofadr[bj]
        mass, r = m.body_mass[bid], spec.BOUNCE.BALL_RADIUS
        m.body_inertia[bid] = 2.0 / 3.0 * mass * r * r  # thin shell (MuJoCo's default is a solid sphere)
        self.r = r
        self.pid = m.body(spec.PADDLE_LINK).id
        self.rng = np.random.default_rng(a.seed)
        # what the real setup has and the controller must not need to know:
        self.q_off = np.zeros(6)
        self.q_off[J4], self.q_off[J6] = np.radians(a.sim_zero_error_deg), -np.radians(0.4 * a.sim_zero_error_deg)
        yaw = np.radians(a.sim_camera_yaw_deg)
        self.Rv = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
        b = np.radians(a.sim_imu_error_deg)  # the camera's gravity direction is wrong by this much (about its x axis)
        self.Rv = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ self.Rv
        self.cam_pos = np.array([0.2, -0.6, 0.9])
        self.lat, self.noise, self.n_noise = a.sim_latency_ms / 1000.0, a.sim_ball_noise_mm / 1000.0, 0.003
        self.cmd_delay = a.sim_cmd_delay_ms / 1000.0
        self.phantom = a.sim_phantom
        self.loop_dt = 0.005
        self.sub = max(1, int(round(self.loop_dt / m.opt.timestep)))
        self.d.qpos[self.qadr] = spec.REST_JOINT_POS + self.q_off
        self.park_ball()
        mujoco.mj_forward(m, self.d)
        self._target = spec.REST_JOINT_POS.copy()
        self._sent = self._target.copy()
        self._v = np.zeros(6)
        self._vcur = np.zeros(6)
        self.smooth = True  # like the real driver: spline playback from the start
        self.fric_scale = 0.0
        self.ball_view = 0.12  # m from the paddle center: the simulated camera reports the ball (bounce: larger)
        self.mount_phantom = None  # paddle-frame point of a static false detection (see _camera)
        self.stereo_scale, self.ray_noise = 1.0, 0.0  # stereo ball point: distance scale error, noise along the ray (m)
        self._player = SplinePlayer(6, max_speed=a.max_joint_speed)
        self._damp0 = self.m.dof_damping[self.vadr] - spec.MIT_KD  # model damping without the MIT kd
        self._kd = spec.MIT_KD.copy()
        self._pending: deque = deque()
        self._cur = self._target.copy()
        self._vis_next, self._vis_out = 0.0, deque()
        self._wr_next, self._wr_out = 0.0, deque()
        self.wr_lat = a.sim_wrist_latency_ms / 1000.0
        self.wr_stamp_err = getattr(a, "sim_wrist_stamp_error_ms", 0.0) / 1000.0
        self.wr_noise = getattr(a, "sim_wrist_noise_px", 1.0)
        self.wr_sign = (-1.0 if a.sim_wrist_flip_x else 1.0, 1.0)
        self.viewer = None
        if a.viewer:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(m, self.d)
            with self.viewer.lock():
                self.viewer.cam.lookat[:] = [0.44, 0.0, 0.36]
                self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = 0.7, -150.0, -35.0
        self.realtime = a.viewer
        self._wall = time.perf_counter()

    # ---- ball -----------------------------------------------------------------------------------------------
    def park_ball(self):
        self.d.qpos[self.bq:self.bq + 7] = [0.0, -0.6, self.r, 1, 0, 0, 0]
        self.d.qvel[self.bv:self.bv + 6] = 0.0

    def place_ball(self, offset_paddle_xy, height=0.0):
        # height > 0: the ball starts that far above the face and falls onto it
        R = self.d.xmat[self.pid].reshape(3, 3)
        c = self.d.xpos[self.pid]
        p = c + R[:, 0] * offset_paddle_xy[0] + R[:, 1] * offset_paddle_xy[1] + R[:, 2] * (self.r + 0.0005 + height)
        self.d.qpos[self.bq:self.bq + 7] = [*p, 1, 0, 0, 0]
        self.d.qvel[self.bv:self.bv + 6] = 0.0

    def truth(self):
        """True ball offset from the paddle center (paddle frame x, y) and its speed."""
        R = self.d.xmat[self.pid].reshape(3, 3)
        d = self.d.qpos[self.bq:self.bq + 3] - self.d.xpos[self.pid]
        return np.array([d @ R[:, 0], d @ R[:, 1]]), float(d @ R[:, 2]), np.linalg.norm(self.d.qvel[self.bv:self.bv + 3])

    # ---- driver interface --------------------------------------------------------------------------------------
    def start(self) -> None:
        pass

    def state(self):
        return self.d.time, self.d.qpos[self.qadr] - self.q_off, self.d.qvel[self.vadr].copy()

    def command(self, q_target) -> None:
        self._target = self._clamp(q_target)
        self._v = _ramp_velocity(self._sent, self._target, self.max_joint_speed)
        self._player.push(self.d.time, self._target)
        if getattr(self, "cmd_log", None) is not None:
            self.cmd_log.append((self.d.time, *self._target))

    # same knobs as RealRebotDriver
    vel_ff = False
    grav_comp = None  # callable(rig) -> (6,) torque feed-forward
    _rows = None

    @property
    def kd(self):
        return self._kd

    def set_kd(self, kd) -> None:
        self._kd = np.asarray(kd, float).copy()
        self.m.dof_damping[self.vadr] = self._damp0 + self._kd

    def start_recording(self) -> None:
        self._rows = []

    def clock(self) -> float:
        return self.d.time

    def start_servo_log(self) -> None:  # same log as the real driver (tools/servo_report.py)
        self._rows, self.cmd_log = [], []

    def save_servo_log(self, path, marks=None) -> None:
        rows, cmds = self._rows or [], getattr(self, "cmd_log", None) or []
        self._rows, self.cmd_log = None, None
        np.savez_compressed(path, loop=np.array(rows), cmd=np.array(cmds),
                            marks=np.array(sorted((marks or {}).items(), key=lambda kv: kv[1]), dtype=object),
                            kp=spec.MIT_KP, kd=self._kd)

    def stop_recording(self):
        rows, self._rows = self._rows or [], None
        return rows

    def _camera(self):
        t = self.d.time
        if t + 1e-9 < self._vis_next:
            return
        self._vis_next = t + 1.0 / 90.0
        if self.rng.random() < getattr(self, "drop_prob", 0.02):  # dropped detection
            return
        R = self.d.xmat[self.pid].reshape(3, 3)
        c, n = self.d.xpos[self.pid].copy(), R[:, 2].copy()
        to_v = lambda p: self.Rv @ (p - self.cam_pos)  # noqa: E731  (camera's gravity frame, unknown yaw)
        msg = {"t": t, "pad_c": list(to_v(c) + self.rng.normal(0, 0.001, 3)),
               "pad_n": list(self.Rv @ (n + self.rng.normal(0, self.n_noise, 3)))}
        msg["pad_n"] = list(np.asarray(msg["pad_n"]) / np.linalg.norm(msg["pad_n"]))
        b = self.d.qpos[self.bq:self.bq + 3].copy()
        if getattr(self, "base_frame_msgs", False):
            # tools/ball_stream.py: the stereo ball point straight in the BASE frame (the camera
            # extrinsics are calibrated), no paddle measurement. Error: ~1.5 mm across the image, scale error and
            # noise ALONG the camera ray (disparity), measured on drop recordings
            if self.view is not None:  # the real camera's frustum: in both infrared images
                v = self.view
                pc = v["R"] @ b + v["t"]
                Z = max(pc[2], 1e-3)
                u, vv = v["fx"] * pc[0] / Z + v["cx"], v["fy"] * pc[1] / Z + v["cy"]
                uR, mg = u - v["fx"] * v["B"] / Z, v["margin"]
                seen = pc[2] > 0.15 and mg < u < v["W"] - mg and mg < uR < v["W"] - mg and mg < vv < v["H"] - mg
            else:
                seen = np.linalg.norm(b - c) < self.ball_view
            if seen:
                rv = b - self.cam_pos
                dist = float(np.linalg.norm(rv))
                pm = b + self.rng.normal(0, 0.0015, 3)
                pm = self.cam_pos + (pm - self.cam_pos) * (self.stereo_scale + self.rng.normal(0, self.ray_noise) / max(dist, 0.1))
                if self.rng.random() < getattr(self, "outlier_prob", 0.0):  # a wrong blob / stereo mismatch
                    dv = self.rng.normal(size=3)
                    pm = pm + dv / np.linalg.norm(dv) * self.rng.uniform(0.10, 0.25)
                self._vis_out.append((t + self.lat, {"t": t, "ball_base": list(pm), "ray": list(rv / dist)}))
            return
        if self.mount_phantom is not None and (np.linalg.norm(b - c) >= self.ball_view or self.rng.random() < 0.5):
            # a bright static spot on the paddle mount / gripper that the D435i tracker reports AS the ball (seen on
            # the real setup: 13 cm behind the face center, 3 cm up), in half of the frames
            ph = c + R @ np.asarray(self.mount_phantom)
            msg["ball"] = list(to_v(ph + self.rng.normal(0, 0.002, 3)))
        elif np.linalg.norm(b - c) < self.ball_view:
            noise = R[:, 0] * self.rng.normal(0, self.noise) + R[:, 1] * self.rng.normal(0, self.noise)
            # like the real tracker: the camera ray through the ball center meets the plane one radius above the
            # face (exact for a ball on the face, wrong for a ball in the air)
            ray = b - self.cam_pos
            den = float(n @ ray)
            bp = b if abs(den) < 1e-6 else self.cam_pos + ray * float(n @ (c - self.cam_pos) + self.r) / den
            msg["ball_plane"] = list(to_v(bp + noise))
            pc = to_v(b + self.rng.normal(0, 0.003, 3))  # stereo point: a few mm of noise ...
            pc = pc * (self.stereo_scale + self.rng.normal(0, self.ray_noise) / max(np.linalg.norm(pc), 0.1))
            msg["ball"] = list(pc)  # ... plus (real D435i) a distance scale error and cm-size steps along the ray
        elif self.phantom:  # a dark round spot ON the face (like the screw hole at the paddle root): no height
            ph = c + R[:, 0] * 0.061 + R[:, 1] * 0.0095
            msg["ball_plane"] = list(to_v(ph + R[:, 2] * self.r))
            msg["ball"] = list(to_v(ph + self.rng.normal(0, 0.003, 3)))
        self._vis_out.append((t + self.lat, msg))

    # simulated wrist camera (rigid with the paddle): a fixed face ellipse in the image, 30 fps, 60 ms latency
    SIM_FACE = ((356.0, 360.0), (456.0, 208.0), 0.0)  # cv2 ((cx, cy), (w, h), angle): close to the real one
    SIM_REF, SIM_R = (328.0, 445.0), 51.5  # ball-centre pixel at the paddle centre, apparent ball radius

    def _wrist(self):
        t = self.d.time
        if t + 1e-9 < self._wr_next:
            return
        self._wr_next = t + 1.0 / 30.0
        R = self.d.xmat[self.pid].reshape(3, 3)
        d = self.d.qpos[self.bq:self.bq + 3] - self.d.xpos[self.pid]
        x, y = d @ R[:, 0], d @ R[:, 1]
        msg = {"t": t + self.wr_stamp_err, "found": False,  # stamp error: latency under-estimated by that much
               "face": [*self.SIM_FACE[0], *self.SIM_FACE[1], self.SIM_FACE[2]]}
        if np.hypot(x, y) < 0.075 and d @ R[:, 2] > 0 and self.rng.random() > 0.03:
            (_, _), (w, h), _ = self.SIM_FACE
            fore = min(w, h) / max(w, h)
            k = self.SIM_R / 0.020  # px per m at the ball
            u = self.SIM_REF[0] + self.wr_sign[1] * y * k + self.rng.normal(0, self.wr_noise)  # image right = +y
            v = self.SIM_REF[1] + self.wr_sign[0] * x * k * fore + self.rng.normal(0, self.wr_noise)  # down = +x
            msg.update(found=True, px=[u, v], r_px=self.SIM_R + self.rng.normal(0, 0.5))
        self._wr_out.append((t + self.wr_lat, msg))

    def wrist_messages(self) -> list[dict]:
        out = []
        while self._wr_out and self._wr_out[0][0] <= self.d.time:
            out.append(self._wr_out.popleft()[1])
        return out

    def tick(self) -> None:
        for _ in range(int(round(spec.CONTROL_DT / self.loop_dt))):
            if self.smooth:
                qd, vff = self._player.sample(self.d.time)
                if qd is None:
                    qd, vff = self._target, np.zeros(6)
                step = self.max_joint_speed * self.loop_dt
                self._sent = self._sent + np.clip(self._clamp(qd) - self._sent, -step, step)
            elif self.vel_ff:
                self._sent, vff = _ramp_step(self._sent, self._target, self._v, self.loop_dt)
            else:
                step = self.max_joint_speed * self.loop_dt
                self._sent = self._sent + np.clip(self._target - self._sent, -step, step)
                vff = np.zeros(6)
            self._pending.append((self.d.time + self.cmd_delay, self._sent.copy(), vff))
            while self._pending and self._pending[0][0] <= self.d.time:
                _, self._cur, self._vcur = self._pending.popleft()
            for _ in range(self.sub):
                q = self.d.qpos[self.qadr]
                # MIT: kp (q_d - q) + kd (dq_d - dq); the -kd dq part is the model's joint damping (implicit)
                tau = spec.MIT_KP * (self._cur + self.q_off - q) + self._kd * self._vcur \
                    + friction_ff(self._vcur, self.fric_scale)
                if self.grav_comp is not None:
                    tau = tau + self.grav_comp(self)  # torque feed-forward (MIT tau): gravity of the arm + paddle
                self.d.ctrl[self.act] = np.clip(tau, -spec.EFFORT_LIMIT, spec.EFFORT_LIMIT)
                if self.pre_step is not None:
                    self.pre_step()
                self.mj.mj_step(self.m, self.d)
                self._camera()
                self._wrist()
            if self._rows is not None:
                self._rows.append((self.d.time, *self._sent, *(self.d.qpos[self.qadr] - self.q_off)))
        if self.viewer is not None:
            self.viewer.sync()
        if self.realtime:
            self._wall += spec.CONTROL_DT
            dl = self._wall - time.perf_counter()
            if dl > 0:
                time.sleep(dl)
            else:
                self._wall = time.perf_counter()

    def messages(self, now: float | None = None) -> list[dict]:
        out = []
        while self._vis_out and self._vis_out[0][0] <= self.d.time:
            out.append(self._vis_out.popleft()[1])
        return out

    def shutdown(self) -> None:
        if self.viewer is not None:
            self.viewer.close()


# calibration + balancing (backend independent)
class Vision:
    """Keeps the latest paddle and ball from the message stream."""

    def __init__(self, src, now_fn):
        self.src, self.now = src, now_fn
        self.pad_c = self.pad_n = None
        self.pad_t = -1e9

    def poll(self) -> list[tuple]:
        """New ball observations as (t, ball_p, pad_c, pad_n, h_stereo); updates the paddle.
        h_stereo: height of the STEREO ball center above the face (None if the message has no stereo point). The
        ray-plane point (ball_plane) is always exactly one radius above the face, so it cannot tell a ball from a
        dark round spot ON the paddle (a screw hole, the arm root); the stereo height can (20 mm vs ~0)."""
        out = []
        for m in self.src.messages(self.now()):
            if "pad_n" in m:
                self.pad_c, self.pad_n = np.asarray(m["pad_c"]), np.asarray(m["pad_n"])
                self.pad_t = m.get("pad_t", m["t"])
            b = m.get("ball_plane", m.get("ball"))
            if b is not None and self.pad_n is not None:
                h_st = None
                if "ball" in m:
                    h_st = float((np.asarray(m["ball"], float) - self.pad_c) @ self.pad_n)
                obs = (float(m["t"]), np.asarray(b, float), self.pad_c, self.pad_n, h_st)
                out.append(obs)
                if self.collect_phantoms:
                    self.phantoms.append(ball_offset(b, self.pad_c, self.pad_n))
        return out

    collect_phantoms = False
    phantoms: list = []
    blacklist: list = []

    def is_ball(self, e, h_st) -> bool:
        """A real ball on the face: stereo center 8-35 mm above it, inside the face, not at a known static spot."""
        if h_st is not None and not (-0.02 < h_st < 0.05):  # loose: the stereo height is biased by up to ~15 mm
            return False
        if np.linalg.norm(e) > 0.07:
            return False
        return all(np.linalg.norm(e - p) > 0.015 for p in self.blacklist)

    def learn_blacklist(self) -> None:
        """'Balls' seen while the paddle is empty (calibration) are static features of the paddle: ignore them."""
        pts = list(self.phantoms)
        self.phantoms, bl = [], []
        while len(pts) >= 10:
            c = np.median(np.array(pts), axis=0)
            near = [p for p in pts if np.linalg.norm(p - c) < 0.015]
            if len(near) < 10:
                break
            bl.append(c)
            pts = [p for p in pts if np.linalg.norm(p - c) >= 0.015]
        self.blacklist = bl
        for c in bl:
            print(f"  static round spot on the paddle at ({100 * c[0]:+.1f}, {100 * c[1]:+.1f}) cm: ignored as a ball")


TRACKER_CMD = ("127.0.0.1", 9871)


def tell_tracker(msg: dict) -> None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.sendto(json.dumps(msg).encode(), TRACKER_CMD)
        s.close()
    except OSError:
        pass


def hold_and_measure(arm, vis: Vision, q, seconds: float):
    """Hold q, average the paddle normal (horizontal part) and center over the last part of the window."""
    ns, cs = [], []
    # go there along a minimum-jerk curve (a step to a new target made the joints jump)
    q_from = np.asarray(getattr(arm, "_target", q), float).copy()
    q = np.asarray(q, float)
    T_move = max(0.25, 1.875 * float(np.max(np.abs(q - q_from))) / 0.4)
    t_start = vis.now()
    t_end = t_start + max(seconds, T_move + 0.8)
    t_meas = max(t_start + 0.4 * seconds, t_start + T_move + 0.4)  # let the arm settle first
    t_give_up = t_end + 3.0  # the paddle may drop out briefly: wait up to 3 s more before giving up
    while vis.now() < t_end or (len(ns) < 15 and vis.now() < t_give_up):
        u = min(1.0, (vis.now() - t_start) / T_move)
        arm.command(q_from + (q - q_from) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5))
        arm.tick()
        vis.poll()
        if vis.pad_n is not None and vis.now() > t_meas and vis.now() - vis.pad_t < 0.2:
            if not ns or np.any(vis.pad_n != ns[-1]):
                ns.append(vis.pad_n.copy())
                cs.append(vis.pad_c.copy())
    if len(ns) < 5:
        raise RuntimeError("no paddle from the camera (is the tracker running with --udp, and the paddle in view?)")
    n = np.mean(ns, 0)
    n /= np.linalg.norm(n)
    return n[:2], np.mean(cs, 0), float(np.degrees(np.std([np.arccos(np.clip(x @ n, -1, 1)) for x in ns])))


def calibrate(arm, vis: Vision, q_base, step: float, ask):
    vis.collect_phantoms, vis.phantoms = True, []  # the paddle is empty now: every "ball" is a static feature
    tell_tracker({"cmd": "learn_empty", "on": True})  # the camera learns them too (never tracks them as the ball)
    d0, c0, sd = hold_and_measure(arm, vis, q_base, 1.5)
    tilt0 = np.degrees(np.arcsin(min(1.0, np.linalg.norm(d0))))
    print(f"paddle at the catch pose: tilt {tilt0:.2f} deg (camera gravity frame), normal noise {sd:.2f} deg")
    if not ask(f"calibration: joint4 and joint6 each move {np.degrees(step):.1f} deg and back (ball OFF the paddle)."):
        raise KeyboardInterrupt
    q4 = q_base.copy()
    q4[J4] += step
    d4, _, _ = hold_and_measure(arm, vis, q4, 1.2)
    d0b, _, _ = hold_and_measure(arm, vis, q_base, 1.2)
    q6 = q_base.copy()
    q6[J6] += step
    d6, _, _ = hold_and_measure(arm, vis, q6, 1.2)
    d0c, _, _ = hold_and_measure(arm, vis, q_base, 1.2)
    J = np.c_[(d4 - 0.5 * (d0 + d0b)) / step, (d6 - 0.5 * (d0b + d0c)) / step]
    print(f"tilt map d(delta)/d(q4,q6) = {np.round(J, 3).tolist()} "
          f"(joint4 tilts toward {np.degrees(np.arctan2(J[1, 0], J[0, 0])):.0f} deg, joint6 toward "
          f"{np.degrees(np.arctan2(J[1, 1], J[0, 1])):.0f} deg in the camera's horizontal frame)")
    bad = check_tilt_map(J)
    if bad:
        raise RuntimeError(f"implausible tilt map: {bad}. Is the paddle detected reliably? Stopping.")
    # level the paddle: delta = 0 in the camera's gravity frame (two Newton steps)
    q_level = q_base.copy()
    d = 0.5 * (d0b + d0c)
    for it in range(2):
        dq = np.linalg.solve(J, -d)
        if np.max(np.abs(dq)) > np.radians(12):
            raise RuntimeError(f"leveling needs {np.round(np.degrees(dq), 1)} deg: too much, check the setup")
        q_level[J4] += dq[0]
        q_level[J6] += dq[1]
        d, c_level, _ = hold_and_measure(arm, vis, q_level, 1.2)
        print(f"  leveling step {it + 1}: joint4 {np.degrees(q_level[J4] - q_base[J4]):+.2f} deg, joint6 "
              f"{np.degrees(q_level[J6] - q_base[J6]):+.2f} deg -> paddle tilt "
              f"{np.degrees(np.arcsin(min(1.0, np.linalg.norm(d)))):.2f} deg")
    vis.collect_phantoms = False
    tell_tracker({"cmd": "learn_empty", "on": False})
    vis.learn_blacklist()
    return J, q_level


# A ball dropped onto the paddle bounces a few times first. Stereo center more than AIR_HEIGHT above the face
# (a resting ball reads 5-35 mm) means it is in the air; measurements are ignored until AIR_HOLD after that.
AIR_HEIGHT = 0.045
AIR_HOLD = 0.2


def drop_txt(a) -> str:
    return f"dropped from {100 * a.sim_drop_height:.0f} cm " if a.sim_drop_height > 0 else "placed "


def balance(arm, vis: Vision, J, q_level, a, sim: SimRig | None = None, log=None):
    """Runs until Ctrl+C (real) or for the configured episodes (sim). Returns per-episode results (sim)."""
    gains = BalanceGains(kp=a.kp, kd=a.kd, ki=a.ki, max_tilt=np.radians(a.max_tilt), act_delay=a.act_delay_ms / 1000)
    ctrl = BallPlateController(gains)
    if a.level_file.exists() and not a.no_level_file and sim is None:
        lv = json.loads(a.level_file.read_text())
        ctrl.integ[:] = np.asarray(lv["integral"], float)
        print(f"learned level correction from {a.level_file.name}: {np.round(ctrl.level_bias_deg(), 2)} deg "
              f"(camera IMU vs true level; --no-level-file to start from zero)")
    balance.ctrl = ctrl
    wrist = WristLink(a.wrist_udp_port) if (sim is None and a.ball_source == "both") else None
    ctrl.settled_s = 0.0  # longest time the ball stayed within 1 cm of the center (the correction is saved only then)
    t_in = None
    Jinv = np.linalg.inv(J)
    results, ep = [], 0
    rng = np.random.default_rng(a.seed + 1)
    state, last_seen, t_state = "wait", -1e9, vis.now()
    t_air = -1e9  # last time the ball was seen in the air (bouncing after a drop)
    trace = []
    t_print = 0.0
    if sim is not None:
        off = rng.uniform(0.0, a.sim_max_offset) * np.array([np.cos(th := rng.uniform(0, 2 * np.pi)), np.sin(th)])
        sim.place_ball(off, a.sim_drop_height)
        print(f"episode {ep + 1}: ball {drop_txt(a)}at ({100 * off[0]:+.1f}, {100 * off[1]:+.1f}) cm from the center")
    else:
        print("put the ball on the paddle (anywhere). Ctrl+C = stop (slow move back to zero, motors off)")
    while True:
        now = vis.now()
        for t, b, c, n, h_st in vis.poll():
            h = (b - c) @ n
            e = ball_offset(b, c, n)
            if h_st is not None and h_st > AIR_HEIGHT:
                t_air = t  # still bouncing: the ray-plane point of a ball in the air is wrong, keep the paddle as is
                continue
            if t - t_air < AIR_HOLD:
                continue
            if not (0.0 < h < 0.045) or not vis.is_ball(e, h_st):
                continue  # not a ball on the paddle
            if state == "wait":
                ctrl.reset()
                state, t_state = "run", now
                print(f"ball on the paddle at ({100 * e[0]:+.1f}, {100 * e[1]:+.1f}) cm -> balancing", flush=True)
            if wrist is not None:
                wrist.add_ref(t, e)
            ctrl.measure(t, e)
            last_seen = max(last_seen, t)
        if wrist is not None:
            wrist.try_fit(now)
            for t, e in wrist.poll():
                # the wrist fills the D435i's gaps (fusing both out of time order would confuse the filter)
                if np.linalg.norm(e) > 0.07 or t <= last_seen + 0.02:
                    continue
                if state == "wait":
                    ctrl.reset()
                    state, t_state = "run", now
                    print(f"ball on the paddle (wrist camera) at ({100 * e[0]:+.1f}, {100 * e[1]:+.1f}) cm -> balancing",
                          flush=True)
                ctrl.measure(t, e)
                last_seen = t
                wrist.n_used = getattr(wrist, "n_used", 0) + 1
        delta = None
        if state == "run":
            if now - last_seen > 0.4:
                print("ball lost -> paddle back to level (smoothly), waiting for the ball", flush=True)
                state, t_state = "wait", now
            else:
                delta = ctrl.command(now)
        if delta is None:
            delta = ctrl.idle(now)
        q_cmd = q_level.copy()
        dq = Jinv @ delta
        q_cmd[J4] += dq[0]
        q_cmd[J6] += dq[1]
        arm.command(q_cmd)
        arm.tick()
        st = ctrl.state
        if state == "run" and st is not None and np.linalg.norm(st[0]) < 0.01:
            t_in = now if t_in is None else t_in
            ctrl.settled_s = max(ctrl.settled_s, now - t_in)
        else:
            t_in = None
        if log is not None and st is not None:
            log.writerow([f"{now:.4f}", state, *[f"{x:.5f}" for x in st[0]], *[f"{x:.4f}" for x in st[1]],
                          *[f"{np.degrees(x):.3f}" for x in delta]])
        if sim is not None:
            e_true, h_true, _ = sim.truth()
            trace.append((now - t_state, np.linalg.norm(e_true), h_true))
            fell = h_true < -0.01 or np.linalg.norm(e_true) > 0.09
            if fell or now - t_state > a.sim_seconds:
                tr = np.array(trace)
                err = tr[:, 1]
                inside = err < 0.01
                settle = next((tr[i, 0] for i in range(len(tr)) if inside[i:].all()), np.nan)
                res = {"fell": fell, "settle_s": settle, "final_mm": 1000 * err[-int(1.0 / spec.CONTROL_DT):].mean(),
                       "start_mm": 1000 * err[0]}
                results.append(res)
                print(f"   -> {'FELL OFF' if fell else 'ok'}: start {res['start_mm']:.0f} mm, settled (<1 cm) after "
                      f"{settle:.2f} s, mean offset over the last 1 s {res['final_mm']:.1f} mm", flush=True)
                ep += 1
                if ep >= a.episodes:
                    return results
                trace = []
                sim.park_ball()
                state, last_seen = "wait", -1e9
                for _ in range(int(0.5 / spec.CONTROL_DT)):  # level again
                    arm.command(q_level)
                    arm.tick()
                    vis.poll()
                ctrl.reset()
                off = rng.uniform(0.0, a.sim_max_offset) * np.array([np.cos(th := rng.uniform(0, 2 * np.pi)), np.sin(th)])
                sim.place_ball(off, a.sim_drop_height)
                t_state = vis.now()
                print(f"episode {ep + 1}: ball {drop_txt(a)}at ({100 * off[0]:+.1f}, {100 * off[1]:+.1f}) cm from the center")
        elif st is not None and now - t_print > 0.5:
            t_print = now
            e, v = st
            print(f"  [{state}] offset ({1000 * e[0]:+6.1f}, {1000 * e[1]:+6.1f}) mm |v| {100 * np.linalg.norm(v):4.1f} cm/s "
                  f"tilt cmd ({np.degrees(delta[0]):+.2f}, {np.degrees(delta[1]):+.2f}) deg"
                  + ("" if wrist is None else (f" | wrist: RMS {1000 * wrist.rms:.1f} mm, used {getattr(wrist, 'n_used', 0)}"
                                               if wrist.A is not None else f" | wrist: learning ({len(wrist.raw)} samples)")),
                  flush=True)


# wrist camera as THE ball sensor (paddle frame)
class WristPrimary:
    """Ball offset in the PADDLE frame from the wrist camera (rigid with the paddle).

    The camera sits above the gripper and is mounted UPSIDE DOWN (the near gripper bases are at the image top, the
    paddle tip at the bottom): image down = paddle +x (toward the tip), image right = paddle +y. It is close and
    oblique, so the ball centre (20 mm above the face) is strongly shifted by parallax; instead of modelling that,
    the reference is the ball-centre pixel measured with the ball AT the paddle centre (wrist_face.json,
    ball_ref_px), and the scale is the ball's own apparent size: 20 mm / r_px horizontally, divided by the view
    foreshortening (face ellipse minor / major) vertically. T (2x2) corrects the axes after the axis check."""

    def __init__(self, src, face_file: Path | None = None, ref_px=None):
        self.src = src
        self.face, self.ref = None, ref_px
        if face_file is not None and face_file.exists():
            fj = json.loads(face_file.read_text())
            self.face = (tuple(fj["center"]), tuple(fj["axes"]), float(fj["angle"]))
            self.ref = fj.get("ball_ref_px", self.ref)
        self.T = np.eye(2)
        self.n_msgs = self.n_found = 0
        self.face_file = face_file
        self._mtime = face_file.stat().st_mtime if face_file is not None and face_file.exists() else None
        self._t_check = 0.0

    def _reload_ref(self) -> None:
        """Live trim: if wrist_face.json changed (real/wrist_trim.py), take the new ball_ref_px at once."""
        if self.face_file is None or time.time() - self._t_check < 1.0:
            return
        self._t_check = time.time()
        try:
            mt = self.face_file.stat().st_mtime
            if self._mtime is not None and mt != self._mtime:
                ref = json.loads(self.face_file.read_text()).get("ball_ref_px")
                if ref is not None:
                    print(f"wrist: new centre reference {np.round(ref, 1).tolist()} (was {np.round(self.ref, 1).tolist()})",
                          flush=True)
                    self.ref = ref
            self._mtime = mt
        except (OSError, ValueError):
            pass

    def _to_paddle(self, px, r_px) -> np.ndarray:
        (_, _), (w, h), _ = self.face
        fore = min(w, h) / max(w, h)  # cos(view angle) from the face ellipse
        ref = self.ref if self.ref is not None else self.face[0]
        s = 0.020 / max(r_px, 5.0)  # m per pixel at the ball
        du, dv = np.asarray(px, float) - np.asarray(ref, float)
        return self.T @ np.array([dv * s / fore, du * s])

    def poll(self):
        out = []
        self._reload_ref()
        msgs = self.src.wrist_messages() if hasattr(self.src, "wrist_messages") else self.src.messages()
        for m in msgs:
            self.n_msgs += 1
            if self.face is None and "face" in m:
                f = m["face"]
                self.face = ((f[0], f[1]), (f[2], f[3]), f[4])
            if m.get("found") and "px" in m and self.face is not None:
                self.n_found += 1
                out.append((float(m["t"]), self._to_paddle(m["px"], float(m.get("r_px", 50.0)))))
        return out


def set_center(arm, wr: WristPrimary, q_hold, now_fn, ask, face_file: Path | None, sim=None) -> bool:
    """Paddle held (truly) level, NO balancing: the ball is put exactly on the centre mark; its wrist pixel over
    1 s becomes the reference (saved to wrist_face.json). The camera is rigid with the paddle: one-time setup."""
    if sim is not None:
        sim.place_ball(np.zeros(2))
    elif not ask("set the centre: put the ball EXACTLY on the centre mark (take your hand away), then type yes"):
        return False
    px, rr = [], []
    t0 = now_fn()
    while now_fn() - t0 < 1.2:
        arm.command(q_hold)
        arm.tick()
        msgs = wr.src.wrist_messages() if hasattr(wr.src, "wrist_messages") else wr.src.messages()
        for m in msgs:
            if wr.face is None and "face" in m:
                f = m["face"]
                wr.face = ((f[0], f[1]), (f[2], f[3]), f[4])
            if m.get("found") and "px" in m and now_fn() - t0 > 0.2:
                px.append(m["px"])
                rr.append(m.get("r_px", 50.0))
    if len(px) < 10:
        print("centre NOT set: the wrist camera did not see the ball")
        return False
    P = np.array(px)
    spread = float(np.linalg.norm(P.std(0)))
    if spread > 3.0 or np.linalg.norm(P[-1] - P[0]) > 6.0:
        print(f"centre NOT set: the ball was moving ({spread:.1f} px spread) -- hold the paddle level / try again")
        return False
    ref = np.median(P, axis=0)
    shift = None if wr.ref is None else wr._to_paddle(ref, float(np.median(rr)))
    wr.ref = [float(ref[0]), float(ref[1])]
    print(f"centre set: ball pixel ({ref[0]:.1f}, {ref[1]:.1f})" + ("" if shift is None else
          f" -- the old reference was {1000 * np.linalg.norm(shift):.1f} mm off"))
    if face_file is not None and face_file.exists():
        fj = json.loads(face_file.read_text())
        fj["ball_ref_px"] = wr.ref
        fj["ball_ref_note"] = f"set with the ball on the centre mark, {time.strftime('%Y-%m-%d %H:%M:%S')}"
        face_file.write_text(json.dumps(fj, indent=1))
    return True


def paddle_tilt(ik, q) -> np.ndarray:
    """Tilt of the face in its OWN axes w.r.t. gravity (base z up): a ball accelerates by c g * this (paddle x, y)."""
    R = ik.fk(q)[1]
    return np.array([-R[2, 0], -R[2, 1]])


def tilt_jacobian(ik, q, h: float = 0.005) -> np.ndarray:
    t0 = paddle_tilt(ik, q)
    Jp = np.zeros((2, 2))
    for k, j in enumerate((J4, J6)):
        qq = q.copy()
        qq[j] += h
        Jp[:, k] = (paddle_tilt(ik, qq) - t0) / h
    return Jp


def axis_check(arm, wr: WristPrimary, q_level, Jp, now_fn, deg: float = 1.2, bias=None):
    """With the ball near the centre: a tilt DOUBLET along paddle x, then along paddle y (+deg for 0.2 s, -deg for
    0.2 s: the ball ends up nearly at rest, a few mm away), and look where the ball accelerates during the first
    half in the wrist frame. The 2x2 'observed / expected' map (orthogonalised) corrects
    signs / swaps of the image axes. Returns (ok, message)."""
    acc_obs = []
    q_cmd = q_level.copy()
    # baseline: the ball's own acceleration on the (not perfectly) level face, subtracted from the pulse responses
    base, t0 = [], now_fn()
    qb = q_level.copy()
    if bias is not None:
        dqb = np.linalg.solve(Jp, bias)
        qb[J4] += dqb[0]
        qb[J6] += dqb[1]
    while now_fn() - t0 < 0.3:
        arm.command(qb)
        arm.tick()
        base += [(t - t0, e) for t, e in wr.poll()]
    acc_base = np.zeros(2)
    if len(base) >= 6:
        tb = np.array([b_[0] for b_ in base])
        acc_base = np.linalg.lstsq(np.c_[np.ones_like(tb), tb, 0.5 * tb ** 2], np.array([b_[1] for b_ in base]),
                                   rcond=None)[0][2]
    for axis in (0, 1):
        sh = TiltShaper(0.5, 5.0)
        if bias is not None:
            sh.d = np.asarray(bias, float).copy()
        delta = np.zeros(2)
        delta[axis] = np.radians(deg)
        samples = []
        t0 = now_fn()
        while now_fn() - t0 < 0.75:
            tt = now_fn() - t0
            b0 = np.zeros(2) if bias is None else bias
            d = sh.step(b0 + (delta if tt < 0.2 else (-delta if tt < 0.42 else np.zeros(2))), now_fn())
            dq = np.linalg.solve(Jp, d)
            q_cmd = q_level.copy()
            q_cmd[J4] += dq[0]
            q_cmd[J6] += dq[1]
            arm.command(q_cmd)
            arm.tick()
            for t, e in wr.poll():
                samples.append((t - t0, e))
        if len(samples) < 10:
            return False, "the wrist camera did not see the ball during the check"
        ts = np.array([s_[0] for s_ in samples])
        E = np.array([s_[1] for s_ in samples])
        first = ts < 0.33  # the + half (plus the actuation / camera delay)
        if first.sum() < 6:
            return False, "too few wrist samples during the check"
        ts, E_all, E = ts[first], E, E[first]
        A = np.c_[np.ones_like(ts), ts, 0.5 * ts ** 2]
        coef = np.linalg.lstsq(A, E, rcond=None)[0]
        acc_obs.append(coef[2])  # (a baseline taken right after placing the ball is not reliable: not subtracted)
        print(f"  tilt pulse along paddle {'xy'[axis]}: ball moved {np.round(1000 * (E_all[-1] - E_all[0]), 1)} mm, fitted acceleration "
              f"{np.round(coef[2], 3)} m/s^2", flush=True)
    O = np.array(acc_obs).T  # columns: observed (current wrist frame) for a +x pulse, a +y pulse
    if np.min(np.linalg.norm(O, axis=0)) < 0.02:
        return False, "the ball hardly moved during the tilt pulses (stuck? friction?): axes not verified"
    U, _, Vt = np.linalg.svd(O)
    Tcorr = (U @ Vt).T  # rotation / reflection that maps the observed directions onto +x, +y
    # the camera is mounted either right or with flipped / swapped axes: snap to that (noise gives a few degrees)
    if np.all((np.abs(Tcorr) > 0.85) | (np.abs(Tcorr) < 0.3)):
        Tcorr = np.round(Tcorr)
    if np.trace(Tcorr) < 1.0:
        print(f"  wrist axes corrected by {np.round(Tcorr, 2).tolist()}", flush=True)
    else:
        print("  wrist axes confirmed (image down = paddle +x, image right = paddle +y)", flush=True)
    wr.T = Tcorr @ wr.T
    return True, "ok"


def balance_wrist(arm, vis: Vision, wr: WristPrimary, q_level, a, sim=None, log=None, J_cam=None):
    """Balance with the wrist camera: everything in the paddle frame, tilt -> joint4 / joint6 by the robot model."""
    from rebot_lab.carry import PaddleIK
    from rebot_lab.urdf_fk import UrdfChain

    ik = PaddleIK(UrdfChain(spec.BOUNCE_URDF, spec.PADDLE_LINK), spec.URDF_JOINT_LIMITS)
    Jp = tilt_jacobian(ik, q_level)
    print(f"paddle tilt per joint (model, at the leveled pose): {np.round(Jp, 3).tolist()}")
    # 30 fps measurements give a noisier velocity: softer gains (MuJoCo: kp 6 / kd 4 / ki 3 lost 3-5 of 8 balls,
    # kp 4 / kd 3.5 / ki 1.5 kept 8 of 8); explicit --kp/--kd/--ki override them
    kp = a.kp if a.kp != 6.0 else 4.0
    kd = a.kd if a.kd != 4.0 else 3.5
    ki = a.ki if a.ki != 3.0 else 1.5
    gains = BalanceGains(kp=kp, kd=kd, ki=ki, max_tilt=np.radians(a.max_tilt),
                         act_delay=a.act_delay_ms / 1000 + a.wrist_extra_delay_ms / 1000)
    print(f"wrist mode gains: kp {kp}, kd {kd}, ki {ki}")
    ctrl = BallPlateController(gains, sigma_meas=a.wrist_sigma_mm / 1000.0, q_acc=a.wrist_q_acc)
    balance.ctrl = ctrl
    if J_cam is not None and a.level_file.exists() and not a.no_level_file:
        # level correction saved by an earlier (D435i) run: camera frame -> paddle frame (rotation from the two
        # tilt maps: camera-measured J_cam and the model's Jp)
        U_, _, Vt_ = np.linalg.svd(J_cam @ np.linalg.inv(Jp))
        Rcp = U_ @ Vt_
        lv = json.loads(a.level_file.read_text())
        ctrl.integ[:] = Rcp.T @ np.asarray(lv["integral"], float)
        print(f"level correction from {a.level_file.name} (camera frame {np.round(lv['bias_deg'], 2)} deg) applied")
    now_fn = vis.now
    results, ep = [], 0
    rng = np.random.default_rng(a.seed + 1)
    if a.wrist_set_center:
        dq0 = np.linalg.solve(Jp, ctrl.level_tilt())
        q_hold = q_level.copy()
        q_hold[J4] += dq0[0]
        q_hold[J6] += dq0[1]
        set_center(arm, wr, q_hold, now_fn, a.ask_fn, None if sim is not None else ROOT / "logs" / "camera" / "wrist_face.json", sim)
    if sim is not None:
        sim.place_ball(np.array([0.008, -0.005]))
    else:
        print("put the ball on the paddle near the centre (the wrist camera must see it)")
    # wait for the ball near the centre (level paddle)
    t_in = None
    while True:
        dq0 = np.linalg.solve(Jp, ctrl.idle(now_fn()))  # true level (learned correction), shaped
        q0 = q_level.copy()
        q0[J4] += dq0[0]
        q0[J6] += dq0[1]
        arm.command(q0)
        arm.tick()
        obs = wr.poll()
        if obs and np.linalg.norm(obs[-1][1]) < 0.035:
            t_in = now_fn() if t_in is None else t_in
            if now_fn() - t_in > 0.4:
                break
        elif obs:
            t_in = None
    if a.wrist_axis_check:
        ok, msg = axis_check(arm, wr, q_level, Jp, now_fn, bias=ctrl.level_tilt())
        if not ok:
            print("axis check FAILED:", msg, "-> stopping")
            return results
    else:
        print("wrist axes from the mounting (camera upside down): image down = paddle +x (tip), image right = paddle +y")
    state, last_seen, t_state, t_print = "run", now_fn(), now_fn(), 0.0
    ctrl.reset(keep_integral=True)  # keep the loaded level correction
    trace = []
    while True:
        now = now_fn()
        vis.poll()  # keep the D435i queue drained (paddle info unused here)
        for t, e in wr.poll():
            if np.linalg.norm(e) > 0.08:
                continue
            if state == "wait":
                ctrl.reset()
                state, t_state = "run", now
                print(f"ball on the paddle at ({100 * e[0]:+.1f}, {100 * e[1]:+.1f}) cm -> balancing", flush=True)
            ctrl.measure(t, e)
            last_seen = max(last_seen, t)
        delta = None
        if state == "run":
            if now - last_seen > 0.5:
                print("ball lost -> paddle back to level (smoothly), waiting for the ball", flush=True)
                state, t_state = "wait", now
            else:
                delta = ctrl.command(now)
        if delta is None:
            delta = ctrl.idle(now)
        dq = np.linalg.solve(Jp, delta)
        q_cmd = q_level.copy()
        q_cmd[J4] += dq[0]
        q_cmd[J6] += dq[1]
        arm.command(q_cmd)
        arm.tick()
        st = ctrl.state
        if log is not None and st is not None:
            log.writerow([f"{now:.4f}", state, *[f"{x:.5f}" for x in st[0]], *[f"{x:.4f}" for x in st[1]],
                          *[f"{np.degrees(x):.3f}" for x in delta]])
        if sim is not None:
            e_true, h_true, _ = sim.truth()
            trace.append((now - t_state, np.linalg.norm(e_true)))
            fell = h_true < -0.01 or np.linalg.norm(e_true) > 0.09
            if fell or now - t_state > a.sim_seconds:
                tr = np.array(trace)
                inside = tr[:, 1] < 0.01
                settle = next((tr[i, 0] for i in range(len(tr)) if inside[i:].all()), np.nan)
                results.append({"fell": fell, "settle_s": settle, "final_mm": 1000 * tr[-50:, 1].mean(),
                                "start_mm": 1000 * tr[0, 1]})
                print(f"   -> {'FELL OFF' if fell else 'ok'}: settled after {settle:.2f} s, final {1000 * tr[-50:, 1].mean():.1f} mm")
                ep += 1
                if ep >= a.episodes:
                    return results
                trace = []
                off = rng.uniform(0.0, a.sim_max_offset) * np.array([np.cos(th := rng.uniform(0, 2 * np.pi)), np.sin(th)])
                sim.place_ball(off)
                state, t_state, last_seen = "run", now_fn(), now_fn()
                ctrl.reset()
                print(f"episode {ep + 1}: ball placed at ({100 * off[0]:+.1f}, {100 * off[1]:+.1f}) cm")
        elif st is not None and now - t_print > 0.5:
            t_print = now
            e, v = st
            print(f"  [{state}] offset ({1000 * e[0]:+6.1f}, {1000 * e[1]:+6.1f}) mm |v| {100 * np.linalg.norm(v):4.1f} cm/s "
                  f"tilt cmd ({np.degrees(delta[0]):+.2f}, {np.degrees(delta[1]):+.2f}) deg | wrist "
                  f"{100 * wr.n_found / max(wr.n_msgs, 1):.0f}% found", flush=True)


def apply_servo(arm, vel_ff: bool, kd, smooth: bool = True) -> None:
    arm.vel_ff = bool(vel_ff)
    if hasattr(arm, "smooth"):
        if smooth and not arm.smooth:
            _, q_now, _ = arm.state()
            arm._player.buf.clear()
        arm.smooth = bool(smooth)
    if hasattr(arm, "set_kd"):
        arm.set_kd(kd)
    else:
        arm.kd = np.asarray(kd, float).copy()


def wrist_kd(a) -> np.ndarray:
    kd = spec.MIT_KD.copy()
    if a.wrist_kd is not None:
        kd[J4] = kd[J6] = a.wrist_kd
    return kd


def step_test(arm, a) -> None:
    """Wrist step responses at the catch pose: how fast does the paddle follow a tilt command?"""
    step = np.radians(a.step_deg)
    configs = [("SDK gains, no velocity feed-forward (as before)", False, spec.MIT_KD),
               ("velocity feed-forward, SDK kd", True, spec.MIT_KD)]
    if a.wrist_kd is not None:
        configs.append((f"velocity feed-forward + wrist kd {a.wrist_kd:g}", True, wrist_kd(a)))
    print(f"\nstep test: joint4 and joint6, +-{a.step_deg:g} deg steps at the catch pose")
    print(f"{'setting':50s} {'joint':>6} {'t10 ms':>7} {'t50 ms':>7} {'t90 ms':>7} {'overshoot':>9} {'final err deg':>13}")
    res = []
    q0 = Q_BASE.copy()
    for name, ff, kd in configs:
        apply_servo(arm, ff, kd)
        for _ in range(int(0.5 / spec.CONTROL_DT)):
            arm.command(q0)
            arm.tick()
        for j, jn in ((J4, "j4"), (J6, "j6")):
            stats = []
            for sgn in (+1, -1):
                q_from = q0.copy() if sgn > 0 else q0 + np.eye(6)[j] * step
                q_to = q0 + np.eye(6)[j] * step if sgn > 0 else q0.copy()
                arm.start_recording()
                for _ in range(int(0.6 / spec.CONTROL_DT)):
                    arm.command(q_to)
                    arm.tick()
                rows = np.array(arm.stop_recording())
                if len(rows) < 10:
                    continue
                t = rows[:, 0] - rows[0, 0]
                q = rows[:, 7 + j]
                q_ss = np.mean(q[t > t[-1] - 0.1])  # measured end (under gravity the PD sags a little)
                frac = (q - q[0]) / (q_ss - q[0]) if abs(q_ss - q[0]) > 1e-4 else np.zeros_like(q)
                cross = lambda x: next((1000 * t[i] for i in range(len(t)) if frac[i] >= x), np.nan)  # noqa: E731
                fin = np.degrees(np.mean(q[t > t[-1] - 0.1]) - q_to[j])
                stats.append((cross(0.1), cross(0.5), cross(0.9), max(0.0, frac.max() - 1.0), fin))
            if stats:
                s_ = np.nanmean(np.array(stats), axis=0)
                res.append((name, jn, *s_))
                print(f"{name:50s} {jn:>6} {s_[0]:7.0f} {s_[1]:7.0f} {s_[2]:7.0f} {100 * s_[3]:8.0f}% {s_[4]:+13.2f}", flush=True)
    apply_servo(arm, False, spec.MIT_KD)
    return res


def save_level(a, ctrl) -> None:
    """Keep the learned IMU-vs-true-level correction for the next run (only after real balancing)."""
    if ctrl is None or not np.any(ctrl.integ):
        return
    if getattr(ctrl, "settled_s", 0.0) < 3.0:
        print("level correction NOT saved (the ball never stayed at the center for 3 s)")
        return
    a.level_file.parent.mkdir(parents=True, exist_ok=True)
    a.level_file.write_text(json.dumps({"integral": ctrl.integ.tolist(), "bias_deg": ctrl.level_bias_deg().tolist(),
                                        "saved": time.strftime("%Y-%m-%d %H:%M:%S")}))
    print(f"learned level correction {np.round(ctrl.level_bias_deg(), 2)} deg saved to {a.level_file}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mujoco", "real"], default="mujoco")
    ap.add_argument("--udp-port", type=int, default=9870)
    ap.add_argument("--ball-source", choices=["d435", "both", "wrist"], default="d435",
                    help="both = also the wrist camera (tools/wrist_ball_cam.py --udp 127.0.0.1:9873), calibrated "
                         "automatically from the D435i while balancing; it fills the D435i's gaps")
    ap.add_argument("--wrist-udp-port", type=int, default=9873)
    ap.add_argument("--wrist-set-center", action="store_true",
                    help="wrist mode: before balancing, put the ball on the centre mark -> new reference (saved)")
    ap.add_argument("--wrist-q-acc", type=float, default=0.3,
                    help="wrist mode: filter process noise (m/s^2): smaller = smoother velocity, slower to react")
    ap.add_argument("--wrist-sigma-mm", type=float, default=6.0,
                    help="wrist mode: measurement noise the filter assumes (mm): larger = smoother, slower")
    ap.add_argument("--wrist-axis-check", action="store_true",
                    help="wrist mode: verify the image axes with two small tilt doublets before balancing")
    ap.add_argument("--wrist-extra-delay-ms", type=float, default=0.0,
                    help="wrist mode: extra actuation delay assumed by the filter (30 fps camera)")
    ap.add_argument("--friction-ff", type=float, default=0.7,
                    help="joint friction compensation torque, x the identified values (real/drivers.py); 0 = off")
    ap.add_argument("--kp", type=float, default=6.0)
    ap.add_argument("--kd", type=float, default=4.0)
    ap.add_argument("--ki", type=float, default=3.0)
    ap.add_argument("--max-tilt", type=float, default=8.0, help="deg from level")
    ap.add_argument("--act-delay-ms", type=float, default=40.0, help="command -> paddle tilt delay assumed by the filter")
    ap.add_argument("--calib-step-deg", type=float, default=3.0)
    ap.add_argument("--max-joint-speed", type=float, default=1.5, help="rad/s cap on the commanded joint targets")
    ap.add_argument("--zero-tol", type=float, default=0.15)
    ap.add_argument("--vel-ff", action=argparse.BooleanOptionalAction, default=True,
                    help="send the setpoint velocity with every MIT command (default on; --no-vel-ff = as before)")
    ap.add_argument("--wrist-kd", type=float, default=None, help="MIT kd of joint4 and joint6 (SDK: 5 / 4)")
    ap.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True,
                    help="spline playback of the joint targets in the 200 Hz motor loop (default on)")
    ap.add_argument("--step-test", action="store_true", help="only measure the wrist step response, then stop")
    ap.add_argument("--step-deg", type=float, default=3.0)
    ap.add_argument("--yes", action="store_true", help="mujoco only: no confirmations")
    ap.add_argument("--log", type=Path, default=None, help="CSV of the balancing (default logs/balance/...)")
    ap.add_argument("--level-file", type=Path, default=ROOT / "logs" / "balance" / "level_correction.json",
                    help="learned camera-IMU-vs-true-level correction, loaded at start and saved at exit (real)")
    ap.add_argument("--no-level-file", action="store_true")
    g = ap.add_argument_group("mujoco test")
    g.add_argument("--episodes", type=int, default=8)
    g.add_argument("--sim-seconds", type=float, default=8.0)
    g.add_argument("--sim-max-offset", type=float, default=0.055, help="m, ball put up to this far from the center")
    g.add_argument("--sim-drop-height", type=float, default=0.0,
                   help="m, drop the ball from this height above the paddle instead of placing it")
    g.add_argument("--sim-latency-ms", type=float, default=25.0)
    g.add_argument("--sim-cmd-delay-ms", type=float, default=10.0)
    g.add_argument("--sim-ball-noise-mm", type=float, default=0.8)
    g.add_argument("--sim-camera-yaw-deg", type=float, default=35.0)
    g.add_argument("--sim-zero-error-deg", type=float, default=5.0)
    g.add_argument("--sim-joint-friction", type=float, default=0.3)
    g.add_argument("--sim-imu-error-deg", type=float, default=0.0, help="error of the camera's gravity direction")
    g.add_argument("--sim-phantom", action="store_true", help="a static ball look-alike on the face (screw hole)")
    g.add_argument("--sim-wrist-latency-ms", type=float, default=60.0)
    g.add_argument("--sim-wrist-flip-x", action="store_true", help="test: the wrist image x axis the other way round")
    g.add_argument("--sim-wrist-noise-px", type=float, default=1.0, help="wrist detection noise (px)")
    g.add_argument("--sim-wrist-stamp-error-ms", type=float, default=0.0,
                   help="test: wrist timestamps this much too NEW (real latency under-estimated)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--viewer", action="store_true")
    a = ap.parse_args()

    def ask(prompt: str) -> bool:
        if a.backend == "mujoco" and a.yes:
            print(prompt, "[auto yes]")
            return True
        try:
            return input(f"{prompt} [type yes] ").strip().lower() == "yes"
        except EOFError:
            return False

    a.ask_fn = ask
    sim = None
    if a.backend == "mujoco":
        sim = SimRig(a)
        arm, src, now_fn = sim, sim, (lambda: sim.d.time)
    else:
        from drivers import RealRebotDriver

        arm = RealRebotDriver(hw_yaml=str(ARM_ONLY_YAML), max_joint_speed=a.max_joint_speed)
        src, now_fn = VisionUDP(a.udp_port), time.time
    arm.fric_scale = a.friction_ff
    vis = Vision(src, now_fn)
    log_path = a.log or ROOT / "logs" / "balance" / f"balance_{a.backend}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flog = open(log_path, "w", newline="")
    log = csv.writer(flog)
    log.writerow(["t", "state", "ex", "ey", "vx", "vy", "tilt_cmd_x_deg", "tilt_cmd_y_deg"])
    arm.start()
    started = True
    try:
        _, q0, _ = arm.state()
        print(f"start pose {np.round(q0, 3)} rad")
        if a.backend == "real" and np.any(np.abs(q0) > a.zero_tol):
            print(f"REFUSING: the arm is not at the zero pose (|q| > {a.zero_tol} rad). Put it back and run again.")
            return
        if not ask("move slowly (0.3 rad/s) to the catch pose? Keep a hand on the emergency stop."):
            return
        arm.ramp_to(Q_BASE, max_vel=0.3)
        if a.step_test:
            if not ask(f"step test: joint4 / joint6 move +-{a.step_deg:g} deg, several times. Start?"):
                return
            step_test(arm, a)
            return
        apply_servo(arm, a.vel_ff, wrist_kd(a), smooth=a.smooth)
        print(f"servo: velocity feed-forward {'ON' if a.vel_ff else 'off'}, kd {np.round(wrist_kd(a), 2).tolist()}")
        J, q_level = calibrate(arm, vis, Q_BASE, np.radians(a.calib_step_deg), ask)
        if not ask("start balancing? (put the ball on the paddle afterwards)"):
            return
        if a.ball_source == "wrist":
            wsrc = sim if sim is not None else VisionUDP(a.wrist_udp_port)
            wr = WristPrimary(wsrc, None if sim is not None else ROOT / "logs" / "camera" / "wrist_face.json",
                              ref_px=SimRig.SIM_REF if sim is not None else None)
            res = balance_wrist(arm, vis, wr, q_level, a, sim, log, J_cam=J if sim is None else None)
        else:
            res = balance(arm, vis, J, q_level, a, sim, log)
        if res:
            fell = sum(r["fell"] for r in res)
            st = [r["settle_s"] for r in res if not r["fell"]]
            print(f"\n{len(res)} episodes: {len(res) - fell} kept on the paddle, settle time (to < 1 cm) median "
                  f"{np.nanmedian(st) if st else float('nan'):.2f} s, final offset median "
                  f"{np.median([r['final_mm'] for r in res if not r['fell']] or [np.nan]):.1f} mm")
    except KeyboardInterrupt:
        print("\nCtrl+C")
    finally:
        flog.close()
        if a.backend == "real" and not a.no_level_file:
            save_level(a, getattr(balance, "ctrl", None))
        print("log:", log_path)
        if started:
            if a.backend == "real":
                arm.shutdown()  # slow move to zero, disable
            else:
                arm.shutdown()


if __name__ == "__main__":
    main()
