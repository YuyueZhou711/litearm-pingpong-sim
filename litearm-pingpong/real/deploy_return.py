#!/usr/bin/env python3
"""Lob rally (spec.RETURN, docs/demo3_table_tennis.md): the player lobs the ball from 1.5-2 m in front, the policy meets
it with the face-up paddle tilted toward the player and sends it back. MuJoCo and the real arm run the SAME code.

    # MuJoCo: the player's lobs with drag / spin, the side D435i as measured (frustum, noise along its ray, latency)
    python real/deploy_return.py --backend mujoco --policy deploy/policies/X.npz --balls 30
    # real arm: tools/ball_stream.py --volume return running in another terminal
    python real/deploy_return.py --backend real --policy deploy/policies/X.npz --mode shadow   # arm still
    python real/deploy_return.py --backend real --policy deploy/policies/X.npz                 # rally
    # real arm, NO ball and no camera: a phantom lob (training distribution) the arm really strokes at
    python real/deploy_return.py --backend real --policy deploy/policies/X.npz --phantom --balls 3

Per ball: hold the ready pose; the policy starts when the filter has seen the ball (2 frames) coming toward the robot;
it stops (smoothly back to the ready pose) once the ball touched the paddle (+0.1 s), passed it, or was lost.
v4 policies (spec.RETURN_V4, chosen by "v4" in the policy's name or --spec v4): the policy starts only if the filter's
predicted path comes within SKIP_MARGIN of the safe hitting zone, judged ONCE when the ball is first tracked (else the
arm stays at the ready pose for this ball: "skipped"; deciding later would start the policy late, on states training
never had: the one MuJoCo safety stop of v4 it4200);
a joint target whose paddle centre is outside the motion zone is never sent (the previous one stays: the same wall as
in training), and a stroke is aborted (back to the ready pose) if the paddle itself gets MOTION_STOP outside. The
observation is built exactly as in training (25 numbers): joint angles as the policy believes them (q + the joint
leveling offset d) relative to the ready pose, joint velocities, the ball filter's (p, v, seen), the last raw action.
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
from deploy_bounce import CAL_FILE, J4, Model  # noqa: E402

from rebot_lab import spec  # noqa: E402
from rebot_lab.perception.return_kf import ReturnBallKF  # noqa: E402
from rebot_lab.policy_io import EmaJointTargets, NumpyMLPPolicy  # noqa: E402

R = spec.RETURN  # main() switches to spec.RETURN_V4 for a v4 policy
READY = R.DEFAULT_JOINT_POS.copy()
CORRIDOR = ((0.20, 1.20), (-0.50, 0.70), (0.03, 1.40))  # plausible ball positions (base frame; player at 1.0-1.4 m)
SKIP_MARGIN = 0.15  # m: v4 plays a ball whose predicted path (at the first track) comes this close to the hit zone


def sector_out(p, zone) -> float:
    """How far (m) p is outside a cylindrical sector {"r", "phi_deg", "z"} (0 inside) -- as training's sector_out_dist."""
    r, phi = np.hypot(p[0], p[1]), abs(np.arctan2(p[1], p[0]))
    dr = max(zone["r"][0] - r, r - zone["r"][1], 0.0)
    dz = max(zone["z"][0] - p[2], p[2] - zone["z"][1], 0.0)
    da = r * max(phi - np.radians(zone["phi_deg"]), 0.0)
    return float(np.sqrt(dr * dr + dz * dz + da * da))


def path_out(p, v, zone, offset=(0.0, 0.0, 0.0), g=9.6, k=0.13, t_max=1.2, dt=0.005) -> float:
    """Closest the free-flight path from (p, v) (gravity, drag) comes to the zone (m, 0 = through it); the ball centre
    is tested at p - offset (the zone is for the paddle centre)."""
    p, v, best, off = np.array(p, float), np.array(v, float), 1e9, np.asarray(offset, float)
    for _ in range(int(t_max / dt)):
        best = min(best, sector_out(p - off, zone))
        if best == 0.0 or p[2] < 0.02 or p[0] < -0.1:
            break
        a = -k * np.linalg.norm(v) * v
        a[2] -= g
        v = v + a * dt
        p = p + v * dt
    return best


# MuJoCo: the player's lob and the air forces (same model as the training's mdp/table_tennis.py)
def _accel(v, w, k, km, g):
    a = -k * np.linalg.norm(v) * v + km * np.cross(w, v)
    a[2] -= g
    return a


def make_shot(rng, aim_y=None, aim_z=None, flight_t=None):
    """aim_y / aim_z: (lo, hi) base-frame y / z where the ball crosses the ready face's x; flight_t: (lo, hi) s.
    None = the training range."""
    U = lambda r: rng.uniform(*r)  # noqa: E731
    rf = np.array(R.READY_FACE)
    p0 = np.array([U(R.SPAWN_X), U(R.SPAWN_Y), rf[2] + U(R.SPAWN_DZ)])
    aim = np.array([rf[0], U(aim_y) if aim_y is not None else rf[1] + U(R.AIM_DY),
                    U(aim_z) if aim_z is not None else rf[2] + U(R.AIM_DZ)])
    k, km, g = U(R.DRAG_K), U(R.MAGNUS_K), U(R.GRAVITY_EFF)
    w = np.array([U((-0.3, 0.3)), U((-1.0, 1.0)), U((-0.5, 0.5))]) * R.SPIN_MAX
    T = U(flight_t if flight_t is not None else R.FLIGHT_T)
    v0 = (aim - p0) / T
    v0[2] += 0.5 * g * T
    for _ in range(4):  # shooting with the full air model
        p, v, t = p0.copy(), v0.copy(), 0.0
        while p[0] > aim[0] and t < 1.5:
            a = _accel(v, w, k, km, g)
            v1 = v + a * 0.002
            p1 = p + 0.5 * (v + v1) * 0.002
            if p1[0] <= aim[0]:
                f = (p[0] - aim[0]) / max(p[0] - p1[0], 1e-9)
                p, t = p + f * (p1 - p), t + f * 0.002
                break
            p, v, t = p1, v1, t + 0.002
        v0[1:] -= (p - aim)[1:] / max(t, 0.1)
    return {"p0": p0, "v0": v0, "w": w, "k": k, "km": km, "g": g, "aim": aim, "T": T}


def make_shot_zone(rng, kinds=None, flight=None):
    """The training's shot mix (spec.RETURN_V4.SHOT_MIX): frontal / anywhere in the hit zone / just outside / out.
    kinds: only these kinds (e.g. (0,) = frontal); flight: (lo, hi) s instead of the training range."""
    U = lambda r: rng.uniform(*r)  # noqa: E731
    Z = R.HIT_ZONE
    mix = np.array(R.SHOT_MIX, float)
    if kinds is not None:
        mix = np.array([m if i in kinds else 0.0 for i, m in enumerate(mix)])
    kind = int(rng.choice(4, p=mix / mix.sum()))
    r, phi = U(Z["r"]), np.radians(U((-Z["phi_deg"], Z["phi_deg"])))
    aim = np.array([r * np.cos(phi), r * np.sin(phi), U(Z["z"])])
    if kind == 0:
        y = R.READY_FACE[1] + U((-R.FRONTAL_DY, R.FRONTAL_DY))
        aim[:2] = [np.sqrt(max(r * r - y * y, 0.0)), y]
    elif kind >= 2:
        dd = U(R.OUT_NEAR if kind == 2 else R.OUT_FAR)
        side = int(rng.integers(6))
        if side < 2:
            r = max(Z["r"][0] - dd if side == 0 else Z["r"][1] + dd, 0.05)
        elif side < 4:
            phi = (1 if rng.random() < 0.5 else -1) * (np.radians(Z["phi_deg"]) + dd / r)
        z = aim[2] if side < 4 else max(Z["z"][0] - dd if side == 4 else Z["z"][1] + dd, 0.04)
        aim = np.array([r * np.cos(phi), r * np.sin(phi), z])
    aim = aim + np.array(R.BALL_OFFSET)  # the zone is for the paddle centre
    rf = np.array(R.READY_FACE)
    p0 = np.array([U(R.SPAWN_X), U(R.SPAWN_Y), rf[2] + U(R.SPAWN_DZ)])
    k, km, g = U(R.DRAG_K), U(R.MAGNUS_K), U(R.GRAVITY_EFF)
    w = np.array([U((-0.4, 0.4)), U((-1.0, 1.0)), U((-0.6, 0.6))]) * R.SPIN_MAX * rng.random()
    T = U(flight if flight is not None else R.FLIGHT_T)
    v0 = (aim - p0) / T
    v0[2] += 0.5 * g * T
    for _ in range(4):  # shooting with the full air model, at the aim point's x
        p, v, t = p0.copy(), v0.copy(), 0.0
        while p[0] > aim[0] and t < 1.6:
            a = _accel(v, w, k, km, g)
            v1 = v + a * 0.002
            p1 = p + 0.5 * (v + v1) * 0.002
            if p1[0] <= aim[0]:
                f = (p[0] - aim[0]) / max(p[0] - p1[0], 1e-9)
                p, t = p + f * (p1 - p), t + f * 0.002
                break
            p, v, t = p1, v1, t + 0.002
        v0[1:] -= (p - aim)[1:] / max(t, 0.1)
    shot = {"p0": p0, "v0": v0, "w": w, "k": k, "km": km, "g": g}
    play = shot_plays(shot)  # the label: does the true path cross the hit zone (as training)
    return {"p0": p0, "v0": v0, "w": w, "k": k, "km": km, "g": g, "aim": aim, "kind": kind, "play": play, "T": T,
            "target": np.array([p0[0], p0[1], R.TARGET_Z])}


def shot_plays(shot) -> bool:
    """Label of any shot: its true path (drag, spin) crosses the hit zone."""
    p, v = shot["p0"].copy(), shot["v0"].copy()
    for _ in range(800):
        a = _accel(v, shot["w"], shot["k"], shot["km"], shot["g"])
        v1 = v + a * 0.002
        p = p + 0.5 * (v + v1) * 0.002
        v = v1
        if p[2] < 0.02 or p[0] < -0.2:
            return False
        if sector_out(p - np.array(R.BALL_OFFSET), R.HIT_ZONE) == 0.0:
            return True
    return False


def air_forces(sim, shot):
    m = sim.m
    bid = m.body("ball").id
    mass = float(m.body_mass[bid])

    def pre_step():
        v = sim.d.qvel[sim.bv:sim.bv + 3]
        w = sim.d.xmat[bid].reshape(3, 3) @ sim.d.qvel[sim.bv + 3:sim.bv + 6]  # free joint: body-frame angular velocity
        a = _accel(v, w, shot["k"], shot["km"], shot["g"])
        a[2] += 9.81  # MuJoCo applies 9.81: only the rest
        sim.d.xfrc_applied[bid, :3] = mass * a
    return pre_step


def launch(sim, shot):
    if hasattr(sim, "video_on"):
        sim.video_on = True
        sim.video_events.append(sim.video_frames)
    sim.d.qpos[sim.bq:sim.bq + 7] = [*shot["p0"], 1, 0, 0, 0]
    sim.d.qvel[sim.bv:sim.bv + 3] = shot["v0"]
    sim.d.qvel[sim.bv + 3:sim.bv + 6] = shot["w"]  # identity orientation: body frame = world frame
    # the bounce scene gives the ball a little joint damping as its only air drag; here the air forces are applied in
    # full (air_forces): without this the drag counted twice -- the lob arrived 7-12 cm lower and ~40 ms late
    sim.m.dof_damping[sim.bv:sim.bv + 6] = 0.0
    sim.pre_step = air_forces(sim, shot)


class Rally:
    def __init__(self, arm, src, now_fn, policy, model: Model, d, a, log=None):
        self.arm, self.src, self.now, self.policy, self.model, self.d, self.a, self.log = arm, src, now_fn, policy, model, d, a, log
        self.ema = EmaJointTargets(R.JOINT_LIMITS, R.EMA_ALPHA)
        self.kf = ReturnBallKF(meas_std=R.OBS_MEAS_STD, q_acc=R.OBS_Q_ACC, v_prior=R.OBS_V_PRIOR,
                               v_prior_std=R.OBS_V_PRIOR_STD, ready_face=R.READY_FACE, gate=R.OBS_GATE)
        self.safety_stop = None  # reason, once the watchdog fired
        self.meas_log = None  # csv writer: every camera measurement (t_meas, t_now, phase, x, y, z, accepted by the filter)
        self.phase = "wait"
        self.last_meas = -1e9
        self.first_meas = None  # time of the first accepted frame of this ball

    def state_q(self):
        _, q, dq = self.arm.state()
        return q + self.d, dq

    def hold(self, q_virtual, seconds: float, sim=None, judge=None):
        t_end = self.now() + seconds
        while self.now() < t_end:
            self.arm.command(q_virtual - self.d)
            self.arm.tick()
            self.read_camera()
            if judge is not None:
                judge()

    def read_camera(self) -> int:
        n = 0
        for m in self.src.messages(self.now()):
            if "ball_base" not in m:
                continue
            t, p = float(m["t"]), np.asarray(m["ball_base"], float)
            if self.now() - t > 0.15 or not all(lo < x < hi for x, (lo, hi) in zip(p, CORRIDOR)):
                continue
            ok = self.kf.measure(t, p)  # the filter gates outliers itself (as in training)
            if self.meas_log is not None:
                self.meas_log.writerow([f"{t:.4f}", f"{self.now():.4f}", self.phase, *np.round(p, 4), int(ok)])
            if ok:
                self.last_meas = max(self.last_meas, t)
                if self.first_meas is None:
                    self.first_meas = t
                n += 1
        return n

    def ball(self, shadow: bool, sim=None, judge=None, max_wait: float = 60.0) -> dict:
        """One ball: wait (ready pose) -> policy -> back to the ready pose. Returns what happened."""
        now = self.now
        self.kf.reset()
        self.first_meas = None
        self.phase = "wait"
        self.src.messages(now())  # drop old frames
        t0 = now()
        seen_coming, min_out = False, np.inf  # v4: a ball came, how close its predicted path got to the hit zone
        # ---- wait: ready pose until the filter sees a ball coming
        while True:
            self.arm.command(READY - self.d)
            self.arm.tick()
            self.read_camera()
            if judge is not None:
                judge()
            if self.kf.n >= 3 and now() - self.last_meas < 0.1:  # 3 consistent frames
                pk, v = self.kf.state_at(now())
                if v[0] < -0.3 and np.linalg.norm(v) < 6.0:  # coming toward the robot, at a plausible speed
                    if not hasattr(R, "HIT_ZONE"):
                        break
                    # play it only if its predicted path comes near the safe hitting zone (decided once)
                    if not seen_coming:
                        seen_coming = True
                        min_out = path_out(pk, v, R.HIT_ZONE, R.BALL_OFFSET, g=self.kf.g)
                    if min_out <= SKIP_MARGIN:
                        break
            if seen_coming and (now() - self.last_meas > 0.3 or self.kf.state_at(now())[0][0] < 0.25):
                return {"result": "skipped (path outside the hit zone)", "skipped": True, "path_out": min_out}
            if now() - t0 > max_wait:
                return {"result": "no ball"}
        # ---- the policy
        self.phase = "policy"
        qv, _ = self.state_q()
        self.ema.reset(qv)
        t_run, t_touch, why = now(), None, "time"
        n_lag, stats = 0, {"max_dq": np.zeros(6), "c": [], "max_lag": np.zeros(6)}
        aborted, wall_hits, last_ok = None, 0, self.ema.prev_target.copy()
        while now() - t_run < 1.5:
            qv, dq = self.state_q()
            # ---- watchdog: a joint far behind its command (motor fault / blocked)
            # or too fast -> stop the stroke, back to the ready pose slowly, end the session
            stats["max_dq"] = np.maximum(stats["max_dq"], np.abs(dq))
            stats["c"].append(self.model.paddle(qv)[0])
            sent = getattr(self.arm, "_sent", None)
            err = (sent + self.d) - qv if sent is not None else np.zeros(6)
            lag = np.abs(err)
            stats["max_lag"] = np.maximum(stats["max_lag"], lag)
            # lost control = far behind AND moving away from the command (e.g. J4 99 deg behind and
            # falling), or very far behind. A fast normal stroke lags ~30 deg on J4 while catching up (MuJoCo)
            away = (lag > np.radians(20)) & (err * dq < 0)
            n_lag = n_lag + 1 if np.any(away) or np.any(lag > np.radians(50)) else 0
            if n_lag >= 3 or np.any(np.abs(dq) > 6.0):
                j = int(np.argmax(lag if n_lag >= 3 else np.abs(dq)))
                self.safety_stop = (f"joint {j + 1} {np.degrees(lag[j]):.0f} deg behind its command and not following"
                                    if n_lag >= 3 else f"joint {j + 1} at {abs(dq[j]):.1f} rad/s")
                why = "SAFETY STOP: " + self.safety_stop
                break
            ball7 = self.kf.observe(now())
            obs = np.concatenate([qv - READY, dq, ball7, self.ema.last_raw]).astype(np.float32)
            raw = self.policy(obs)
            target = self.ema(raw)
            if hasattr(R, "MOTION_ZONE"):  # v4: the wall -- a target out of the motion zone is not taken (= training)
                if sector_out(self.model.paddle(target)[0], R.MOTION_ZONE) > 0.0:
                    target = last_ok.copy()
                    self.ema.prev_target = last_ok.copy()
                    wall_hits += 1
                last_ok = target.copy()
                out_m = sector_out(self.model.paddle(qv)[0], R.MOTION_ZONE)
                if out_m > R.MOTION_STOP:  # the paddle itself out (overshoot): stop the stroke (training ends there)
                    aborted = f"paddle {100 * out_m:.0f} cm outside the motion zone"
                    why = "ABORT: " + aborted
                    break
            self.arm.command((READY if shadow else target) - self.d)
            if self.log is not None:
                pt = getattr(self.src, "p_true", None)
                pt = [np.nan] * 3 if pt is None else np.round(pt, 4).tolist()
                self.log.writerow([f"{now():.4f}", int(shadow), *np.round(qv, 4), *np.round(target, 4), *np.round(ball7, 4),
                                   *np.round(raw, 3), *np.round(dq, 3), *pt])
            self.arm.tick()
            self.read_camera()
            if judge is not None:
                judge()
            # end of the stroke: touched (+0.1 s follow-through), passed, lost
            c, n = self.model.paddle(qv)
            p, v = self.kf.state_at(now())
            dn = float(n @ (p - c)) - spec.BOUNCE.BALL_RADIUS
            lat = float(np.linalg.norm((p - c) - (n @ (p - c)) * n))
            if t_touch is None and dn < 0.03 and lat < R.PADDLE_RADIUS + 0.02:
                t_touch = now()
            if t_touch is not None and now() - t_touch > 0.10:
                why = "touched"
                break
            if p[0] < c[0] - 0.03 or dn < -0.03 or p[2] < 0.05:  # behind / under the face: done (the policy
                why = "passed"                                    # never saw these states; the real arm twisted there)
                break
            if np.any(np.abs(raw) > 5.0):  # far outside what training produced (p95 2.4): the policy is guessing
                self.safety_stop = f"policy output out of range (raw {np.round(raw, 1).tolist()})"
                why = "SAFETY STOP: " + self.safety_stop
                break
            if now() - self.last_meas > 0.3:
                why = "lost (camera)"
                break
        # ---- back to the ready pose (smooth), keep simulating / reading
        self.phase = "back"
        q_from = self.arm._target.copy()
        for i in range(1, 26):
            u = i / 25
            self.arm.command(q_from + (READY - self.d - q_from) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5))
            self.arm.tick()
            self.read_camera()
            if judge is not None:
                judge()
        C = np.array(stats["c"]) if len(stats["c"]) > 2 else None
        acc = float(np.max(np.linalg.norm(np.diff(C, 2, axis=0), axis=1)) / 0.02 ** 2) if C is not None else 0.0
        if self.safety_stop is not None and self.a.backend == "real":
            self.arm.ramp_to(READY - self.d, max_vel=0.3)
        c_ready = self.model.paddle(READY)[0]
        move = float(np.max(np.linalg.norm(C - c_ready, axis=1))) if C is not None else 0.0
        return {"result": why, "run_s": now() - t_run, "max_dq": stats["max_dq"], "paddle_acc": acc,
                "max_lag_deg": np.degrees(stats["max_lag"]), "aborted": aborted, "max_move": move, "wall_hits": wall_hits,
                "t_start": t_run}


class SimJudge:
    """MuJoCo only: what really happened to the ball (true state): touched the paddle, where it crossed the player's
    plane x = TARGET[0] and the training's score for it."""

    def __init__(self, sim, model: Model, d, target=None):
        self.sim, self.model, self.d = sim, model, d
        self.target = np.array(R.TARGET if target is None else target, float)
        self.reset()

    def reset(self):
        self.hit, self.score, self.cross, self.done, self.prev_vn = False, 0.0, None, False, 0.0

    def __call__(self):
        if self.done:
            return
        s = self.sim
        p, v = s.d.qpos[s.bq:s.bq + 3].copy(), s.d.qvel[s.bv:s.bv + 3].copy()
        c, n = self.model.paddle(s.d.qpos[s.qadr] - s.q_off + self.d)
        dn, vn = float(n @ (p - c)) - spec.BOUNCE.BALL_RADIUS, float(n @ v)
        if not self.hit and dn < 0.05 and self.prev_vn < -0.2 and vn > 0.2:
            self.hit = True
        self.prev_vn = vn
        if self.hit and p[0] >= self.target[0]:
            self.cross = p.copy()
            d2 = (p[1] - self.target[1]) ** 2 + (p[2] - self.target[2]) ** 2
            self.score = float(np.exp(-d2 / (2 * R.TARGET_STD ** 2)))
            self.done = True
        elif p[2] < 0.03 or (not self.hit and p[0] < c[0] - 0.15):
            self.done = True


class PhantomBall:
    """No real ball, no camera: a lob from the training's shot distribution flies in software (drag, spin, effective
    g), the side D435i is imitated (calibrated frustum of both infrared images, 90 fps, latency, noise mostly along its
    viewing ray) and the ball bounces off the REAL paddle (forward kinematics of the measured joints + leveling offset,
    restitution e, the paddle's own velocity). The policy and the arm run exactly as with a real ball -- the strokes
    are real, only the ball is not. Also the judge: hit, where the return crosses the player's plane, the score.
    p_true / hits: the phantom's true state and contacts (logged)."""

    def __init__(self, arm, model, d, ir, now_fn, rng, latency=0.015, e=0.8, ray_noise=0.010, lat_noise=0.0015,
                 fps=90.0, margin=20.0):
        self.arm, self.model, self.d, self.now, self.rng = arm, model, d, now_fn, rng
        self.Rc, self.tc = np.array(ir["R_cam_from_base"], float), np.array(ir["t_cam_from_base"], float)
        K = np.array(ir["K"], float)
        self.fx, self.fy, self.cx, self.cy, self.B = K[0, 0], K[1, 1], K[0, 2], K[1, 2], float(ir["baseline_m"])
        self.cam_pos = -self.Rc.T @ self.tc
        self.latency, self.e, self.ray_noise, self.lat_noise, self.fps, self.margin = latency, e, ray_noise, lat_noise, fps, margin
        self.p_true = None
        self.done = True

    def start(self, shot):
        self.shot = shot
        self.p, self.v = shot["p0"].astype(float).copy(), shot["v0"].astype(float).copy()
        self.w, self.k, self.km, self.g = shot["w"], shot["k"], shot["km"], shot["g"]
        self.target = np.array(shot.get("target", R.TARGET), float)
        self.t = self.t_frame = self.t0 = self.now()
        self.pending, self.hits = [], []
        self.hit, self.score, self.cross, self.done, self.landed = False, 0.0, None, False, False
        self.prev = self._paddle()
        self.p_true = self.p.copy()

    def _paddle(self):
        _, q, _ = self.arm.state()
        c, n = self.model.paddle(q + self.d)
        return self.now(), c, n

    def _visible(self, p):
        pc = self.Rc @ p + self.tc
        if pc[2] < 0.15:
            return False
        u, v = self.fx * pc[0] / pc[2] + self.cx, self.fy * pc[1] / pc[2] + self.cy
        uR, m = u - self.fx * self.B / pc[2], self.margin
        return m < u < 848 - m and m < uR < 848 - m and m < v < 480 - m

    def advance(self, now):
        t1, c1, n1 = self._paddle()
        t0, c0, n0 = self.prev
        vp = (c1 - c0) / max(t1 - t0, 1e-3)  # paddle centre velocity over the last control period
        while self.t < now - 1e-9 and not self.landed:
            dt = min(0.002, now - self.t)
            s = float(np.clip((self.t + dt - t0) / max(t1 - t0, 1e-3), 0.0, 1.0))
            c, n = c0 + s * (c1 - c0), n0 + s * (n1 - n0)
            n = n / np.linalg.norm(n)
            a = _accel(self.v, self.w, self.k, self.km, self.g)
            v1 = self.v + a * dt
            self.p = self.p + 0.5 * (self.v + v1) * dt
            self.v = v1
            self.t += dt
            rel = self.p - c
            dn = float(n @ rel) - spec.BOUNCE.BALL_RADIUS
            lat = float(np.linalg.norm(rel - (n @ rel) * n))
            vrel = self.v - vp
            if dn < 0.0 and dn > -0.03 and lat < R.PADDLE_RADIUS + 0.005 and float(vrel @ n) < 0.0:
                vn = float(vrel @ n)
                self.v = vp + vrel - (1.0 + self.e) * vn * n  # tangential kept (light rubber-less PLA face)
                self.p = self.p - dn * n
                self.hit = True
                self.hits.append({"t": self.t - self.t0, "lat_mm": 1000 * lat, "v_in_n": vn, "v_paddle": vp.tolist(),
                                  "v_out": self.v.tolist(), "paddle_c": c.tolist(), "paddle_n": n.tolist()})
            while self.t_frame <= self.t:  # camera frames (exposure time), delivered after the latency
                if self._visible(self.p):
                    ray = (self.p - self.cam_pos) / np.linalg.norm(self.p - self.cam_pos)
                    z = self.p + self.lat_noise * self.rng.standard_normal(3) + self.ray_noise * self.rng.standard_normal() * ray
                    self.pending.append({"t": self.t_frame, "ball_base": z.tolist()})
                self.t_frame += 1.0 / self.fps
            if not self.done:
                if self.hit and self.p[0] >= self.target[0]:
                    self.cross = self.p.copy()
                    d2 = (self.p[1] - self.target[1]) ** 2 + (self.p[2] - self.target[2]) ** 2
                    self.score = float(np.exp(-d2 / (2 * R.TARGET_STD ** 2)))
                    self.done = True
                elif self.p[2] < 0.03 or (not self.hit and self.p[0] < c[0] - 0.15):
                    self.done = True
            if self.p[2] < 0.0:
                self.landed = True
        self.prev = (t1, c1, n1)
        self.p_true = self.p.copy()

    def messages(self, now):
        if self.p_true is None:
            return []
        self.advance(now)
        out = [m for m in self.pending if m["t"] + self.latency <= now]
        self.pending = [m for m in self.pending if m["t"] + self.latency > now]
        return out

    def __call__(self):  # judge: everything happens in advance()
        pass


def attach_video(sim, path: Path, slowmo: int) -> None:
    """Render after every 20 ms control tick, from the first launch on: left the whole flight from the side (robot left,
    player right), right a close view of the arm from the front; the ball's last 0.8 s drawn as dots. Frame numbers of
    every launch: sim.video_events (also written next to the video as .json)."""
    import os

    os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio.v2 as imageio
    import mujoco

    W, H = 720, 480
    sim.m.vis.headlight.ambient[:] = 0.45
    sim.m.vis.headlight.diffuse[:] = 0.55
    r = mujoco.Renderer(sim.m, height=H, width=W)
    side, close = mujoco.MjvCamera(), mujoco.MjvCamera()
    side.lookat[:] = [0.80, 0.10, 0.55]
    side.distance, side.azimuth, side.elevation = 1.80, 90.0, -6.0
    close.lookat[:] = [R.READY_FACE[0] - 0.05, R.READY_FACE[1], R.READY_FACE[2] + 0.02]
    close.distance, close.azimuth, close.elevation = 0.95, 145.0, -14.0
    path.parent.mkdir(parents=True, exist_ok=True)
    sim.video_writer = imageio.get_writer(str(path), fps=50, codec="libx264", quality=8, pixelformat="yuv420p",
                                          macro_block_size=16)
    sim.video_on, sim.video_frames, sim.video_events, sim.video_renderer = False, 0, [], r
    trail = []
    tick0 = sim.tick

    def tick():
        tick0()
        if not sim.video_on:
            return
        trail.append(sim.d.qpos[sim.bq:sim.bq + 3].copy())
        del trail[:-40]
        frames = []
        for cam in (side, close):
            r.update_scene(sim.d, camera=cam)
            for k, pnt in enumerate(trail[:-1]):
                if r.scene.ngeom >= r.scene.maxgeom:
                    break
                mujoco.mjv_initGeom(r.scene.geoms[r.scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.006, 0, 0]),
                                    pnt, np.eye(3).ravel(), np.array([1.0, 0.55, 0.1, 0.25 + 0.5 * k / 40], np.float32))
                r.scene.ngeom += 1
            img = r.render().copy()
            img[(img == 0).all(-1)] = 236  # empty background: light grey instead of black
            frames.append(img)
        img = np.hstack(frames)
        for _ in range(max(1, slowmo)):
            sim.video_writer.append_data(img)
            sim.video_frames += 1

    sim.tick = tick


def main() -> None:
    global R
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mujoco", "real"], default="mujoco")
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--mode", choices=["run", "shadow"], default="run")
    ap.add_argument("--balls", type=int, default=10)
    ap.add_argument("--max-joint-speed", type=float, default=R.MAX_TARGET_RATE)
    ap.add_argument("--friction-ff", type=float, default=0.7)
    ap.add_argument("--zero-tol", type=float, default=0.15)
    ap.add_argument("--udp-port", type=int, default=9870)
    ap.add_argument("--yes", action="store_true", help="mujoco only: no confirmations")
    g = ap.add_argument_group("mujoco")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--viewer", action="store_true")
    g.add_argument("--sim-latency-ms", type=float, default=15.0)
    g.add_argument("--sim-cmd-delay-ms", type=float, default=5.0)
    g.add_argument("--sim-zero-error-deg", type=float, default=3.0)
    g.add_argument("--sim-level-error-deg", type=float, default=0.0)
    g.add_argument("--sim-joint-friction", type=float, default=0.3)
    g.add_argument("--sim-ball-damping", type=float, default=90.0, help="25 -> e 0.89, 90 -> 0.81, 140 -> 0.75")
    g.add_argument("--sim-drop", type=float, default=0.02)
    g.add_argument("--sim-stereo-scale", type=float, default=0.983)
    g.add_argument("--sim-ray-noise-mm", type=float, default=14.0)
    g.add_argument("--sim-margin-px", type=float, default=20.0)
    g.add_argument("--sim-aim-y", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="where the lobs arrive sideways (base-frame y, m, at the ready face's x); default: training range")
    g.add_argument("--sim-aim-z", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="height where the lobs cross the ready face's x (base frame, m); default: training range")
    g.add_argument("--sim-flight-t", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="lob flight time from the player (s, sets its height); default: training range")
    g.add_argument("--sim-outlier-prob", type=float, default=0.0, help="per frame: a measurement 10-25 cm off")
    g.add_argument("--video", type=Path, default=None, help="mujoco: record an MP4 (side view of the whole flight + "
                   "close view of the arm), e.g. docs/media/return.mp4")
    g.add_argument("--slowmo", type=int, default=2, help="--video: each 20 ms frame written this many times")
    g.add_argument("--shot-log", type=Path, default=None, help="mujoco: append one JSON line per ball (shot, outcome)")
    ph = ap.add_argument_group("phantom (no ball, no camera: a software lob the real / MuJoCo arm strokes at)")
    ph.add_argument("--phantom", action="store_true")
    ph.add_argument("--phantom-kinds", default="0", help="shot kinds: 0 frontal, 1 anywhere in the hit zone, 2 just "
                    "outside, 3 out of reach (e.g. 0,1)")
    ph.add_argument("--phantom-flight", type=float, nargs=2, default=(0.5, 0.8), metavar=("LO", "HI"))
    ph.add_argument("--phantom-e", type=float, default=0.8, help="ball-paddle restitution of the phantom bounce")
    ap.add_argument("--spec", choices=["auto", "v3", "v4"], default="auto",
                    help="auto: v4 (safe zones, v4 joint window) if the policy's name contains 'v4'")
    a = ap.parse_args()

    pol_path = a.policy if a.policy.suffix == ".npz" else a.policy.with_suffix(".npz")
    v4 = a.spec == "v4" or (a.spec == "auto" and "v4" in pol_path.name)
    R = spec.RETURN_V4 if v4 else spec.RETURN
    print(f"spec: {'RETURN_V4 (safe zones)' if v4 else 'RETURN (v0-v3)'}, joint window (deg) "
          f"{np.degrees(R.JOINT_LIMITS).round(0).tolist()}")
    policy = NumpyMLPPolicy(pol_path)
    model = Model()
    cal = json.loads((ROOT / "logs" / "calib" / "cams_to_base.json").read_text())
    sim = None
    if a.backend == "mujoco":
        a.sim_phantom, a.sim_wrist_latency_ms, a.sim_wrist_flip_x = False, 60.0, False
        a.sim_camera_yaw_deg, a.sim_imu_error_deg, a.sim_ball_noise_mm = -149.0, 0.0, 3.0
        a.sim_urdf = spec.RETURN_V4_URDF if v4 else spec.RETURN_URDF
        sim = bb.SimRig(a)
        sim.base_frame_msgs = True
        ir = cal["d435"]["ir1"]
        Rc, tc = np.array(ir["R_cam_from_base"]), np.array(ir["t_cam_from_base"])
        sim.cam_pos = -Rc.T @ tc
        K = ir["K"]
        sim.view = {"R": Rc, "t": tc, "fx": K[0][0], "fy": K[1][1], "cx": K[0][2], "cy": K[1][2], "B": ir["baseline_m"],
                    "W": 848, "H": 480, "margin": a.sim_margin_px}
        sim.stereo_scale, sim.ray_noise, sim.drop_prob = a.sim_stereo_scale, a.sim_ray_noise_mm / 1000.0, a.sim_drop
        sim.outlier_prob = a.sim_outlier_prob
        sim.fric_scale = a.friction_ff
        arm, src, now_fn = sim, sim, (lambda: sim.d.time)
        if a.video is not None:
            attach_video(sim, a.video, a.slowmo)
        d = sim.q_off.copy()
        d[J4] += np.radians(a.sim_level_error_deg)
    else:
        from drivers import RealRebotDriver

        arm = RealRebotDriver(hw_yaml=str(bb.ARM_ONLY_YAML), max_joint_speed=a.max_joint_speed)
        arm.fric_scale = a.friction_ff
        src = None if a.phantom else bb.VisionUDP(a.udp_port)
        now_fn = time.time
        d = np.radians(np.array(json.loads(CAL_FILE.read_text())["level_offset_deg"], float)) if CAL_FILE.exists() else np.zeros(6)

    def ask(prompt: str) -> bool:
        if sim is not None and a.yes:
            return True
        try:
            return input(f"{prompt} [type yes] ").strip().lower() == "yes"
        except EOFError:
            return False

    import os

    log_path = ROOT / "logs" / "return" / f"return_{a.backend}_{a.mode}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flog = open(log_path, "w", newline="")
    log = csv.writer(flog)
    log.writerow(["t", "shadow", *[f"q{i}" for i in range(1, 7)], *[f"target{i}" for i in range(1, 7)],
                  "bx", "by", "bz", "bvx", "bvy", "bvz", "seen", *[f"raw{i}" for i in range(1, 7)],
                  *[f"dq{i}" for i in range(1, 7)], "true_bx", "true_by", "true_bz"])
    phantom = None
    if a.phantom:
        if not v4:
            raise SystemExit("--phantom uses the v4 shot distribution: give a v4 policy (or --spec v4)")
        phantom = PhantomBall(arm, model, d, cal["d435"]["ir1"], now_fn, np.random.default_rng(a.seed + 1000), e=a.phantom_e)
        src = phantom
        if a.shot_log is None:
            a.shot_log = log_path.with_name(log_path.stem + "_balls.jsonl")
        kinds = tuple(int(x) for x in a.phantom_kinds.split(","))
        print(f"PHANTOM: no ball, no camera -- software lobs (kinds {kinds}, flight {a.phantom_flight} s, e {a.phantom_e}); "
              f"per ball: {a.shot_log.name}")
    servo_path = log_path.with_name(log_path.stem + "_servo.npz")
    marks = {}
    arm.start()
    try:
        _, q0, _ = arm.state()
        if a.backend == "real" and np.any(np.abs(q0) > a.zero_tol):
            print(f"REFUSING: the arm is not at the zero pose (|q| > {a.zero_tol} rad). Put it back and run again.")
            return
        if not ask("move slowly (0.3 rad/s) to the ready pose (paddle tilted toward the player)? Hand on the e-stop."):
            return
        arm.ramp_to(READY - d, max_vel=0.3)
        bb.apply_servo(arm, False, spec.MIT_KD, smooth=False)  # = training: step targets, rate cap, velocity 0
        rally = Rally(arm, src, now_fn, policy, model, d, a, log)
        fmeas = open(log_path.with_name(log_path.stem + "_meas.csv"), "w", newline="")
        rally.meas_log = csv.writer(fmeas)
        rally.meas_log.writerow(["t_meas", "t_now", "phase", "x", "y", "z", "accepted"])
        if a.backend == "real" and hasattr(arm, "start_servo_log"):  # every 200 Hz motor step: sent / measured / torque
            arm.log_torque = True
            arm.start_servo_log()
            marks["clock_time_minus_perf"] = time.time() - time.perf_counter()
        if phantom is not None:
            if sim is not None:
                sim.park_ball()
            rally.hold(READY, 1.0)
        else:
            print("paddle must be EMPTY for 3 s (the camera retakes its empty view) ...", flush=True)
            if sim is not None:
                sim.park_ball()
            else:
                bb.tell_tracker({"cmd": "learn_empty", "on": True})
            rally.hold(READY, 3.0)
            if sim is None:
                bb.tell_tracker({"cmd": "learn_empty", "on": False})
        shadow = a.mode == "shadow"
        if a.backend == "real" and not ask("SHADOW: the arm stays still, the policy only computes. Ready?" if shadow else
                                           ("PHANTOM: the arm will STROKE at software balls (fast moves inside the safe "
                                            "zone). Keep clear of the arm. Ready?" if phantom is not None else
                                            "the arm will HIT the ball (fast strokes within the training window). Ready?")):
            return
        rng = np.random.default_rng(a.seed)
        res = []
        for k in range(a.balls):
            judge = None
            if phantom is not None:
                rally.hold(READY, 1.0)
                shot = make_shot_zone(rng, kinds, tuple(a.phantom_flight))
                t_launch = now_fn()
                marks[f"ball{k + 1}_launch"] = t_launch
                phantom.start(shot)
                judge = phantom
                print(f"\nball {k + 1}: phantom lob from {np.round(shot['p0'], 2).tolist()}, {shot['T']:.2f} s, through "
                      f"{np.round(shot['aim'], 2).tolist()} (kind {shot['kind']}, plays {shot['play']})", flush=True)
            elif sim is not None:
                sim.park_ball()
                rally.hold(READY, 0.5)
                override = a.sim_aim_y is not None or a.sim_aim_z is not None or a.sim_flight_t is not None
                if v4 and not override:
                    shot = make_shot_zone(rng)
                else:
                    shot = make_shot(rng, a.sim_aim_y, a.sim_aim_z, a.sim_flight_t)
                    if v4:
                        shot.update(play=shot_plays(shot), kind=-1, target=np.array([shot["p0"][0], shot["p0"][1], R.TARGET_Z]))
                judge = SimJudge(sim, model, d, target=shot.get("target"))
                t_launch = now_fn()
                launch(sim, shot)
            else:
                print(f"\nball {k + 1}: play the ball to the paddle from 1.0-1.4 m in front (a low arc, ~0.4-0.5 s)", flush=True)
            r = rally.ball(shadow, sim, judge, max_wait=3.0 if (sim is not None or phantom is not None) else 60.0)
            if r["result"] == "no ball":
                if sim is None and phantom is None:
                    print("  no ball seen: stopping")
                    break
                r.update(hit=False, score=0.0, cross=None)  # MuJoCo: a lob the camera never saw counts as a miss
            if judge is not None:  # let the ball finish its flight
                t_end = now_fn() + 1.5
                while not judge.done and now_fn() < t_end:
                    rally.hold(READY, 0.02, judge=judge)
                r.update(hit=judge.hit, score=judge.score, cross=None if judge.cross is None else np.round(judge.cross, 2).tolist())
            if judge is not None and v4:
                r.update(played=bool(shot["play"]), kind=int(shot["kind"]))
            if judge is not None and a.shot_log is not None:
                with open(a.shot_log, "a") as fj:
                    fj.write(json.dumps({
                        "seed": a.seed, "ball": k + 1, "kind": int(shot.get("kind", -1)), "played": bool(shot.get("play", True)),
                        "aim": np.round(shot["aim"], 3).tolist(), "p0": np.round(shot["p0"], 3).tolist(),
                        "T": round(float(shot.get("T", 0.0)), 3), "spin": round(float(np.linalg.norm(shot["w"]) / (2 * np.pi)), 1),
                        "result": r["result"], "hit": bool(r["hit"]), "score": round(float(r["score"]), 3),
                        "t_first": None if rally.first_meas is None else round(rally.first_meas - t_launch, 3),
                        "t_start": None if "t_start" not in r else round(r["t_start"] - t_launch, 3),
                        "move_cm": round(100 * r.get("max_move", 0.0), 1), "wall": int(r.get("wall_hits", 0)),
                        "max_dq": np.round(r["max_dq"], 2).tolist() if "max_dq" in r else None,
                        "max_lag_deg": np.round(r["max_lag_deg"], 1).tolist() if "max_lag_deg" in r else None,
                        "paddle_acc": round(float(r.get("paddle_acc", 0.0)), 1),
                        "phantom_hits": phantom.hits if phantom is not None else None}) + "\n")
            if judge is None:  # real balls: what the arm did, per ball (tools/analyze_rally.py joins it with the camera)
                with open(log_path.with_name(log_path.stem + "_balls.jsonl"), "a") as fb:
                    fb.write(json.dumps({"ball": k + 1, "result": r["result"], "t_start": r.get("t_start"),
                                         "run_s": r.get("run_s"), "max_dq": np.round(r["max_dq"], 2).tolist() if "max_dq" in r else None,
                                         "max_lag_deg": np.round(r["max_lag_deg"], 1).tolist() if "max_lag_deg" in r else None,
                                         "paddle_acc": round(float(r.get("paddle_acc", 0.0)), 1), "wall": int(r.get("wall_hits", 0)),
                                         "move_cm": round(100 * r.get("max_move", 0.0), 1)}) + "\n")
            res.append(r)
            motion = (f"; max joint speed {np.round(r['max_dq'], 1).tolist()} rad/s, paddle acceleration "
                      f"{r['paddle_acc']:.0f} m/s^2, paddle moved {100 * r['max_move']:.0f} cm") if "max_dq" in r else ""
            print(f"  ball {k + 1}: {r['result']}" + (f", played {r['played']}" if "played" in r else "")
                  + (f", hit {r['hit']}, score {r['score']:.2f}, crossed the player's plane "
                     f"at {r['cross']}" if judge is not None else "") + motion, flush=True)
            if rally.safety_stop is not None:
                print("stopping after the safety stop")
                break
        if sim is not None and res:
            hits = np.mean([r["hit"] for r in res])
            sc = np.array([r["score"] for r in res])
            print(f"\n{len(res)} balls: hit {hits:.0%}, returned to the player (score > 0.5) {np.mean(sc > 0.5):.0%}, "
                  f"mean score {sc.mean():.2f}")
            if v4:
                pl = [r for r in res if r.get("played")]
                un = [r for r in res if not r.get("played")]
                if pl:
                    sp = np.array([r["score"] for r in pl])
                    print(f"v4 played (path through the hit zone): {len(pl)} balls: hit {np.mean([r['hit'] for r in pl]):.0%}, "
                          f"returned {np.mean(sp > 0.5):.0%}, mean score {sp.mean():.2f}, skipped {np.mean([bool(r.get('skipped')) for r in pl]):.0%}")
                if un:
                    mv = np.array([r.get("max_move", 0.0) for r in un])
                    print(f"v4 not played: {len(un)} balls: skipped (policy not started) "
                          f"{np.mean([bool(r.get('skipped')) for r in un]):.0%}, paddle moved median {100 * np.median(mv):.0f} cm, "
                          f"worst {100 * mv.max():.0f} cm, hit anyway {np.mean([r['hit'] for r in un]):.0%}")
                print(f"v4 motion-zone aborts: {sum(1 for r in res if r.get('aborted'))}, targets stopped by the wall: "
                      f"{sum(r.get('wall_hits', 0) for r in res)} steps in {sum(1 for r in res if r.get('wall_hits'))} balls, "
                      f"safety stops: {sum(1 for r in res if 'SAFETY' in r['result'])}")
            mq = np.array([r["max_dq"] for r in res if "max_dq" in r])
            pa = np.array([r["paddle_acc"] for r in res if "paddle_acc" in r])
            if len(mq):
                lg = np.array([r["max_lag_deg"] for r in res if "max_lag_deg" in r])
                print(f"motion: max joint speed (rad/s) median {np.round(np.median(mq, 0), 1).tolist()}, worst "
                      f"{np.round(mq.max(0), 1).tolist()}; paddle acceleration median {np.median(pa):.0f}, worst {pa.max():.0f} m/s^2; "
                      f"tracking lag (deg) median {np.round(np.median(lg, 0)).tolist()}, worst {np.round(lg.max(0)).tolist()}")
    except KeyboardInterrupt:
        print("\nCtrl+C")
    finally:
        flog.close()
        if "fmeas" in locals():
            fmeas.close()
        print("log:", log_path)
        if a.backend == "real" and hasattr(arm, "save_servo_log") and marks:
            arm.save_servo_log(servo_path, marks)
            print("motor log (200 Hz: sent / measured / torque / temperature):", servo_path)
        if sim is not None and getattr(sim, "video_writer", None) is not None:
            sim.video_writer.close()
            sim.video_renderer.close()
            a.video.with_suffix(".json").write_text(json.dumps({"launch_frames": sim.video_events, "fps": 50,
                                                                "slowmo": a.slowmo}))
            print("video:", a.video)
        if a.backend == "real":
            try:
                arm.ramp_to(READY - d, max_vel=0.3)
            except Exception:  # noqa: BLE001
                pass
        arm.shutdown()


if __name__ == "__main__":
    main()
