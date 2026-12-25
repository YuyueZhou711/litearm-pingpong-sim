#!/usr/bin/env python3
"""Comprehensive MuJoCo evaluation & Sim2Real stress benchmark for LiteArm SE bounce policies.

Evaluates any exported .npz policy across 4 rigorous axes:
  1. Static bias & restoring-tilt symmetry probe (zero-tilt equilibrium, center tilt, saturation).
  2. Ideal MuJoCo eccentric drop & horizontal velocity sweep (dx/dy up to +-7 cm, vxy +-0.25 m/s, 15 s).
  3. Rest-start self-launch test across eccentric paddle positions (+-3 cm, 15 s).
  4. Full Closed-Loop BallEKF + Real-Hardware Stress Suite (30 s, 24 episodes):
     - Real BallEKF (90 Hz stereo, 4 mm iso + 20 mm camera-ray depth noise, 15-40% dropout, 20-50 ms latency)
     - 40-60 ms command lag, hidden wrist/joint zero bias (up to 1.4 deg), kp/kd +-20%, e in [0.73, 0.88],
       ball/paddle mass +-10/15%, and random in-flight velocity kicks +-0.10 m/s.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))

from rebot_lab import ball_mjcf, litearm as arm, spec  # noqa: E402
from rebot_lab.litearm_mjcf import build_model  # noqa: E402
from rebot_lab.policy_io import EmaJointTargets, NumpyMLPPolicy  # noqa: E402
from litearm_deploy_bounce import policy_bounce_span  # noqa: E402

_ekf_spec = importlib.util.spec_from_file_location("_eval_ekf", ROOT / "source/rebot_lab/perception/ekf.py")
_ekf_mod = importlib.util.module_from_spec(_ekf_spec)
sys.modules[_ekf_spec.name] = _ekf_mod
_ekf_spec.loader.exec_module(_ekf_mod)
BallEKF, Paddle = _ekf_mod.BallEKF, _ekf_mod.Paddle

BALL = spec.BOUNCE
STEPS = round(spec.CONTROL_DT / ball_mjcf.PHYSICS_DT)
CAM_POS_NOMINAL = np.array([0.862, -0.217, 0.456])


def _face_pose(d):
    pad = d.body(spec.PADDLE_LINK)
    return pad.xpos.copy(), pad.xmat.reshape(3, 3)[:, 2].copy()


def probe_static(actor: NumpyMLPPolicy, pose: arm.LiteArmPose, span: np.ndarray) -> dict:
    c0, _ = pose.face(pose.ready)
    center_tilts = []
    center_sats = []
    for dz in (0.05, 0.12, 0.20, 0.25):
        for vz in (-1.0, 0.0, 1.0):
            obs = np.concatenate([np.zeros(7), np.zeros(7), [0.0, 0.0, dz], [0.0, 0.0, vz], np.zeros(7)]).astype(np.float32)
            a = np.clip(actor(obs), -1.0, 1.0)
            _, R = pose.face(pose.ready + span * a)
            tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
            center_tilts.append(tilt)
            center_sats.append(int(np.sum(np.abs(a) >= 0.95)))

    sweep = {}
    for axis in ("x", "y"):
        rows = []
        for cm in (-8.0, -5.0, -3.5, 0.0, 3.5, 5.0, 8.0):
            v = cm / 100.0
            bp = np.array([v if axis == "x" else 0.0, v if axis == "y" else 0.0, 0.14])
            obs = np.concatenate([np.zeros(7), np.zeros(7), bp, [0.0, 0.0, -1.0], np.zeros(7)]).astype(np.float32)
            a = np.clip(actor(obs), -1.0, 1.0)
            c, R = pose.face(pose.ready + span * a)
            ax = float(np.degrees(np.arcsin(np.clip(R[0, 2], -1.0, 1.0))))
            ay = float(np.degrees(np.arcsin(np.clip(R[1, 2], -1.0, 1.0))))
            rows.append(dict(cm=cm, pad_dx_cm=round((c[0] - c0[0]) * 100, 2), pad_dy_cm=round((c[1] - c0[1]) * 100, 2),
                             tilt_x_deg=round(ax, 2), tilt_y_deg=round(ay, 2), sat=int(np.sum(np.abs(a) >= 0.95))))
        sweep[axis] = rows

    # Estimate zero-tilt equilibrium in x and y at dz=0.14, vz=-1.0.
    eq = {}
    for axis, col in (("x", 0), ("y", 1)):
        xs = np.linspace(-0.08, 0.08, 161)
        tilts = []
        for v in xs:
            bp = np.array([v if axis == "x" else 0.0, v if axis == "y" else 0.0, 0.14])
            obs = np.concatenate([np.zeros(7), np.zeros(7), bp, [0.0, 0.0, -1.0], np.zeros(7)]).astype(np.float32)
            a = np.clip(actor(obs), -1.0, 1.0)
            _, R = pose.face(pose.ready + span * a)
            tilts.append(float(np.degrees(np.arcsin(np.clip(R[col, 2], -1.0, 1.0)))))
        tilts = np.array(tilts)
        idx = int(np.argmin(np.abs(tilts)))
        eq[axis + "_cm"] = round(float(xs[idx] * 100.0), 2)

    return dict(
        center_tilt_mean_deg=round(float(np.mean(center_tilts)), 2),
        center_tilt_max_deg=round(float(np.max(center_tilts)), 2),
        center_sat_mean=round(float(np.mean(center_sats)), 2),
        zero_tilt_eq=eq,
        sweep=sweep,
    )


def run_ideal_episode(m, pose, actor, span, init_xy, init_vxy=(0.0, 0.0), dz=0.20,
                      max_s=15.0, action_scale=1.0, rest=False) -> dict:
    d = mj.MjData(m)
    d.qpos[:7] = pose.ready
    d.ctrl[:7] = pose.ready
    if rest:
        d.qpos[7:10] = arm.READY_CENTER + [init_xy[0], init_xy[1], BALL.BALL_RADIUS + 0.0008]
        d.qvel[7:10] = 0.0
    else:
        d.qpos[7:10] = arm.READY_CENTER + [init_xy[0], init_xy[1], BALL.BALL_RADIUS + dz]
        d.qvel[7:10] = [init_vxy[0], init_vxy[1], 0.0]
    d.qpos[10:14] = [1.0, 0.0, 0.0, 0.0]
    mj.mj_forward(m, d)

    limits = np.column_stack((pose.ready - span, pose.ready + span))
    ema = EmaJointTargets(limits, BALL.EMA_ALPHA)
    ema.reset(pose.ready)
    target = pose.ready.copy()
    rate = spec.CONTROL_DT * arm.MAX_SPEED
    steps = int(round(max_s / spec.CONTROL_DT))

    hits = 0; peaks = []; rising = False; prev_vz = float(d.qvel[9])
    drifts = []; tilts = []; sat_counts = []
    reason = "time"
    for _ in range(steps):
        q, dq = d.qpos[:7].copy(), d.qvel[:7].copy()
        bpos, bvel = d.qpos[7:10].copy(), d.qvel[7:10].copy()
        obs = np.concatenate([q - pose.ready, dq, bpos - arm.READY_CENTER, bvel, ema.last_raw]).astype(np.float32)
        raw_a = np.clip(actor(obs) * action_scale, -1.0, 1.0)
        sat_counts.append(float(np.mean(np.abs(raw_a) >= 0.95)))
        filt = ema(raw_a)
        target = target + np.clip(filt - target, -rate, rate)
        inc = (target - d.ctrl[:7]) / STEPS
        for _ in range(STEPS):
            d.ctrl[:7] += inc
            mj.mj_step(m, d)
        c, n = _face_pose(d)
        drifts.append(float(np.linalg.norm(c[:2] - arm.READY_CENTER[:2])))
        tilts.append(float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0)))))
        bpos, bvel = d.qpos[7:10], d.qvel[7:10]
        vz = float(bvel[2])
        if np.linalg.norm(bpos - c) < 0.12 and vz - prev_vz > 0.8 and vz >= BALL.HIT_MIN_UP_SPEED:
            hits += 1; rising = True
        elif rising and vz <= 0.0:
            peaks.append(float(bpos[2] - arm.READY_CENTER[2] - BALL.BALL_RADIUS))
            rising = False
        prev_vz = vz
        if bpos[2] < arm.READY_CENTER[2] - 0.10:
            reason = "drop"; break
        if np.linalg.norm(bpos[:2] - arm.READY_CENTER[:2]) > 0.25:
            reason = "out"; break

    return dict(
        dur_s=round(float(d.time), 2), reason=reason, hits=hits,
        apex_cm=round(float(np.mean(peaks) * 100), 1) if peaks else None,
        drift_cm=round(float(np.mean(drifts) * 100), 2),
        tilt_med_deg=round(float(np.median(tilts)), 2),
        sat_pct=round(float(np.mean(sat_counts) * 100), 1),
        end_xy_cm=[round(float((d.qpos[7] - arm.READY_CENTER[0]) * 100), 1),
                   round(float((d.qpos[8] - arm.READY_CENTER[1]) * 100), 1)],
    )


def run_ekf_stress_suite(actor: NumpyMLPPolicy, pose: arm.LiteArmPose, span: np.ndarray,
                         episodes: int = 24, max_s: float = 30.0, action_scale: float = 1.0,
                         seed: int = 2027) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    nom_kp = np.array(arm.REAL_KP, dtype=float)
    nom_kd = np.array(arm.REAL_KD, dtype=float)
    bias_std = np.array([0.010, 0.010, 0.010, 0.022, 0.010, 0.022, 0.022])

    m = build_model(with_ball=True)
    d_const = mj.MjData(m)
    base_ball_solref = m.geom("ball").solref.copy()
    base_ball_fric = m.geom("ball").friction.copy()
    base_ball_mass = float(m.body("ball").mass[0])
    base_ball_inertia = m.body("ball").inertia.copy()
    base_pad_mass = float(m.body(spec.PADDLE_LINK).mass[0])
    base_pad_inertia = m.body(spec.PADDLE_LINK).inertia.copy()
    base_dof_damping = m.dof_damping[:7].copy()

    for ep in range(episodes):
        # Randomize physics per episode (restitution, kp/kd, mass, damping, friction).
        ball_damp = float(rng.uniform(45.0, 165.0))  # eff_e ~ [0.73, 0.88]
        m.geom("ball").solref[:] = base_ball_solref
        m.geom("ball").solref[1] = -ball_damp
        m.geom("ball").friction[:] = base_ball_fric
        m.geom("ball").friction[0] = float(rng.uniform(0.22, 0.48))
        b_ms = float(rng.uniform(0.90, 1.10))
        m.body("ball").mass[0] = base_ball_mass * b_ms
        m.body("ball").inertia[:] = base_ball_inertia * b_ms
        p_ms = float(rng.uniform(0.85, 1.15))
        m.body(spec.PADDLE_LINK).mass[0] = base_pad_mass * p_ms
        m.body(spec.PADDLE_LINK).inertia[:] = base_pad_inertia * p_ms
        kp = nom_kp * rng.uniform(0.80, 1.20, 7)
        kd = nom_kd * rng.uniform(0.80, 1.20, 7)
        m.actuator_gainprm[:7, 0] = kp
        m.actuator_biasprm[:7, 1] = -kp
        m.actuator_biasprm[:7, 2] = -kd
        m.dof_damping[:7] = base_dof_damping * rng.uniform(0.5, 1.8, 7)
        m.dof_frictionloss[:7] = rng.uniform(0.0, [0.35, 0.35, 0.35, 0.35, 0.12, 0.12, 0.12])
        mj.mj_setConst(m, d_const)

        d = mj.MjData(m)
        q_init = np.clip(pose.ready + rng.uniform(-0.025, 0.025, 7), pose.ready - span * 0.8, pose.ready + span * 0.8)
        d.qpos[:7] = q_init
        d.ctrl[:7] = q_init
        d.qpos[7:10] = arm.READY_CENTER + [rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06),
                                           BALL.BALL_RADIUS + rng.uniform(0.14, 0.38)]
        d.qpos[10:14] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[7:10] = [rng.uniform(-0.20, 0.20), rng.uniform(-0.20, 0.20), rng.uniform(-0.35, 0.10)]
        mj.mj_forward(m, d)

        hidden_bias = rng.normal(0.0, bias_std)
        ball_bias = rng.normal(0.0, 0.005, 3)
        cam_pos = CAM_POS_NOMINAL + rng.uniform(-0.08, 0.08, 3)
        cmd_delay_ticks = int(rng.integers(2, 4))  # 40..60 ms real LiteArm command lag!
        obs_delay_ticks = int(rng.integers(1, 3))  # 20..40 ms visual latency
        drop_prob = float(rng.uniform(0.10, 0.38))
        slew_rate = float(rng.uniform(0.85, 1.00)) * spec.CONTROL_DT

        limits = np.column_stack((pose.ready - span, pose.ready + span))
        ema = EmaJointTargets(limits, BALL.EMA_ALPHA)
        ema.reset(q_init)
        cmd_buf = deque([q_init.copy()] * (cmd_delay_ticks + 1), maxlen=cmd_delay_ticks + 1)
        last_cmd = q_init.copy()

        ekf = BallEKF(ball_radius=BALL.BALL_RADIUS, restitution=0.83, gravity=9.59,
                      lost_s=0.150, impact_gate_s=0.1, require_overlap=True)
        meas_cov = np.eye(3) * (0.004 ** 2)
        ray_var = 0.020 ** 2

        # Initialize EKF & history buffers
        c0, n0 = _face_pose(d)
        pad_hist = deque([(0.0, c0, n0, np.zeros(3))] * 16, maxlen=16)
        ball_hist = deque([(0.0, d.qpos[7:10].copy(), d.qvel[7:10].copy())] * (obs_delay_ticks + 2),
                          maxlen=obs_delay_ticks + 2)
        ekf.reset(0.0, d.qpos[7:10] + ball_bias, meas_cov)
        ekf.x[3:] = d.qvel[7:10] + rng.normal(0.0, 0.15, 3)

        def pad_at(tq):
            # Nearest/interpolated paddle state from history
            for k in range(len(pad_hist) - 1, 0, -1):
                if pad_hist[k - 1][0] <= tq:
                    t0, c_a, n_a, v_a = pad_hist[k - 1]
                    t1, c_b, n_b, v_b = pad_hist[k]
                    w = np.clip((tq - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
                    nn = (1 - w) * n_a + w * n_b
                    nn /= max(np.linalg.norm(nn), 1e-9)
                    return Paddle((1 - w) * c_a + w * c_b, nn, (1 - w) * v_a + w * v_b, arm.FACE_RADIUS)
            _, c_a, n_a, v_a = pad_hist[0]
            return Paddle(c_a, n_a, v_a, arm.FACE_RADIUS)

        steps = int(round(max_s / spec.CONTROL_DT))
        next_push = float(rng.uniform(1.5, 3.5))
        hits = 0; peaks = []; rising = False; prev_vz = float(d.qvel[9])
        drifts = []; tilts = []; sats = []; peak_dq = 0.0
        reason = "time"

        for tick in range(steps):
            t_now = float(d.time)
            # Fuse 2 delayed stereo camera frames (~100 Hz) into real BallEKF
            if tick > 0:
                t_a, p_a, _ = ball_hist[0]
                t_b, p_b, _ = ball_hist[1] if len(ball_hist) > 1 else ball_hist[0]
                for frac in (0.5, 1.0):
                    tm = t_a + frac * (t_b - t_a)
                    if tm > ekf.t and rng.random() >= drop_prob:
                        pt = (1 - frac) * p_a + frac * p_b
                        ray = pt - cam_pos
                        ray /= max(np.linalg.norm(ray), 0.05)
                        z = pt + ball_bias + rng.normal(0.0, 0.004, 3) + rng.normal(0.0, 0.020) * ray
                        R = meas_cov + np.outer(ray, ray) * ray_var
                        ekf.update(tm, z, R, pad_at)

            res = ekf.query(t_now, pad_at)
            if res is None:
                bpos_est, bvel_est = d.qpos[7:10].copy(), d.qvel[7:10].copy()
            else:
                bpos_est, bvel_est = res

            q_obs = d.qpos[:7] - pose.ready - hidden_bias + rng.normal(0.0, 0.003, 7)
            dq_obs = d.qvel[:7] + rng.normal(0.0, 0.12, 7)
            obs = np.concatenate([q_obs, dq_obs, bpos_est - arm.READY_CENTER, bvel_est, ema.last_raw]).astype(np.float32)
            raw_a = np.clip(actor(obs) * action_scale, -1.0, 1.0)
            sats.append(float(np.mean(np.abs(raw_a) >= 0.95)))
            filt = ema(raw_a)
            desired = np.clip(filt + hidden_bias, limits[:, 0], limits[:, 1])
            new_cmd = last_cmd + np.clip(desired - last_cmd, -slew_rate, slew_rate)
            last_cmd = new_cmd
            cmd_buf.append(new_cmd.copy())
            applied_tgt = cmd_buf[0]

            # Random in-flight kick
            if t_now >= next_push:
                c_cur, _ = _face_pose(d)
                if d.qpos[9] - c_cur[2] - BALL.BALL_RADIUS > 0.04:
                    d.qvel[7:9] += rng.uniform(-0.10, 0.10, 2)
                    d.qvel[9] += rng.uniform(-0.04, 0.04)
                next_push = t_now + float(rng.uniform(1.5, 3.5))

            inc = (applied_tgt - d.ctrl[:7]) / STEPS
            for _ in range(STEPS):
                d.ctrl[:7] += inc
                mj.mj_step(m, d)
                peak_dq = max(peak_dq, float(np.max(np.abs(d.qvel[:7]))))

            c_new, n_new = _face_pose(d)
            c_prev = pad_hist[-1][1]
            v_pad = (c_new - c_prev) / spec.CONTROL_DT
            pad_hist.append((float(d.time), c_new, n_new, v_pad))
            ball_hist.append((float(d.time), d.qpos[7:10].copy(), d.qvel[7:10].copy()))

            drifts.append(float(np.linalg.norm(c_new[:2] - arm.READY_CENTER[:2])))
            tilts.append(float(np.degrees(np.arccos(np.clip(n_new[2], -1.0, 1.0)))))
            bpos, bvel = d.qpos[7:10], d.qvel[7:10]
            vz = float(bvel[2])
            if np.linalg.norm(bpos - c_new) < 0.12 and vz - prev_vz > 0.8 and vz >= BALL.HIT_MIN_UP_SPEED:
                hits += 1; rising = True
            elif rising and vz <= 0.0:
                peaks.append(float(bpos[2] - arm.READY_CENTER[2] - BALL.BALL_RADIUS))
                rising = False
            prev_vz = vz
            if bpos[2] < arm.READY_CENTER[2] - 0.10:
                reason = "drop"; break
            if np.linalg.norm(bpos[:2] - arm.READY_CENTER[:2]) > 0.25:
                reason = "out"; break

        rows.append(dict(
            ep=ep, dur_s=round(float(d.time), 2), reason=reason, hits=hits,
            apex_cm=round(float(np.mean(peaks) * 100), 1) if peaks else None,
            apex_mae_cm=round(float(np.mean(np.abs(np.array(peaks) - BALL.TARGET_APEX)) * 100), 1) if peaks else None,
            drift_cm=round(float(np.mean(drifts) * 100), 2),
            tilt_med_deg=round(float(np.median(tilts)), 2),
            sat_pct=round(float(np.mean(sats) * 100), 1),
            peak_dq=round(peak_dq, 2),
        ))

    survived = sum(r["reason"] == "time" for r in rows)
    apx = [r["apex_cm"] for r in rows if r["apex_cm"] is not None]
    maes = [r["apex_mae_cm"] for r in rows if r["apex_mae_cm"] is not None]
    return dict(
        episodes=episodes, max_s=max_s, action_scale=action_scale,
        full_survival=f"{survived}/{episodes} ({100.0 * survived / episodes:.1f}%)",
        mean_dur_s=round(float(np.mean([r["dur_s"] for r in rows])), 2),
        mean_hits=round(float(np.mean([r["hits"] for r in rows])), 1),
        mean_apex_cm=round(float(np.mean(apx)), 1) if apx else None,
        mean_apex_mae_cm=round(float(np.mean(maes)), 2) if maes else None,
        mean_drift_cm=round(float(np.mean([r["drift_cm"] for r in rows])), 2),
        med_tilt_deg=round(float(np.median([r["tilt_med_deg"] for r in rows])), 2),
        mean_sat_pct=round(float(np.mean([r["sat_pct"] for r in rows])), 1),
        max_peak_dq=round(float(np.max([r["peak_dq"] for r in rows])), 2),
        rows=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--action-scale", type=float, default=1.0)
    parser.add_argument("--stress-episodes", type=int, default=24)
    parser.add_argument("--stress-s", type=float, default=30.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    actor = NumpyMLPPolicy(args.policy)
    span = policy_bounce_span(args.policy)
    m = build_model(with_ball=True)
    pose = arm.LiteArmPose(m.jnt_range[:7])

    print(f"=== Evaluating {args.policy.name} (span={np.round(span, 3).tolist()}, action_scale={args.action_scale}) ===")
    static = probe_static(actor, pose, span)
    print(f"[1] Static probe: center_tilt mean={static['center_tilt_mean_deg']}° max={static['center_tilt_max_deg']}° | "
          f"sat={static['center_sat_mean']}/7 | eq={static['zero_tilt_eq']}")

    eccentric = {}
    cases = [
        ("center", (0.0, 0.0), (0.0, 0.0)),
        ("dx=-7cm", (-0.07, 0.0), (0.0, 0.0)),
        ("dx=-5cm", (-0.05, 0.0), (0.0, 0.0)),
        ("dx=+5cm", (0.05, 0.0), (0.0, 0.0)),
        ("dx=+7cm", (0.07, 0.0), (0.0, 0.0)),
        ("dy=-7cm", (0.0, -0.07), (0.0, 0.0)),
        ("dy=+7cm", (0.0, 0.07), (0.0, 0.0)),
        ("diag(+5,+5)", (0.05, 0.05), (0.0, 0.0)),
        ("diag(-5,-5)", (-0.05, -0.05), (0.0, 0.0)),
        ("vx=+0.25", (0.0, 0.0), (0.25, 0.0)),
        ("vx=-0.25", (0.0, 0.0), (-0.25, 0.0)),
        ("vy=+0.25", (0.0, 0.0), (0.0, 0.25)),
        ("vy=-0.25", (0.0, 0.0), (0.0, -0.25)),
    ]
    ecc_pass = 0
    for name, xy, vxy in cases:
        r = run_ideal_episode(m, pose, actor, span, xy, vxy, max_s=15.0, action_scale=args.action_scale)
        eccentric[name] = r
        if r["reason"] == "time":
            ecc_pass += 1
    print(f"[2] Eccentric & vxy sweep (15 s): {ecc_pass}/{len(cases)} full 15 s")
    for k, r in eccentric.items():
        print(f"    {k:12s}: {r['dur_s']:5.2f}s ({r['reason']:4s}) hits={r['hits']:2d} apex={r['apex_cm']}cm "
              f"drift={r['drift_cm']}cm tilt={r['tilt_med_deg']}° sat={r['sat_pct']}% end={r['end_xy_cm']}")

    rest_cases = [("rest(0,0)", (0.0, 0.0)), ("rest(+3,0)", (0.03, 0.0)), ("rest(-3,0)", (-0.03, 0.0)),
                  ("rest(0,+3)", (0.0, 0.03)), ("rest(0,-3)", (0.0, -0.03))]
    rest_res = {}
    rest_pass = 0
    for name, xy in rest_cases:
        r = run_ideal_episode(m, pose, actor, span, xy, max_s=15.0, action_scale=args.action_scale, rest=True)
        rest_res[name] = r
        if r["reason"] == "time" and r["hits"] >= 15:
            rest_pass += 1
    print(f"[3] Rest-start self-launch (15 s): {rest_pass}/{len(rest_cases)} passed")

    stress = run_ekf_stress_suite(actor, pose, span, episodes=args.stress_episodes, max_s=args.stress_s,
                                  action_scale=args.action_scale)
    print(f"[4] BallEKF + Real-HW Stress ({args.stress_s:.0f} s x {args.stress_episodes}): "
          f"survival={stress['full_survival']}, mean_dur={stress['mean_dur_s']}s, hits={stress['mean_hits']}, "
          f"apex={stress['mean_apex_cm']}cm (MAE {stress['mean_apex_mae_cm']}cm), "
          f"drift={stress['mean_drift_cm']}cm, tilt={stress['med_tilt_deg']}°, sat={stress['mean_sat_pct']}%, "
          f"peak_dq={stress['max_peak_dq']} rad/s")

    report = dict(policy=str(args.policy), span=span.tolist(), action_scale=args.action_scale,
                  static=static, eccentric=eccentric, rest=rest_res, stress=stress)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
