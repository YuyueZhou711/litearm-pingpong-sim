#!/usr/bin/env python3
"""How hard does a bounce policy drive the motors? Joint speed / torque / power statistics vs. the RobStride specs.

Runs the policy in the MuJoCo sim2sim scene (same loop as tools/sim2sim_bounce.py) and records, every physics step,
the joint velocity and the torque the MIT controller would ask the motor for: tau = kp*(q* - q) - kd*dq.

    python tools/analyze_bounce_effort.py --onnx deploy/policies/bounce_v4_tcp_it1499.onnx --episodes 5 \
        --plot logs/figures/fig_bounce_v4_effort.png

Motor data (output side, 48 V; Seeed / RobStride product pages, 2026-12):
  RS-06 (joint1-3): rated 11 N*m @ 100 rpm, peak 36 N*m, no-load 480 rpm (50 rad/s)
  RS-00 (joint4-6): rated  5 N*m @ 260 rpm, peak 14 N*m, no-load 315 rpm (33 rad/s)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco_bounce_scene as scene  # noqa: E402

from rebot_lab import spec  # noqa: E402
from rebot_lab.policy_io import EmaJointTargets  # noqa: E402

B = spec.BOUNCE
RPM = 2 * np.pi / 60
RATED_TAU = np.array([11.0, 11.0, 11.0, 5.0, 5.0, 5.0])
RATED_SPEED = np.array([100, 100, 100, 260, 260, 260]) * RPM
NOLOAD_SPEED = np.array([480, 480, 480, 315, 315, 315]) * RPM


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", type=Path, default=None)
    a = ap.parse_args()

    import mujoco
    import onnxruntime as ort

    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    m = scene.build_model()
    d = mujoco.MjData(m)
    rng = np.random.default_rng(a.seed)
    qadr = np.array([m.joint(n).qposadr[0] for n in spec.JOINT_NAMES])
    vadr = np.array([m.joint(n).dofadr[0] for n in spec.JOINT_NAMES])
    act = np.array([m.actuator(f"{n}_motor").id for n in spec.JOINT_NAMES])
    bj = m.body_jntadr[m.body("ball").id]
    bq, bv = m.jnt_qposadr[bj], m.jnt_dofadr[bj]
    pid = m.body(spec.PADDLE_LINK).id
    sub = int(round(spec.CONTROL_DT / m.opt.timestep))
    proc = EmaJointTargets(B.JOINT_LIMITS, B.EMA_ALPHA)
    dqs, taus, paddle_v, tgt_rate, survived = [], [], [], [], []
    for ep in range(a.episodes):
        mujoco.mj_resetData(m, d)
        d.qpos[qadr] = B.DEFAULT_JOINT_POS + rng.uniform(-0.05, 0.05, 6)
        mujoco.mj_forward(m, d)
        home = d.xpos[pid].copy()
        d.qpos[bq:bq + 3] = home + [0, 0, B.BALL_RADIUS + B.SPAWN_HEIGHT] + rng.uniform([-0.02, -0.02, -0.05], [0.02, 0.02, 0.05])
        d.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
        d.qvel[bv:bv + 6] = 0
        mujoco.mj_forward(m, d)
        proc.reset(d.qpos[qadr])
        prev_tgt = d.qpos[qadr].copy()
        t_alive = 0.0
        for step in range(int(B.EPISODE_S / spec.CONTROL_DT)):
            q, dq = d.qpos[qadr].copy(), d.qvel[vadr].copy()
            obs = np.concatenate([q - B.DEFAULT_JOINT_POS, dq, d.qpos[bq:bq + 3], d.qvel[bv:bv + 3], proc.last_raw])
            tgt = proc(sess.run(None, {inp.name: obs.astype(np.float32)[None]})[0][0])
            tgt_rate.append(np.abs(tgt - prev_tgt) / spec.CONTROL_DT)
            prev_tgt = tgt.copy()
            for _ in range(sub):
                kp_part = np.clip(spec.MIT_KP * (tgt - d.qpos[qadr]), -spec.EFFORT_LIMIT, spec.EFFORT_LIMIT)
                d.ctrl[act] = kp_part
                mujoco.mj_step(m, d)
                dq = d.qvel[vadr].copy()
                dqs.append(dq)
                taus.append(kp_part - spec.MIT_KD * dq)  # what the motor is asked to produce
                jac = np.zeros((3, m.nv))
                mujoco.mj_jacBodyCom(m, d, jac, None, pid)
                paddle_v.append(np.linalg.norm(jac @ d.qvel))
            t_alive = (step + 1) * spec.CONTROL_DT
            h = d.qpos[bq + 2] - d.xpos[pid][2]
            if h < -0.03 or np.linalg.norm(d.qpos[bq:bq + 2] - home[:2]) > 0.25:
                break
        survived.append(t_alive)
    dq, tau = np.abs(np.array(dqs)), np.abs(np.array(taus))
    tr = np.array(tgt_rate)
    rms = np.sqrt(np.mean(np.array(taus) ** 2, axis=0))
    power = np.abs(np.array(taus) * np.array(dqs))
    print(f"{len(survived)} episodes, survived {np.mean(survived):.1f} s on average; "
          f"{len(dqs)} physics samples ({len(dqs) * m.opt.timestep:.0f} s)\n")
    hdr = ("joint", "motor", "|dq| p99", "|dq| max", "rated/no-load spd", "|tau| p99", "|tau| max", "tau RMS",
           "rated/peak tau", "t>rated", "P max W", "|dq*/dt| p99")
    print(" | ".join(hdr))
    for j, n in enumerate(spec.JOINT_NAMES):
        motor = "RS-06" if j < 3 else "RS-00"
        print(f"{n} | {motor} | {np.percentile(dq[:, j], 99):5.2f} | {dq[:, j].max():5.2f} | "
              f"{RATED_SPEED[j]:4.1f}/{NOLOAD_SPEED[j]:4.1f} rad/s | {np.percentile(tau[:, j], 99):5.2f} | "
              f"{tau[:, j].max():5.2f} | {rms[j]:5.2f} | {RATED_TAU[j]:4.1f}/{spec.EFFORT_LIMIT[j]:4.1f} N*m | "
              f"{np.mean(tau[:, j] > RATED_TAU[j]) * 100:4.1f}% | {power[:, j].max():5.1f} | {np.percentile(tr[:, j], 99):5.2f}")
    pv = np.array(paddle_v)
    print(f"\npaddle speed: p99 {np.percentile(pv, 99):.2f} m/s, max {pv.max():.2f} m/s")
    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
        sign_dq, sign_tau = np.array(dqs), np.array(taus)
        for j, ax in enumerate(axes.flat):
            ax.plot(sign_dq[::4, j], sign_tau[::4, j], ".", ms=1.2, alpha=0.3, color="#1565c0")
            w = np.linspace(-NOLOAD_SPEED[j], NOLOAD_SPEED[j], 200)
            env = spec.EFFORT_LIMIT[j] * np.clip(1 - np.abs(w) / NOLOAD_SPEED[j], 0, 1)
            ax.plot(w, env, "--", color="#c62828", lw=1, label="peak torque, linear drop to no-load speed (rough)")
            ax.plot(w, -env, "--", color="#c62828", lw=1)
            ax.axhline(RATED_TAU[j], color="#2e7d32", lw=0.8, label="rated torque")
            ax.axhline(-RATED_TAU[j], color="#2e7d32", lw=0.8)
            lim = max(4.0, np.percentile(np.abs(sign_dq[:, j]), 99.9) * 1.6)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-spec.EFFORT_LIMIT[j] * 1.1, spec.EFFORT_LIMIT[j] * 1.1)
            ax.set_title(f"{spec.JOINT_NAMES[j]} ({'RS-06' if j < 3 else 'RS-00'})")
            ax.set_xlabel("joint speed [rad/s]")
            ax.set_ylabel("torque asked by MIT PD [N*m]")
            ax.grid(alpha=0.3)
        axes.flat[0].legend(fontsize=7, loc="lower left")
        fig.suptitle("Bounce v4 in MuJoCo: every physics step's (speed, torque) per joint vs. motor limits")
        a.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.plot, dpi=130)
        print(f"saved {a.plot}")


if __name__ == "__main__":
    main()
