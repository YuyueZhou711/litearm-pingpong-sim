#!/usr/bin/env python3
"""Sim2sim: run a bounce policy exported from Isaac Lab (policy.onnx) in MuJoCo and measure it.

    python tools/sim2sim_bounce.py --onnx logs/rsl_rl/rebot_b601_bounce/<run>/exported/policy.onnx
    python tools/sim2sim_bounce.py --onnx ... --viewer                 # watch it
    python tools/sim2sim_bounce.py --onnx ... --restitution-damping 25 # less bouncy ball (e ~ 0.79)

Same URDF, same MIT-style PD (kd as joint damping, kp*(q* - q) clipped at the motor peak torque), same
observation vector and EMA action processing as the real-robot code (rebot_lab.policy_io). Only the physics
engine is different. A policy that only works in PhysX is exploiting the simulator and will not work on the
real arm either.

Metrics over N episodes (10 s each): survival time, paddle hits, apex height above the paddle.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))

import mujoco_bounce_scene as scene  # noqa: E402

from rebot_lab import spec  # noqa: E402
from rebot_lab.policy_io import EmaJointTargets  # noqa: E402

B = spec.BOUNCE


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--restitution-damping", type=float, default=scene.BALL_DAMPING)
    ap.add_argument("--ball-pos-noise", type=float, default=0.0, help="m, std added to the ball position obs")
    ap.add_argument("--obs-delay-steps", type=int, default=0, help="ball observation delay in policy steps")
    ap.add_argument("--ball-pos-bias", type=float, default=0.0,
                    help="m, constant offset per episode in a random horizontal direction (camera calibration error)")
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args()

    import mujoco
    import onnxruntime as ort

    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    if inp.shape[-1] != B.OBS_DIM:
        raise SystemExit(f"policy expects {inp.shape[-1]} observations, bounce task has {B.OBS_DIM}")

    m = scene.build_model(ball_damp=a.restitution_damping)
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
    viewer = None
    if a.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(m, d)
        with viewer.lock():  # look at the paddle from the front-left
            viewer.cam.lookat[:] = [0.30, 0.0, 0.40]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.1, -140.0, -20.0

    def reset():
        mujoco.mj_resetData(m, d)
        d.qpos[qadr] = B.DEFAULT_JOINT_POS + rng.uniform(-0.05, 0.05, 6)
        mujoco.mj_forward(m, d)
        home = d.xpos[pid].copy()
        d.qpos[bq:bq + 3] = home + [0, 0, B.BALL_RADIUS + B.SPAWN_HEIGHT] + rng.uniform([-0.02, -0.02, -0.05], [0.02, 0.02, 0.05])
        d.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
        d.qvel[bv:bv + 6] = 0
        d.qvel[bv:bv + 3] = rng.uniform([-0.1, -0.1, -0.3], [0.1, 0.1, 0.1])
        mujoco.mj_forward(m, d)
        proc.reset(d.qpos[qadr])
        return home

    results = []
    for ep in range(a.episodes):
        if viewer is not None and not viewer.is_running():
            break
        home = reset()
        wall_next = time.perf_counter()
        ang = rng.uniform(0, 2 * np.pi)
        bias = a.ball_pos_bias * np.array([np.cos(ang), np.sin(ang), 0.0])
        hist = []
        hits, apex, prev_vz, t_alive = 0, [], 0.0, 0.0
        for step in range(int(B.EPISODE_S / spec.CONTROL_DT)):
            q, dq = d.qpos[qadr].copy(), d.qvel[vadr].copy()
            ball_p = d.qpos[bq:bq + 3].copy() + bias + rng.normal(0, a.ball_pos_noise, 3)
            ball_v = d.qvel[bv:bv + 3].copy()
            hist.append(np.r_[ball_p, ball_v])
            ball = hist[max(0, len(hist) - 1 - a.obs_delay_steps)]
            obs = np.concatenate([q - B.DEFAULT_JOINT_POS, dq, ball, proc.last_raw]).astype(np.float32)
            raw = sess.run(None, {inp.name: obs[None]})[0][0]
            tgt = proc(raw)
            for _ in range(sub):
                qn = d.qpos[qadr]
                d.ctrl[act] = np.clip(spec.MIT_KP * (tgt - qn), -spec.EFFORT_LIMIT, spec.EFFORT_LIMIT)
                mujoco.mj_step(m, d)
            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.sync()
                # real-time pacing: without it the viewer plays ~20x too fast
                wall_next += spec.CONTROL_DT
                time.sleep(max(0.0, wall_next - time.perf_counter()))
            paddle = d.xpos[pid]
            bp, vz = d.qpos[bq:bq + 3], d.qvel[bv + 2]
            h = bp[2] - paddle[2]
            if prev_vz < -0.1 and vz > 0.1 and h < B.BALL_RADIUS + 0.03:
                hits += 1
            if prev_vz > 0 and vz <= 0:
                apex.append(h - B.BALL_RADIUS)
            prev_vz = vz
            t_alive = (step + 1) * spec.CONTROL_DT
            if h < -0.03 or bp[2] < 0.06 or np.linalg.norm(bp[:2] - home[:2]) > 0.25:
                break
        results.append((t_alive, hits, np.mean(apex) if apex else np.nan, np.std(apex) if apex else np.nan))
        print(f"episode {ep:2d}: survived {t_alive:5.2f} s, hits {hits:3d}, apex {results[-1][2]:.3f} m")

    if not results:
        return
    r = np.array(results, dtype=float)
    full = np.mean(r[:, 0] >= B.EPISODE_S - 1e-6)
    print(f"\nMuJoCo sim2sim over {len(r)} episodes: mean survival {r[:, 0].mean():.2f} s, "
          f"full 10 s episodes {full * 100:.0f}%, hits/episode {r[:, 1].mean():.1f}, "
          f"apex {np.nanmean(r[:, 2]):.3f} +- {np.nanmean(r[:, 3]):.3f} m")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
