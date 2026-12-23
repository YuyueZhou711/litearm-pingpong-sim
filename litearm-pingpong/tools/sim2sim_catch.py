#!/usr/bin/env python3
"""Sim2sim for the catch-and-balance task: run the ONNX policy in MuJoCo and measure it (no training ever used MuJoCo).

    python tools/sim2sim_catch.py --onnx deploy/policies/catch_v1_it1499.onnx --episodes 20
    python tools/sim2sim_catch.py --onnx ... --joint-friction 0.3      # real-arm-like Coulomb friction (N*m)
    python tools/sim2sim_catch.py --onnx ... --obs-delay-steps 2 --ball-pos-noise 0.005 --viewer

--joint-friction adds MuJoCo's dof frictionloss (a true Coulomb friction torque) on every arm joint. Isaac Lab did
NOT train with it (PhysX joint friction is a different model); the vendor measured 0.2-0.5 N*m per joint.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))

import mujoco_bounce_scene as scene  # noqa: E402

from rebot_lab import spec  # noqa: E402
from rebot_lab.catch_metrics import CatchEpisode, print_table  # noqa: E402
from rebot_lab.policy_io import EmaJointTargets  # noqa: E402

C = spec.CATCH


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--joint-friction", type=float, default=0.0, help="N*m Coulomb friction on every arm joint")
    ap.add_argument("--target-bias-deg", type=float, default=0.0, help="std of a constant per-episode target offset")
    ap.add_argument("--ball-pos-noise", type=float, default=0.0)
    ap.add_argument("--obs-delay-steps", type=int, default=0, help="camera->policy delay in policy steps (x 20 ms)")
    ap.add_argument("--action-delay-ms", type=float, default=0.0, help="policy->motor delay (ms, 0.5 ms resolution)")
    ap.add_argument("--viewer", action="store_true")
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
    m.dof_frictionloss[vadr] = a.joint_friction
    bj = m.body_jntadr[m.body("ball").id]
    bq, bv = m.jnt_qposadr[bj], m.jnt_dofadr[bj]
    pid = m.body(spec.PADDLE_LINK).id
    sub = int(round(spec.CONTROL_DT / m.opt.timestep))
    proc = EmaJointTargets(C.JOINT_LIMITS, C.EMA_ALPHA)
    viewer = None
    if a.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(m, d)
        with viewer.lock():
            viewer.cam.lookat[:] = [0.35, 0.0, 0.38]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.9, -140.0, -25.0
    rows, drift, margin = [], [], []
    for ep in range(a.episodes):
        if viewer is not None and not viewer.is_running():
            break
        mujoco.mj_resetData(m, d)
        d.qpos[qadr] = C.DEFAULT_JOINT_POS + rng.uniform(-0.05, 0.05, 6)
        mujoco.mj_forward(m, d)
        home = d.xpos[pid].copy()
        lo, hi = C.SPAWN_HEIGHT_RANGE
        d.qpos[bq:bq + 3] = home + [rng.uniform(-C.SPAWN_XY_RANGE, C.SPAWN_XY_RANGE),
                                    rng.uniform(-C.SPAWN_XY_RANGE, C.SPAWN_XY_RANGE), C.BALL_RADIUS + rng.uniform(lo, hi)]
        d.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
        d.qvel[bv:bv + 3] = rng.uniform([-0.05, -0.05, -0.2], [0.05, 0.05, 0.0])
        mujoco.mj_forward(m, d)
        proc.reset(d.qpos[qadr])
        bias = np.radians(a.target_bias_deg) * rng.standard_normal(6)
        pending, cur_tgt = deque(), d.qpos[qadr].copy()  # command delay queue: (apply time, target)
        hist, e = [], CatchEpisode()
        wall_next = time.perf_counter()
        for step in range(int(C.EPISODE_S / spec.CONTROL_DT)):
            ball = np.r_[d.qpos[bq:bq + 3] + rng.normal(0, a.ball_pos_noise, 3), d.qvel[bv:bv + 3]]
            hist.append(ball)
            ball = hist[max(0, len(hist) - 1 - a.obs_delay_steps)]
            obs = np.concatenate([d.qpos[qadr] - C.DEFAULT_JOINT_POS, d.qvel[vadr], ball, proc.last_raw]).astype(np.float32)
            tgt = proc(sess.run(None, {inp.name: obs[None]})[0][0]) + bias
            t_now = step * spec.CONTROL_DT
            pending.append((t_now + a.action_delay_ms / 1000.0, tgt))
            for k in range(sub):
                while pending and pending[0][0] <= t_now + k * m.opt.timestep + 1e-9:
                    cur_tgt = pending.popleft()[1]
                d.ctrl[act] = np.clip(spec.MIT_KP * (cur_tgt - d.qpos[qadr]), -spec.EFFORT_LIMIT, spec.EFFORT_LIMIT)
                mujoco.mj_step(m, d)
            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.sync()
                wall_next += spec.CONTROL_DT
                time.sleep(max(0.0, wall_next - time.perf_counter()))
            jac = np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, jac, None, pid)
            vrel = d.qvel[bv:bv + 3] - jac @ d.qvel
            rel = d.qpos[bq:bq + 3] - d.xpos[pid]
            h = rel[2] - C.BALL_RADIUS
            if h < -0.03 or d.qpos[bq + 2] < 0.06 or np.linalg.norm(d.qpos[bq:bq + 2] - home[:2]) > 0.25:
                break
            e.add((step + 1) * spec.CONTROL_DT, h, float(np.linalg.norm(rel[:2])), float(np.linalg.norm(vrel)),
                  float(d.qvel[bv + 2]))
        r = e.summary()
        rows.append(r)
        drift.append(np.linalg.norm(d.xpos[pid] - home) * 100)
        q = d.qpos[qadr]
        margin.append(np.minimum(q - C.JOINT_LIMITS[:, 0], C.JOINT_LIMITS[:, 1] - q))
        print(f"episode {ep:2d}: kept {'yes' if r['kept'] else 'NO '} ({r['survived_s']:5.2f} s), settled "
              f"{r['t_settle']:5.2f} s, offset {r['offset_cm_last5']:4.1f} cm, pumped {r['pumped_bounces']:.0f}")
    label = (f"MuJoCo catch sim2sim (joint friction {a.joint_friction} N*m, target bias {a.target_bias_deg} deg, "
             f"camera delay {a.obs_delay_steps * spec.CONTROL_DT * 1000:.0f} ms, command delay {a.action_delay_ms:.0f} ms, "
             f"ball noise {a.ball_pos_noise * 1000:.0f} mm)")
    print_table(rows, label)
    mg = np.array(margin)
    print(f"  paddle at episode end       : {np.mean(drift):.1f} cm from the home position (max {np.max(drift):.1f})")
    print(f"  joint margin to the window  : min over episodes per joint [rad] {np.round(mg.min(axis=0), 3)}")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
