#!/usr/bin/env python3
"""Evaluate the rsl_rl checkpoints of a training run, iteration by iteration, in the MuJoCo sim2sim scene.

Shows how the policy improves during training (iteration 0 = random network) and checks that the exported
ONNX is exactly the final checkpoint's actor. MuJoCo was never used for training, so good numbers here can
only come from a policy that really learned to bounce.

    python tools/eval_checkpoints_mujoco.py \
        logs/rsl_rl/rebot_b601_bounce/2026-12-04_01-03-24_v4_tcp_il3 --iters 0 100 200 500 1499 \
        --onnx deploy/policies/bounce_v4_tcp_il3_it1499.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))

import mujoco_bounce_scene as scene  # noqa: E402

from rebot_lab import spec  # noqa: E402
from rebot_lab.policy_io import EmaJointTargets  # noqa: E402

B = spec.BOUNCE


def load_actor(path: Path) -> torch.nn.Sequential:
    """Deterministic actor (the Gaussian mean) from an rsl_rl 3.x or 5.x checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "actor_state_dict" in ck:  # rsl-rl >= 4
        sd, prefix = ck["actor_state_dict"], "mlp."
    else:  # rsl-rl 3.x
        sd, prefix = ck["model_state_dict"], "actor."
    idx = sorted({int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix) and k.endswith(".weight")})
    layers: list[torch.nn.Module] = []
    for n, i in enumerate(idx):
        w = sd[f"{prefix}{i}.weight"].clone().to(torch.float64)
        b = sd[f"{prefix}{i}.bias"].clone().to(torch.float64)
        if n == 0 and "obs_normalizer._mean" in sd and "obs_normalizer._std" in sd:
            mean = sd["obs_normalizer._mean"].reshape(-1).to(torch.float64)
            std = sd["obs_normalizer._std"].reshape(-1).to(torch.float64)
            scale = 1.0 / (std + 1e-2)  # RSL-RL EmpiricalNormalization default eps
            w = w * scale[None, :]
            b = b - w @ mean
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data.copy_(w.to(torch.float32))
        lin.bias.data.copy_(b.to(torch.float32))
        layers.append(lin)
        if n < len(idx) - 1:
            layers.append(torch.nn.ELU())
    return torch.nn.Sequential(*layers).eval()


def run(policy, episodes: int, seed: int):
    import mujoco

    m = scene.build_model()
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    qadr = np.array([m.joint(n).qposadr[0] for n in spec.JOINT_NAMES])
    vadr = np.array([m.joint(n).dofadr[0] for n in spec.JOINT_NAMES])
    act = np.array([m.actuator(f"{n}_motor").id for n in spec.JOINT_NAMES])
    bj = m.body_jntadr[m.body("ball").id]
    bq, bv = m.jnt_qposadr[bj], m.jnt_dofadr[bj]
    pid = m.body(spec.PADDLE_LINK).id
    sub = int(round(spec.CONTROL_DT / m.opt.timestep))
    proc = EmaJointTargets(B.JOINT_LIMITS, B.EMA_ALPHA)
    out = []
    for _ in range(episodes):
        mujoco.mj_resetData(m, d)
        d.qpos[qadr] = B.DEFAULT_JOINT_POS + rng.uniform(-0.05, 0.05, 6)
        mujoco.mj_forward(m, d)
        home = d.xpos[pid].copy()
        d.qpos[bq:bq + 3] = home + [0, 0, B.BALL_RADIUS + B.SPAWN_HEIGHT] + rng.uniform([-0.02, -0.02, -0.05], [0.02, 0.02, 0.05])
        d.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
        d.qvel[bv:bv + 3] = rng.uniform([-0.1, -0.1, -0.3], [0.1, 0.1, 0.1])
        mujoco.mj_forward(m, d)
        proc.reset(d.qpos[qadr])
        hits, apex, prev_vz, t_alive = 0, [], 0.0, 0.0
        for step in range(int(B.EPISODE_S / spec.CONTROL_DT)):
            obs = np.concatenate([d.qpos[qadr] - B.DEFAULT_JOINT_POS, d.qvel[vadr], d.qpos[bq:bq + 3], d.qvel[bv:bv + 3],
                                  proc.last_raw]).astype(np.float32)
            tgt = proc(policy(obs))
            for _ in range(sub):
                d.ctrl[act] = np.clip(spec.MIT_KP * (tgt - d.qpos[qadr]), -spec.EFFORT_LIMIT, spec.EFFORT_LIMIT)
                mujoco.mj_step(m, d)
            h = d.qpos[bq + 2] - d.xpos[pid][2]
            vz = d.qvel[bv + 2]
            if prev_vz < -0.1 and vz > 0.1 and h < B.BALL_RADIUS + 0.03:
                hits += 1
            if prev_vz > 0 and vz <= 0:
                apex.append(h - B.BALL_RADIUS)
            prev_vz = vz
            t_alive = (step + 1) * spec.CONTROL_DT
            if h < -0.03 or d.qpos[bq + 2] < 0.06 or np.linalg.norm(d.qpos[bq:bq + 2] - home[:2]) > 0.25:
                break
        out.append((t_alive, hits, np.mean(apex) if apex else np.nan))
    return np.array(out, dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--iters", type=int, nargs="+", default=[0, 100, 200, 500, 1499])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--onnx", type=Path, default=None, help="check that this ONNX equals the last checkpoint's actor")
    a = ap.parse_args()

    print(f"run: {a.run}")
    print("iteration | survived (s, mean of episodes) | full 10 s | hits/episode | apex above paddle")
    actor = None
    for it in a.iters:
        actor = load_actor(a.run / f"model_{it}.pt")
        with torch.no_grad():
            r = run(lambda o: actor(torch.from_numpy(o)[None])[0].numpy(), a.episodes, seed=0)
        print(f"{it:9d} | {r[:, 0].mean():5.2f} | {np.mean(r[:, 0] >= B.EPISODE_S - 1e-6) * 100:4.0f}% | "
              f"{r[:, 1].mean():5.1f} | {np.nanmean(r[:, 2]) if np.isfinite(r[:, 2]).any() else float('nan'):.3f} m", flush=True)
    if a.onnx is not None and actor is not None:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
        x = np.random.default_rng(1).normal(size=(200, 24)).astype(np.float32)
        y_onnx = np.concatenate([sess.run(None, {sess.get_inputs()[0].name: x[i:i + 1]})[0] for i in range(len(x))])
        with torch.no_grad():
            y_pt = actor(torch.from_numpy(x)).numpy()
        print(f"\nONNX {a.onnx.name} vs model_{a.iters[-1]}.pt actor on 200 random inputs: "
              f"max |difference| = {np.abs(y_onnx - y_pt).max():.2e}")


if __name__ == "__main__":
    main()
