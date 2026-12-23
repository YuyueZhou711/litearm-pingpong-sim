#!/usr/bin/env python3
"""Render a strip of MuJoCo frames of a bounce policy (for reports / sanity checks).

    MUJOCO_GL=egl python tools/render_bounce_strip.py --onnx <policy.onnx> -o logs/figures/fig_bounce_strip.png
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--start", type=float, default=2.0, help="s, first frame time")
    ap.add_argument("--every", type=float, default=0.06, help="s between frames")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()

    import mujoco
    import onnxruntime as ort
    from PIL import Image, ImageDraw

    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    m = scene.build_model()
    d = mujoco.MjData(m)
    qadr = np.array([m.joint(n).qposadr[0] for n in spec.JOINT_NAMES])
    vadr = np.array([m.joint(n).dofadr[0] for n in spec.JOINT_NAMES])
    act = np.array([m.actuator(f"{n}_motor").id for n in spec.JOINT_NAMES])
    bj = m.body_jntadr[m.body("ball").id]
    bq, bv = m.jnt_qposadr[bj], m.jnt_dofadr[bj]
    pid = m.body(spec.PADDLE_LINK).id
    sub = int(round(spec.CONTROL_DT / m.opt.timestep))
    proc = EmaJointTargets(B.JOINT_LIMITS, B.EMA_ALPHA)
    d.qpos[qadr] = B.DEFAULT_JOINT_POS
    mujoco.mj_forward(m, d)
    d.qpos[bq:bq + 3] = d.xpos[pid] + [0, 0, B.BALL_RADIUS + B.SPAWN_HEIGHT]
    d.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    proc.reset(d.qpos[qadr])

    r = mujoco.Renderer(m, height=360, width=320)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.30, 0.0, 0.42]
    cam.distance, cam.azimuth, cam.elevation = 0.95, -90.0, -8.0
    frames, times = [], [a.start + i * a.every for i in range(a.n)]
    t, k = 0.0, 0
    while k < len(times):
        q, dq = d.qpos[qadr].copy(), d.qvel[vadr].copy()
        obs = np.concatenate([q - B.DEFAULT_JOINT_POS, dq, d.qpos[bq:bq + 3], d.qvel[bv:bv + 3], proc.last_raw])
        tgt = proc(sess.run(None, {name: obs.astype(np.float32)[None]})[0][0])
        for _ in range(sub):
            d.ctrl[act] = np.clip(spec.MIT_KP * (tgt - d.qpos[qadr]), -spec.EFFORT_LIMIT, spec.EFFORT_LIMIT)
            mujoco.mj_step(m, d)
        t += spec.CONTROL_DT
        if t + 1e-9 >= times[k]:
            r.update_scene(d, camera=cam)
            img = Image.fromarray(r.render())
            ImageDraw.Draw(img).text((8, 8), f"t = {t:.2f} s", fill=(255, 255, 255))
            frames.append(img)
            k += 1
    cols = 6
    rows = (len(frames) + cols - 1) // cols
    strip = Image.new("RGB", (cols * 320, rows * 360), (0, 0, 0))
    for i, f in enumerate(frames):
        strip.paste(f, ((i % cols) * 320, (i // cols) * 360))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    strip.save(a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
