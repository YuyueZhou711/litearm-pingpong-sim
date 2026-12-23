#!/usr/bin/env python3
"""Render an MP4 of a bounce policy in the MuJoCo sim2sim scene: side view + 3/4 view + ball-height plot.

Same policy loop as tools/sim2sim_bounce.py (same observation, EMA, PD), so what you see is what it measures.

    MUJOCO_GL=egl python tools/render_bounce_video.py --onnx deploy/policies/bounce_v4_tcp_it1499.onnx \
        -o docs/media/bounce_v4_mujoco.mp4
    # 4x slow motion of 2.5 s starting at t = 3 s
    MUJOCO_GL=egl python tools/render_bounce_video.py --onnx ... -o slow.mp4 --slowmo 4 --start 3 --duration 2.5
    # with perception errors (80 ms delay, 10 mm noise, 2 cm calibration bias)
    MUJOCO_GL=egl python tools/render_bounce_video.py --onnx ... -o hard.mp4 \
        --obs-delay-steps 4 --ball-pos-noise 0.01 --ball-pos-bias 0.02
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import deque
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
VIEW_W, VIEW_H, PLOT_H = 640, 480, 224
FPS = int(round(1.0 / spec.CONTROL_DT))  # 50
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def font(size: int):
    from PIL import ImageFont

    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_plot(img, x0: int, y0: int, w: int, h: int, ts, hs, hit_ts, t_now: float, f_small, target=B.TARGET_APEX) -> None:
    """Ball height above the paddle face over the whole episode."""
    from PIL import ImageDraw

    dr = ImageDraw.Draw(img)
    dr.rectangle([x0, y0, x0 + w, y0 + h], fill=(250, 250, 250))
    L, R, T, Bm = 70, 20, 30, 34
    pw, ph = w - L - R, h - T - Bm
    y_lo, y_hi = -0.02, 0.35

    def X(t):
        return x0 + L + pw * t / B.EPISODE_S

    def Y(v):
        return y0 + T + ph * (1 - (np.clip(v, y_lo, y_hi) - y_lo) / (y_hi - y_lo))

    for v in (0.0, 0.1, 0.2, 0.3):
        dr.line([X(0), Y(v), X(B.EPISODE_S), Y(v)], fill=(225, 225, 225))
        dr.text((x0 + 8, Y(v) - 10), f"{v:.1f} m", fill=(90, 90, 90), font=f_small)
    for s in range(0, int(B.EPISODE_S) + 1, 2):
        dr.text((X(s) - 8, y0 + h - Bm + 6), f"{s} s", fill=(90, 90, 90), font=f_small)
    if target is not None:  # target apex
        tx = X(0)
        while tx < X(B.EPISODE_S):
            dr.line([tx, Y(target), min(tx + 8, X(B.EPISODE_S)), Y(target)], fill=(46, 160, 67), width=2)
            tx += 14
        dr.text((X(B.EPISODE_S) - 150, Y(target) - 24), f"目标最高点 {target:.2f} m", fill=(46, 140, 67), font=f_small)
    for th in hit_ts:
        dr.line([X(th), Y(0.0) - 6, X(th), Y(0.0) + 6], fill=(200, 60, 40), width=2)
    if len(ts) > 1:
        dr.line([(X(t), Y(v)) for t, v in zip(ts, hs)], fill=(21, 101, 192), width=2)
    dr.line([X(t_now), y0 + T, X(t_now), y0 + h - Bm], fill=(120, 120, 120))
    dr.text((x0 + L, y0 + 4), "球离拍面的高度（蓝）  触拍反弹时刻（红）", fill=(40, 40, 40), font=f_small)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--slowmo", type=int, default=1, help="frames per 20 ms control step (4 = 4x slow motion)")
    ap.add_argument("--start", type=float, default=0.0, help="s, first rendered sim time")
    ap.add_argument("--duration", type=float, default=None, help="s of sim time to render (default: to the end)")
    ap.add_argument("--restitution-damping", type=float, default=scene.BALL_DAMPING)
    ap.add_argument("--ball-pos-noise", type=float, default=0.0)
    ap.add_argument("--obs-delay-steps", type=int, default=0)
    ap.add_argument("--ball-pos-bias", type=float, default=0.0)
    ap.add_argument("--label", default=None, help="condition text shown in the title bar")
    ap.add_argument("--task", choices=["bounce", "catch"], default="bounce",
                    help="catch: drop the ball like the catch task (spec.CATCH) and title it accordingly")
    ap.add_argument("--joint-friction", type=float, default=0.0, help="N*m Coulomb friction on every arm joint")
    ap.add_argument("--action-delay-ms", type=float, default=0.0, help="policy->motor delay (ms)")
    ap.add_argument("--title", default=None, help="policy name shown in the title bar")
    a = ap.parse_args()

    import imageio.v2 as imageio
    import mujoco
    import onnxruntime as ort
    from PIL import Image, ImageDraw

    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    m = scene.build_model(ball_damp=a.restitution_damping)
    d = mujoco.MjData(m)
    T = spec.CATCH if a.task == "catch" else B
    rng = np.random.default_rng(a.seed)
    qadr = np.array([m.joint(n).qposadr[0] for n in spec.JOINT_NAMES])
    vadr = np.array([m.joint(n).dofadr[0] for n in spec.JOINT_NAMES])
    act = np.array([m.actuator(f"{n}_motor").id for n in spec.JOINT_NAMES])
    bj = m.body_jntadr[m.body("ball").id]
    bq, bv = m.jnt_qposadr[bj], m.jnt_dofadr[bj]
    pid = m.body(spec.PADDLE_LINK).id
    sub = int(round(spec.CONTROL_DT / m.opt.timestep))
    render_at = set(np.linspace(sub / a.slowmo, sub, a.slowmo).round().astype(int) - 1)
    proc = EmaJointTargets(B.JOINT_LIMITS, B.EMA_ALPHA)

    # reset exactly like sim2sim_bounce.py
    d.qpos[qadr] = B.DEFAULT_JOINT_POS + rng.uniform(-0.05, 0.05, 6)
    mujoco.mj_forward(m, d)
    home = d.xpos[pid].copy()
    if a.task == "catch":
        lo, hi = T.SPAWN_HEIGHT_RANGE
        xy = T.SPAWN_XY_RANGE
        d.qpos[bq:bq + 3] = home + [rng.uniform(-xy, xy), rng.uniform(-xy, xy), T.BALL_RADIUS + rng.uniform(lo, hi)]
    else:
        d.qpos[bq:bq + 3] = home + [0, 0, B.BALL_RADIUS + B.SPAWN_HEIGHT] + rng.uniform([-0.02, -0.02, -0.05], [0.02, 0.02, 0.05])
    d.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
    d.qvel[bv:bv + 6] = 0
    d.qvel[bv:bv + 3] = (rng.uniform([-0.05, -0.05, -0.2], [0.05, 0.05, 0.0]) if a.task == "catch"
                         else rng.uniform([-0.1, -0.1, -0.3], [0.1, 0.1, 0.1]))
    m.dof_frictionloss[vadr] = a.joint_friction
    mujoco.mj_forward(m, d)
    proc.reset(d.qpos[qadr])
    ang = rng.uniform(0, 2 * np.pi)
    bias = a.ball_pos_bias * np.array([np.cos(ang), np.sin(ang), 0.0])

    r = mujoco.Renderer(m, height=VIEW_H, width=VIEW_W)
    side = mujoco.MjvCamera()
    side.type = mujoco.mjtCamera.mjCAMERA_FREE
    side.lookat[:] = [home[0] - 0.12, 0.0, home[2] + 0.02]
    side.distance, side.azimuth, side.elevation = 1.05, -90.0, -6.0
    persp = mujoco.MjvCamera()
    persp.type = mujoco.mjtCamera.mjCAMERA_FREE
    persp.lookat[:] = [home[0] - 0.05, home[1], home[2] + 0.05]
    persp.distance, persp.azimuth, persp.elevation = 0.75, -140.0, -22.0
    opt = mujoco.MjvOption()

    f_title, f_view, f_small = font(22), font(20), font(16)
    label = a.label or ("名义参数" if not (a.ball_pos_noise or a.obs_delay_steps or a.ball_pos_bias or a.joint_friction) else
                        f"关节摩擦 {a.joint_friction:.1f} N·m" if a.joint_friction and not (a.ball_pos_noise or a.obs_delay_steps) else
                        f"观测延迟 {a.obs_delay_steps * spec.CONTROL_DT * 1000:.0f} ms · 位置噪声 {a.ball_pos_noise * 1000:.0f} mm"
                        f" · 标定偏差 {a.ball_pos_bias * 100:.0f} cm")
    speed = "实时" if a.slowmo == 1 else f"{a.slowmo} 倍慢放"
    t_end = B.EPISODE_S if a.duration is None else min(B.EPISODE_S, a.start + a.duration)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(a.out, fps=FPS, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=16)
    hist, ts, hs, hit_ts = [], [], [], []
    pending, cur_tgt = deque(), d.qpos[qadr].copy()  # policy->motor delay queue
    hits, prev_vz, n_frames, dropped = 0, 0.0, 0, False
    for step in range(int(B.EPISODE_S / spec.CONTROL_DT)):
        t0 = step * spec.CONTROL_DT
        q, dq = d.qpos[qadr].copy(), d.qvel[vadr].copy()
        ball_p = d.qpos[bq:bq + 3].copy() + bias + rng.normal(0, a.ball_pos_noise, 3)
        hist.append(np.r_[ball_p, d.qvel[bv:bv + 3].copy()])
        ball = hist[max(0, len(hist) - 1 - a.obs_delay_steps)]
        obs = np.concatenate([q - B.DEFAULT_JOINT_POS, dq, ball, proc.last_raw]).astype(np.float32)
        tgt = proc(sess.run(None, {inp.name: obs[None]})[0][0])
        pending.append((t0 + a.action_delay_ms / 1000.0, tgt))
        for k in range(sub):
            while pending and pending[0][0] <= t0 + k * m.opt.timestep + 1e-9:
                cur_tgt = pending.popleft()[1]
            d.ctrl[act] = np.clip(spec.MIT_KP * (cur_tgt - d.qpos[qadr]), -spec.EFFORT_LIMIT, spec.EFFORT_LIMIT)
            mujoco.mj_step(m, d)
            t = t0 + (k + 1) * m.opt.timestep
            if k in render_at and a.start - 1e-9 <= t <= t_end + 1e-9:
                frame = Image.new("RGB", (2 * VIEW_W, VIEW_H + PLOT_H), (255, 255, 255))
                for i, cam in enumerate((side, persp)):
                    r.update_scene(d, camera=cam, scene_option=opt)
                    frame.paste(Image.fromarray(r.render()), (i * VIEW_W, 0))
                dr = ImageDraw.Draw(frame)
                dr.rectangle([0, 0, 2 * VIEW_W, 36], fill=(20, 20, 20))
                title = a.title or ("接球平衡 v1" if a.task == "catch" else "Bounce v4（TCP 底座球拍）")
                dr.text((12, 5), f"{title} · MuJoCo sim2sim · {label} · {speed}", fill=(255, 255, 255),
                        font=f_title)
                dr.text((2 * VIEW_W - 260, 5), f"t = {t:5.2f} s   {'反弹' if a.task == 'catch' else '击球'} {hits:2d}", fill=(255, 210, 80), font=f_title)
                dr.text((12, 44), "侧视", fill=(255, 255, 255), font=f_view)
                dr.text((VIEW_W + 12, 44), "斜视", fill=(255, 255, 255), font=f_view)
                draw_plot(frame, 0, VIEW_H, 2 * VIEW_W, PLOT_H, ts, hs, hit_ts, t, f_small, target=None if a.task == "catch" else B.TARGET_APEX)
                writer.append_data(np.asarray(frame))
                n_frames += 1
        paddle = d.xpos[pid]
        bp, vz = d.qpos[bq:bq + 3], d.qvel[bv + 2]
        h = bp[2] - paddle[2]
        t1 = t0 + spec.CONTROL_DT
        ts.append(t1)
        hs.append(h - B.BALL_RADIUS)
        if prev_vz < -0.1 and vz > 0.1 and h < B.BALL_RADIUS + 0.03:
            hits += 1
            hit_ts.append(t1)
        prev_vz = vz
        if h < -0.03 or bp[2] < 0.06 or np.linalg.norm(bp[:2] - home[:2]) > 0.25:
            dropped = True
            break
        if t1 >= t_end - 1e-9:
            break
    writer.close()
    print(f"saved {a.out}: {n_frames} frames ({n_frames / FPS:.1f} s video), sim {t1:.2f} s, hits {hits}, "
          f"{'DROPPED' if dropped else 'ball kept up'}")


if __name__ == "__main__":
    main()
