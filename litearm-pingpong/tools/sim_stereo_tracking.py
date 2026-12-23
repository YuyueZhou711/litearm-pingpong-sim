#!/usr/bin/env python3
"""Offline test of the whole ball tracker on rendered stereo images, with exact ground truth.

MuJoCo renders the two D435i infrared cameras at 90 fps (848x480, grayscale, pixel noise), the detector finds the
ball in both images, the pair is triangulated, and the EKF fuses the measurements at their exposure times; every
measurement only becomes available `--latency-ms` after its exposure (USB + detection + triangulation).

    # tracker accuracy (the arm is driven by the policy with the TRUE ball state)
    python tools/sim_stereo_tracking.py --onnx deploy/policies/catch_v3_it1499.onnx --mode track --episodes 3
    # perception in the loop: the policy only sees the tracker output
    python tools/sim_stereo_tracking.py --onnx deploy/policies/catch_v3_it1499.onnx --mode loop --episodes 10

The ball is rendered white and self-lit: the stand-in for a white (or retro-reflective) ball under an IR
illuminator with a short exposure, i.e. the setup docs/04_vision_and_ekf.md recommends for the real camera.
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
from rebot_lab.catch_metrics import CatchEpisode, print_table  # noqa: E402
from rebot_lab.perception import BallDetector, BallEKF, Paddle, StereoCamera, look_at, match_stereo  # noqa: E402
from rebot_lab.policy_io import EmaJointTargets  # noqa: E402

C = spec.CATCH
PADDLE_RADIUS = 0.075


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--mode", choices=["track", "loop"], default="track")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=90.0)
    ap.add_argument("--latency-ms", type=float, default=25.0, help="exposure -> measurement available")
    ap.add_argument("--action-delay-ms", type=float, default=10.0, help="policy -> motor")
    ap.add_argument("--pixel-noise", type=float, default=2.0, help="gray-level noise std")
    ap.add_argument("--joint-friction", type=float, default=0.3)
    ap.add_argument("--cam-eye", type=float, nargs=3, default=[0.95, -0.45, 0.85])
    ap.add_argument("--cam-target", type=float, nargs=3, default=[0.44, 0.0, 0.42])
    ap.add_argument("--plot", type=Path, default=None, help="truth vs. estimate of the first episode")
    ap.add_argument("--debug-image", type=Path, default=None, help="left/right frame with the detections")
    a = ap.parse_args()

    import cv2
    import mujoco
    import onnxruntime as ort

    rng = np.random.default_rng(a.seed)
    cam = StereoCamera(T_base_cam=look_at(a.cam_eye, a.cam_target))
    m = scene.build_model(cameras=cam.mujoco_cameras(), ball_rgba=[1, 1, 1, 1], ball_emission=1.0)
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=cam.height, width=cam.width)
    cam_ids = [m.camera("stereo_left").id, m.camera("stereo_right").id]
    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    qadr = np.array([m.joint(n).qposadr[0] for n in spec.JOINT_NAMES])
    vadr = np.array([m.joint(n).dofadr[0] for n in spec.JOINT_NAMES])
    act = np.array([m.actuator(f"{n}_motor").id for n in spec.JOINT_NAMES])
    m.dof_frictionloss[vadr] = a.joint_friction
    bj = m.body_jntadr[m.body("ball").id]
    bq, bv = m.jnt_qposadr[bj], m.jnt_dofadr[bj]
    pid = m.body(spec.PADDLE_LINK).id
    dt, sub = m.opt.timestep, int(round(spec.CONTROL_DT / m.opt.timestep))
    proc = EmaJointTargets(C.JOINT_LIMITS, C.EMA_ALPHA)
    det = BallDetector(polarity="bright", threshold=200)

    def paddle_now() -> Paddle:
        jac = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, jac, None, pid)
        return Paddle(d.xpos[pid].copy(), d.xmat[pid].reshape(3, 3)[:, 2].copy(), jac @ d.qvel, PADDLE_RADIUS)

    def grab() -> list[np.ndarray]:
        imgs = []
        for cid in cam_ids:
            renderer.update_scene(d, camera=cid)
            g = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2GRAY).astype(np.float32)
            imgs.append(np.clip(g + rng.normal(0, a.pixel_noise, g.shape), 0, 255).astype(np.uint8))
        return imgs

    def measure(imgs, ekf: BallEKF, t: float):
        """Detect in both images (window around the prediction when tracking), match the pair, triangulate."""
        pred = ekf.query(t)[0] if ekf.initialized and t - ekf.last_meas_t < 0.15 else None
        if pred is not None:
            uL, v, uR, _ = cam.project(pred)
            r = cam.radius_px(pred, C.BALL_RADIUS)
            half = int(max(30, 4 * r))
            cl = det.detect_all(imgs[0], center=(uL, v), half=half, expected_radius=r)
            cr = det.detect_all(imgs[1], center=(uR, v), half=half, expected_radius=r)
        else:  # acquisition: whole images, the stereo + size check picks the ball
            cl, cr = det.detect_all(imgs[0]), det.detect_all(imgs[1])
        hit = match_stereo(cam, cl, cr, C.BALL_RADIUS)
        found = [hit[1] if hit else None, hit[2] if hit else None]
        return (hit[0] if hit else None), found

    stats = {"frames": 0, "both": 0, "tri_err": [], "pos_err_fly": [], "vel_err_fly": [], "pos_err_rest": [],
             "vel_err_rest": []}
    rows, log = [], None
    for ep in range(a.episodes):
        mujoco.mj_resetData(m, d)
        d.qpos[qadr] = C.DEFAULT_JOINT_POS + rng.uniform(-0.05, 0.05, 6)
        mujoco.mj_forward(m, d)
        home = d.xpos[pid].copy()
        lo, hi = C.SPAWN_HEIGHT_RANGE
        xy = C.SPAWN_XY_RANGE
        drop = home + [rng.uniform(-xy, xy), rng.uniform(-xy, xy), C.BALL_RADIUS + rng.uniform(lo, hi)]
        d.qpos[bq:bq + 3] = drop
        d.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        proc.reset(d.qpos[qadr])
        ekf = BallEKF(ball_radius=C.BALL_RADIUS)
        # the ball is held still above the paddle for 0.1 s before the release: the tracker locks on
        for j in range(int(0.1 * a.fps)):
            p, _ = measure(grab(), ekf, -0.1 + j / a.fps)
            if p is not None:
                ekf.update(-0.1 + j / a.fps, p, cam.meas_cov(p), paddle_now())
        if ekf.initialized:
            ekf.x[3:] = 0.0
        if ep == 0:
            print(f"pre-roll: tracker {'locked at ' + str(np.round(ekf.x[:3], 4)) if ekf.initialized else 'NOT locked'}, "
                  f"ball at {np.round(drop, 4)}", flush=True)
        d.qvel[bv:bv + 3] = rng.uniform([-0.05, -0.05, -0.2], [0.05, 0.05, 0.0])
        queue: deque = deque()  # (available time, exposure time, measurement, paddle at exposure)
        pending, cur_tgt = deque(), d.qpos[qadr].copy()
        next_frame, t = 0.0, 0.0
        e = CatchEpisode()
        if ep == 0:
            log = {"t": [], "true_p": [], "true_v": [], "est_p": [], "est_v": [], "meas_t": [], "meas_p": []}
        for step in range(int(C.EPISODE_S / spec.CONTROL_DT)):
            t_q = step * spec.CONTROL_DT
            while queue and queue[0][0] <= t_q + 1e-9:
                _, tm, z, pad = queue.popleft()
                ekf.update(tm, z, cam.meas_cov(z), pad)
            est = ekf.query(t_q, paddle_now()) if ekf.initialized else None
            true_p, true_v = d.qpos[bq:bq + 3].copy(), d.qvel[bv:bv + 3].copy()
            if est is not None:
                h_true = np.dot(true_p - d.xpos[pid], d.xmat[pid].reshape(3, 3)[:, 2]) - C.BALL_RADIUS
                key = "fly" if h_true > 0.005 else "rest"
                stats[f"pos_err_{key}"].append(np.linalg.norm(est[0] - true_p))
                stats[f"vel_err_{key}"].append(np.linalg.norm(est[1] - true_v))
                if ep == 0:
                    for k_, v_ in (("t", t_q), ("true_p", true_p), ("true_v", true_v), ("est_p", est[0]), ("est_v", est[1])):
                        log[k_].append(v_)
            if a.mode == "loop":
                ball_p, ball_v = est if est is not None else (drop, np.zeros(3))
            else:
                ball_p, ball_v = true_p, true_v
            obs = np.concatenate([d.qpos[qadr] - C.DEFAULT_JOINT_POS, d.qvel[vadr], ball_p, ball_v, proc.last_raw])
            tgt = proc(sess.run(None, {inp.name: obs.astype(np.float32)[None]})[0][0])
            pending.append((t_q + a.action_delay_ms / 1000.0, tgt))
            for k in range(sub):
                while pending and pending[0][0] <= t + 1e-9:
                    cur_tgt = pending.popleft()[1]
                d.ctrl[act] = np.clip(spec.MIT_KP * (cur_tgt - d.qpos[qadr]), -spec.EFFORT_LIMIT, spec.EFFORT_LIMIT)
                mujoco.mj_step(m, d)
                t += dt
                if t + 1e-9 >= next_frame:  # camera exposure
                    imgs = grab()
                    p, found = measure(imgs, ekf, t)
                    stats["frames"] += 1
                    if p is not None:
                        stats["both"] += 1
                        stats["tri_err"].append(p - d.qpos[bq:bq + 3])
                        queue.append((t + a.latency_ms / 1000.0, t, p, paddle_now()))
                        if ep == 0:
                            log["meas_t"].append(t)
                            log["meas_p"].append(p)
                    if a.debug_image is not None and ep == 0 and abs(t - 0.15) < 0.006:
                        vis = []
                        for img, f in zip(imgs, found):
                            c = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                            if f is not None:
                                cv2.circle(c, (int(round(f.u)), int(round(f.v))), int(round(f.radius_px)) + 4, (0, 0, 255), 2)
                            vis.append(c)
                        a.debug_image.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(a.debug_image), np.hstack(vis))
                    next_frame += 1.0 / a.fps
            rel = d.qpos[bq:bq + 3] - d.xpos[pid]
            h = rel[2] - C.BALL_RADIUS
            if h < -0.03 or d.qpos[bq + 2] < 0.06 or np.linalg.norm(d.qpos[bq:bq + 2] - home[:2]) > 0.25:
                break
            jac = np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, jac, None, pid)
            e.add((step + 1) * spec.CONTROL_DT, h, float(np.linalg.norm(rel[:2])),
                  float(np.linalg.norm(d.qvel[bv:bv + 3] - jac @ d.qvel)), float(d.qvel[bv + 2]))
        r = e.summary()
        rows.append(r)
        print(f"episode {ep}: ball kept {'yes' if r['kept'] else 'NO'} ({r['survived_s']:.2f} s), settled {r['t_settle']:.2f} s, "
              f"rejected measurements {ekf.n_rejected}", flush=True)

    tri = np.array(stats["tri_err"]) * 1000
    print(f"\n=== tracker ({a.mode} mode, camera {a.fps:.0f} fps, latency {a.latency_ms:.0f} ms, command delay "
          f"{a.action_delay_ms:.0f} ms, pixel noise {a.pixel_noise}) ===")
    print(f"frames with the ball found in BOTH images: {stats['both'] / max(stats['frames'], 1) * 100:.1f}%")
    if len(tri):
        print(f"raw triangulation error [mm]: mean {np.round(tri.mean(0), 2)}, std {np.round(tri.std(0), 2)} (x, y, z base)")
    for key, name in (("fly", "ball in flight"), ("rest", "ball on the paddle")):
        pe, ve = np.array(stats[f"pos_err_{key}"]) * 1000, np.array(stats[f"vel_err_{key}"])
        if len(pe):
            print(f"EKF at policy time, {name}: position error RMS {np.sqrt(np.mean(pe ** 2)):.1f} mm "
                  f"(p95 {np.percentile(pe, 95):.1f}), velocity error RMS {np.sqrt(np.mean(ve ** 2)):.3f} m/s "
                  f"(p95 {np.percentile(ve, 95):.3f})  [{len(pe)} samples]")
    print_table(rows, f"catch with the policy fed by {'the TRACKER' if a.mode == 'loop' else 'the TRUE ball state'}")

    if a.plot is not None and log and log["t"]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        tt = np.array(log["t"])
        tp, ep_, tv, ev = (np.array(log[k]) for k in ("true_p", "est_p", "true_v", "est_v"))
        mt, mp = np.array(log["meas_t"]), np.array(log["meas_p"])
        fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, constrained_layout=True)
        ax[0].plot(tt, tp[:, 2], "k-", lw=1.5, label="true ball z")
        ax[0].plot(mt, mp[:, 2], ".", ms=3, color="#9e9e9e", label="stereo measurement (at exposure time)")
        ax[0].plot(tt, ep_[:, 2], "-", color="#1565c0", lw=1.2, label=f"EKF at policy time (latency {a.latency_ms:.0f} ms compensated)")
        ax[0].set_ylabel("z [m]")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        ax[1].plot(tt, tv[:, 2], "k-", lw=1.5, label="true vz")
        ax[1].plot(tt, ev[:, 2], "-", color="#1565c0", lw=1.2, label="EKF vz")
        ax[1].set_ylabel("vz [m/s]")
        ax[1].set_xlabel("time [s]")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        ax[1].set_xlim(0, min(3.0, tt[-1]))
        fig.suptitle(f"Stereo ball tracker on rendered D435i images ({a.mode} mode)")
        a.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.plot, dpi=130)
        print(f"saved {a.plot}")


if __name__ == "__main__":
    main()
