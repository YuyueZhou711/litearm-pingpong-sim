#!/usr/bin/env python3
"""Synthetic drop test on REAL camera frames: a 40 mm ball is rendered into a recorded D435i IR stereo stream
(correct disparity for its 3D position, 2 ms exposure motion blur, sensor noise), dropped from a height onto the
table and bouncing; the real-time pipeline (StereoBallFinder + BallEKF) runs on every frame. Since the true
trajectory is known, this measures detection rate, 3D / velocity error and -- most important for 90 fps -- the
processing time per frame on this computer, before any real ball is thrown.

    python tools/synth_drop_test.py --bag logs/camera/test_static.db3 --ball white
    python tools/synth_drop_test.py --bag logs/camera/test_static.db3 --ball black
    ... --ball white --peak-gray 90     # a white ball in poor light (dim)
    ... --pixel 560 420                 # drop onto another spot of the table (left-image pixel of the landing point)

Limits: no shadow, no spin, the ball is a perfect Lambertian sphere lit from the camera side; the background is the
real recorded scene (clutter, lamp spot, noise) but static.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))
from rebot_lab.perception.camera import StereoCamera  # noqa: E402
from rebot_lab.perception.ekf import BallEKF, Paddle  # noqa: E402
from rebot_lab.perception.stereo_finder import StereoBallFinder  # noqa: E402

G = np.array([0.0, 0.0, -9.81])


def world_from_cam(up: np.ndarray) -> np.ndarray:
    z = up / np.linalg.norm(up)
    x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    x /= np.linalg.norm(x)
    return np.vstack([x, np.cross(z, x), z])


def load_bag(path: Path, n_max: int):
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device_from_file(str(path), repeat_playback=False)
    prof = pipe.start(cfg)
    prof.get_device().as_playback().set_real_time(False)
    ir1 = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    ir2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
    K, base = ir1.get_intrinsics(), abs(ir1.get_extrinsics_to(ir2).translation[0])
    Ls, Rs = [], []
    try:
        while len(Ls) < n_max:
            fs = pipe.wait_for_frames(2000)
            Ls.append(np.asanyarray(fs.get_infrared_frame(1).get_data()).copy())
            Rs.append(np.asanyarray(fs.get_infrared_frame(2).get_data()).copy())
    except RuntimeError:
        pass
    pipe.stop()
    return Ls, Rs, K, base


def simulate(p0, v0, table_z, r, e, drag_k, t_end, dt=1e-4):
    """Ball center trajectory with drag and table bounces (restitution e, tangential friction 0.8)."""
    n = int(t_end / dt) + 1
    P, V = np.zeros((n, 3)), np.zeros((n, 3))
    p, v = np.array(p0, float), np.array(v0, float)
    for i in range(n):
        P[i], V[i] = p, v
        a = G - drag_k * np.linalg.norm(v) * v
        v = v + a * dt
        p = p + v * dt
        if p[2] - r < table_z and v[2] < 0:
            p[2] = table_z + r
            if -v[2] * e < 0.05:
                v = np.r_[0.9 * v[:2], 0.0]
            else:
                v = np.r_[0.8 * v[:2], -e * v[2]]
    return P, V


def render(img: np.ndarray, centers_px, r_px: float, peak: float, rng) -> np.ndarray:
    """Shaded sphere(s) averaged over the exposure (motion blur), 4x supersampled edges."""
    out = img.astype(np.float32)
    us, vs = [c[0] for c in centers_px], [c[1] for c in centers_px]
    x0, x1 = int(np.floor(min(us) - r_px - 3)), int(np.ceil(max(us) + r_px + 3))
    y0, y1 = int(np.floor(min(vs) - r_px - 3)), int(np.ceil(max(vs) + r_px + 3))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return img
    ss = 4
    ys, xs = np.mgrid[y0:y1:1.0 / ss, x0:x1:1.0 / ss]
    ys, xs = ys + 0.5 / ss - 0.5, xs + 0.5 / ss - 0.5
    cov = np.zeros_like(xs)
    shade = np.zeros_like(xs)
    for u, v in centers_px:
        d2 = ((xs - u) ** 2 + (ys - v) ** 2) / r_px ** 2
        inside = d2 < 1.0
        mu = np.sqrt(np.clip(1.0 - d2, 0, 1))  # cos of the surface normal to the view ray
        cov += inside
        shade += inside * (0.35 + 0.65 * mu)
    cov /= len(centers_px)
    shade /= len(centers_px)
    h, w = y1 - y0, x1 - x0
    cov = cov.reshape(h, ss, w, ss).mean(axis=(1, 3))
    shade = shade.reshape(h, ss, w, ss).mean(axis=(1, 3))
    ball = peak * shade / np.maximum(cov, 1e-6)
    patch = out[y0:y1, x0:x1]
    patch[:] = patch * (1 - cov) + ball * cov
    out[y0:y1, x0:x1] = cv2.GaussianBlur(patch, (3, 3), 0.6)
    out[y0:y1, x0:x1] += rng.normal(0, 2.0, (h, w)).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", type=Path, default=ROOT / "logs" / "camera" / "test_static.db3")
    ap.add_argument("--ball", choices=["white", "black"], default="white")
    ap.add_argument("--peak-gray", type=float, default=None, help="ball brightness (default 230 white / 12 black)")
    ap.add_argument("--polarity", choices=["auto", "dark", "bright"], default="auto")
    ap.add_argument("--table-z", type=float, default=-0.78, help="table plane in the gravity frame (camera at 0; -0.78 m measured from the resting ball)")
    ap.add_argument("--pixel", type=float, nargs=2, default=[330.0, 345.0], help="landing point, left-image pixel")
    ap.add_argument("--heights", type=float, nargs="+", default=[0.10, 0.20, 0.30], help="drop heights (ball bottom)")
    ap.add_argument("--restitution", type=float, default=0.88)
    ap.add_argument("--seconds", type=float, default=2.0, help="per drop")
    ap.add_argument("--fps", type=float, default=90.0)
    ap.add_argument("--exposure-ms", type=float, default=2.0)
    ap.add_argument("--latency-ms", type=float, default=0.0, help="extra delay added before processing (timing only)")
    ap.add_argument("--scene-gain", type=float, default=1.0,
                    help="scale the recorded scene (0.5 = half the exposure: the lamp spot on the table no longer saturates)")
    ap.add_argument("--no-bg", action="store_true", help="no running background model")
    ap.add_argument("--save", type=Path, default=None, help="save a picture of one frame with the detection")
    a = ap.parse_args()

    side = json.loads(a.bag.with_suffix(".json").read_text())
    Rw = world_from_cam(np.asarray(side["up_cam"], float))
    Ls, Rs, K, base = load_bag(a.bag, 400)
    Ls, Rs = Ls[10:], Rs[10:]  # skip the first frames (exposure settling)
    if a.scene_gain != 1.0:  # emulate a shorter exposure: the whole scene darker (the ball's peak-gray is set apart)
        Ls = [cv2.convertScaleAbs(x, alpha=a.scene_gain) for x in Ls]
        Rs = [cv2.convertScaleAbs(x, alpha=a.scene_gain) for x in Rs]
    T = np.eye(4)
    T[:3, :3] = Rw  # p_world = Rw @ p_cam
    cam = StereoCamera(width=848, height=480, fx=K.fx, fy=K.fy, cx=K.ppx, cy=K.ppy, baseline=base, T_base_cam=T)
    r = 0.020
    peak = a.peak_gray if a.peak_gray is not None else (230.0 if a.ball == "white" else 12.0)
    mass = 0.0027
    drag_k = 1.2 * 0.5 * np.pi * r ** 2 / (2 * mass)
    # landing point: left-image ray through --pixel hits the table plane
    ray_c = np.array([(a.pixel[0] - K.ppx) / K.fx, (a.pixel[1] - K.ppy) / K.fy, 1.0])
    ray_w = Rw @ ray_c
    s = a.table_z / ray_w[2]
    P_land = s * ray_w
    print(f"bag {a.bag.name}: {len(Ls)} frames, fx {K.fx:.1f}, baseline {1000 * base:.1f} mm; landing point "
          f"{np.round(P_land, 3)} m ({np.linalg.norm(P_land):.2f} m from the camera); ball {a.ball} peak {peak:.0f}")

    finder = StereoBallFinder(cam, ball_radius=r, polarity=a.polarity, shadow_dir=(0.3, 1.0))
    rng = np.random.default_rng(0)
    dt_f = 1.0 / a.fps
    table = Paddle(np.r_[0.0, 0.0, a.table_z], np.array([0.0, 0.0, 1.0]), np.zeros(3), 50.0)
    proc_ms, rows = [], []
    k_img = 0
    t_bg = -1.0
    if not a.no_bg:
        for k in range(30):  # 1/3 s of the empty scene first (the live tracker also starts before the ball comes)
            finder.update_background(t_bg + k / a.fps, Ls[k], Rs[k])
    saved = False
    for h in a.heights:
        v0 = np.r_[rng.normal(0, 0.05, 2), 0.0]
        P, V = simulate(P_land + np.r_[0, 0, r + h], v0, a.table_z, r, a.restitution, drag_k, a.seconds)
        ekf = BallEKF(ball_radius=r, restitution=0.85, drag_k=drag_k, q_acc=4.0, lost_s=0.25)
        n_frames = int(a.seconds * a.fps)
        for f in range(n_frames):
            t = f * dt_f
            # exposure: 5 sub-positions over [t - exp, t]; the frame timestamp is the middle of the exposure
            sub = [int(round((t + (j / 4 - 0.5) * a.exposure_ms / 1000) / 1e-4)) for j in range(5)]
            sub = [min(max(i, 0), len(P) - 1) for i in sub]
            i_mid = sub[2]
            L0, R0 = Ls[k_img % len(Ls)], Rs[k_img % len(Rs)]
            k_img += 1
            cL, cR = [], []
            for i in sub:
                uL, v, uR, _ = cam.project(P[i])
                cL.append((uL, v))
                cR.append((uR, v))
            rp = cam.radius_px(P[i_mid], r)
            L = render(L0, cL, rp, peak, rng)
            R = render(R0, cR, rp, peak, rng)
            t0 = time.perf_counter()
            pred = None
            if ekf.initialized and t - ekf.last_meas_t < 0.25:
                q = ekf.query(t, table)
                pred = None if q is None else q[0]
            hit = finder.find(L, R, pred)
            if not a.no_bg and f % 3 == 0:
                finder.update_background(h * 100 + t, L, R, hit)
            if hit is not None:
                ekf.update(t, hit.p, cam.meas_cov(hit.p, 0.2), table)
            est = ekf.query(t, table) if ekf.initialized else None
            proc_ms.append(1000 * (time.perf_counter() - t0))
            air = P[i_mid][2] - r - a.table_z > 0.01
            err = np.nan if hit is None else 1000 * np.linalg.norm(hit.p - P[i_mid])
            verr = np.nan if est is None else np.linalg.norm(est[1] - V[i_mid])
            rows.append((h, t, air, hit is not None, err, verr, np.linalg.norm(V[i_mid]),
                         np.nan if hit is None else hit.left.u - cL[2][0], hit is not None and hit.acquired))
            if a.save is not None and not saved and air and hit is not None and np.linalg.norm(V[i_mid]) > 1.5:
                vis = cv2.cvtColor(np.hstack([L, R]), cv2.COLOR_GRAY2BGR)
                for dd, off in ((hit.left, 0), (hit.right, 848)):
                    cv2.circle(vis, (int(round((dd.u + off) * 4)), int(round(dd.v * 4))), int(round(dd.radius_px * 4)),
                               (0, 0, 255), 1, cv2.LINE_AA, shift=2)
                cv2.putText(vis, f"synthetic {a.ball} ball, |v| = {np.linalg.norm(V[i_mid]):.2f} m/s, 3D error {err:.1f} mm",
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
                a.save.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(a.save), vis)
                saved = True
    finder.close()

    rows_a = np.array(rows, dtype=float)
    pm = np.array(proc_ms)
    budget = 1000.0 / a.fps
    print(f"\nprocessing per frame (finder + EKF, this PC): median {np.median(pm):.2f} ms, p95 {np.percentile(pm, 95):.2f}, "
          f"p99 {np.percentile(pm, 99):.2f}, max {pm.max():.2f} ms; under the {budget:.1f} ms budget: "
          f"{100 * np.mean(pm < budget):.1f}% of frames")
    print(f"{'drop cm':>7} {'phase':>6} {'frames':>6} {'found %':>7} {'3D err mm (med/p95)':>20} {'EKF |v| err m/s (med/p95)':>26}")
    for h in a.heights:
        for name, sel in (("flight", rows_a[:, 2] == 1), ("table", rows_a[:, 2] == 0)):
            m = (rows_a[:, 0] == h) & sel
            if not m.any():
                continue
            fnd = rows_a[m, 3] == 1
            e = rows_a[m, 4][fnd]
            ve = rows_a[m, 5]
            ve = ve[np.isfinite(ve)]
            print(f"{100 * h:7.0f} {name:>6} {m.sum():6d} {100 * fnd.mean():7.1f} "
                  f"{np.median(e) if len(e) else np.nan:9.1f} / {np.percentile(e, 95) if len(e) else np.nan:5.1f}       "
                  f"{np.median(ve) if len(ve) else np.nan:9.3f} / {np.percentile(ve, 95) if len(ve) else np.nan:5.3f}")
    fast = rows_a[:, 6] > 1.5
    if fast.any():
        print(f"ball faster than 1.5 m/s: found in {100 * np.mean(rows_a[fast, 3] == 1):.1f}% of {fast.sum()} frames")
    if a.save is not None and saved:
        print(f"saved {a.save}")


if __name__ == "__main__":
    main()
