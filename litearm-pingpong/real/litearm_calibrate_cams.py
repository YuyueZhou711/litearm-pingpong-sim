#!/usr/bin/env python3
"""Camera -> LiteArm SE base extrinsic calibration using the 7-DOF arm as the calibration rig.

Tape an orange ping-pong ball at the center of the penhold paddle face.
Use --camera-facing for the local mount with the red face along grasp_tcp -Z (Rx180).
The arm moves the paddle slowly through ~20 non-coplanar positions around Plan A
ready pose ([440, 0, 360] mm). At each pose, measured 7-DOF joint angles -> exact URDF FK ball center:
    P_ball = face_center(q_meas + level_offset) + (R_BALL + face_layer) * face_normal
Matched against detected ball pixels -> OpenCV PnP + LM refinement + leave-one-out mm check + D435i IMU
gravity-up check -> saves `logs/calib/cams_to_base.json` in the exact schema read by `tools/ball_stream.py`.

Supports:
  - D435i alone (default when no top USB camera is connected — sufficient for `tools/ball_stream.py` 90 fps IR stereo!)
  - D435i + optional top USB camera (auto-enabled if found or `--top-device N` passed, adds two-camera triangulation check)

Run with the vision venv (which has cv2 + pyrealsense2):
    PYTHONPATH=/usr/lib/python3/dist-packages /home/nextform/venvs/pyrualean/bin/python real/litearm_calibrate_cams.py --sim
    PYTHONPATH=/usr/lib/python3/dist-packages /home/nextform/venvs/pyrualean/bin/python real/litearm_calibrate_cams.py --port /dev/ttyACM0
"""

from __future__ import annotations

import argparse
import json
import select
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT / "tools"))

from litearm_driver import (  # noqa: E402
    DEFAULT_RAMP_SPEED,
    MAX_RAMP_SPEED,
    RealLiteArmDriver,
    load_level_offset,
    load_model_pose,
)
from rebot_lab import litearm as arm_cfg, spec  # noqa: E402
from color_ball import BallColor, learn  # noqa: E402
from two_camera_capture import DEFAULT_BOX, BallFinder, find_top_device  # noqa: E402

R_BALL = float(spec.BOUNCE.BALL_RADIUS)  # 0.020 m
OUT_DIR = ROOT / "logs" / "calib"
DEFAULT_OUT = OUT_DIR / "cams_to_base.json"
CALIB_FILE = ROOT / "logs" / "litearm" / "real_calib.json"
TOP_INTR = OUT_DIR / "top_intrinsics.json"
COLOR_WINDOW = "LiteArm cam calib: click the ball in each view | Enter = confirm | q = abort"
TW, TH = 1280, 720

# Non-coplanar paddle-center offsets (m, base frame) around READY_CENTER = [0.44, 0.0, 0.36], level face.
# Starts with tiny moves so early detections stay close to the seed pixel, then spans +-6 cm XY and -4..+8 cm Z.
OFFSETS = [
    (0.00, 0.00, 0.00),
    (0.02, 0.00, 0.00),
    (0.00, 0.02, 0.00),
    (-0.02, 0.00, 0.00),
    (0.00, -0.02, 0.00),
    (0.00, 0.00, 0.025),
    (0.05, 0.06, 0.00),
    (0.05, 0.00, 0.00),
    (0.05, -0.06, 0.00),
    (0.00, -0.06, 0.00),
    (-0.05, -0.06, 0.00),
    (-0.05, 0.00, 0.00),
    (-0.05, 0.06, 0.00),
    (0.00, 0.06, 0.00),
    (0.04, 0.05, 0.05),
    (-0.04, -0.05, 0.05),
    (0.00, 0.00, 0.08),
    (0.05, -0.05, 0.07),
    (-0.04, 0.05, 0.07),
    (0.00, 0.00, -0.04),
    (0.04, 0.04, -0.04),
    (-0.04, -0.04, -0.04),
]


def plan_calibration_targets(pose: arm_cfg.LiteArmPose, camera_facing=False,
                             tilt_deg: tuple[float, float] | None = None) -> list[tuple[tuple[float, float, float], np.ndarray]]:
    """Keep the ball grid fixed when tilting the face for the oblique D435i."""
    face_rot = np.eye(3)
    if tilt_deg is not None:
        roll, pitch = np.radians(tilt_deg)
        face_rot = cv2.Rodrigues(np.array([0., pitch, 0.]))[0] @ cv2.Rodrigues(np.array([roll, 0., 0.]))[0]
    elif camera_facing:
        # Tilt the hitting face toward the oblique D435i. Keep the Rx180 mount fixed.
        roll, pitch = np.radians([20.0, 25.0])
        face_rot = cv2.Rodrigues(np.array([0., pitch, 0.]))[0] @ cv2.Rodrigues(np.array([roll, 0., 0.]))[0]
    tcp_rot = face_rot @ arm_cfg.TCP_TO_FACE_ROT.T
    targets: list[tuple[tuple[float, float, float], np.ndarray]] = []
    q_center: np.ndarray | None = None
    for off in OFFSETS:
        ball_goal = arm_cfg.READY_CENTER + np.asarray(off) + [0., 0., R_BALL]
        face_goal = ball_goal - R_BALL * face_rot[:, 2]
        tcp_goal = face_goal - tcp_rot @ arm_cfg.TCP_TO_FACE
        seed = pose.ready.copy() if q_center is None else q_center.copy()
        q_sol, res = pose.ik.solve(seed, tcp_goal, tcp_rot, iters=60)
        if np.linalg.norm(res) < 1e-4:
            if q_center is None:
                q_center = q_sol.copy()
            targets.append((off, q_sol))
        else:
            print(f"  [skip] unreachable offset {off} (residual={np.linalg.norm(res):.4f})")
    return targets


def ball_center_base(pose: arm_cfg.LiteArmPose, q: np.ndarray, level_offset: np.ndarray, face_layer: float,
                     camera_facing=False) -> np.ndarray:
    # The measured joint angles already include any camera-facing tilt.
    c, R = pose.face(np.asarray(q, dtype=float) + level_offset)
    return c + (R_BALL + face_layer) * R[:, 2]


def pnp_solve(P, uv, K, dist):
    P, uv = np.asarray(P, np.float64), np.asarray(uv, np.float64)
    ok, rv, tv, inl = cv2.solvePnPRansac(P, uv, K, dist, reprojectionError=4.0, iterationsCount=300,
                                         flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None
    inl = inl.ravel() if inl is not None and len(inl) >= 4 else np.arange(len(P))
    rv, tv = cv2.solvePnPRefineLM(P[inl], uv[inl], K, dist, rv, tv)
    return rv, tv, inl


def fit_top_free(P, uv, f0: float = 800.0):
    K0 = np.array([[f0, 0, TW / 2], [0, f0, TH / 2], [0, 0, 1.0]])
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    _, K, dist, rv, tv = cv2.calibrateCamera([np.asarray(P, np.float32)], [np.asarray(uv, np.float32)],
                                             (TW, TH), K0, np.zeros(5), flags=flags)
    return K, dist.ravel(), rv[0], tv[0]


def solve_cam(P, uv, intr):
    if intr is not None:
        r = pnp_solve(P, uv, *intr)
        if r is None:
            return None
        return intr[0], intr[1], r[0], r[1], r[2]
    K, dist, rv, tv = fit_top_free(P, uv)
    return K, dist, rv, tv, np.arange(len(P))


def reproj_err(P, uv, K, dist, rv, tv):
    proj = cv2.projectPoints(np.asarray(P, np.float64), rv, tv, K, dist)[0].reshape(-1, 2)
    return np.linalg.norm(proj - np.asarray(uv), axis=1)


def viewing_ray(uv, K, dist, rv, tv):
    R = cv2.Rodrigues(rv)[0]
    x = cv2.undistortPoints(np.array([[uv]], np.float64), K, dist).ravel()
    d = R.T @ np.array([x[0], x[1], 1.0])
    return -R.T @ np.asarray(tv).ravel(), d / np.linalg.norm(d)


def closest_point(o1, d1, o2, d2):
    A = np.stack([d1, -d2], 1)
    s, *_ = np.linalg.lstsq(A, o2 - o1, rcond=None)
    return 0.5 * (o1 + s[0] * d1 + o2 + s[1] * d2)


def leave_one_out(P, uv, intr):
    out = []
    for i in range(len(P)):
        idx = [j for j in range(len(P)) if j != i]
        s = solve_cam([P[j] for j in idx], [uv[j] for j in idx], intr)
        if s is None:
            out.append((np.nan, np.nan, None))
            continue
        K, dist, rv, tv, _ = s
        e_px = float(reproj_err([P[i]], [uv[i]], K, dist, rv, tv)[0])
        o, dvec = viewing_ray(uv[i], K, dist, rv, tv)
        v = np.asarray(P[i]) - o
        e_mm = float(1000.0 * np.linalg.norm(v - (v @ dvec) * dvec))
        out.append((e_px, e_mm, s))
    return out


def hold(drv, q: np.ndarray, seconds: float) -> None:
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        drv.command(q)
        drv.tick()


def collect_frames(cam, n: int = 10, timeout: float = 4.0):
    frames, last = [], None
    t_end = time.time() + timeout
    while len(frames) < n and time.time() < t_end:
        img, k = cam.latest()
        if img is not None and k != last:
            frames.append(img)
            last = k
        else:
            time.sleep(0.005)
    return frames


def measure_color(cam, col: BallColor, n: int = 10, save: Path | None = None):
    frames = collect_frames(cam, n)
    if save is not None and frames:
        cv2.imwrite(str(save), frames[0])
    if not frames:
        return None, "no frames"
    hits = []
    for img in frames:
        b, _ = col.find(img)
        if b is not None:
            hits.append((b["u"], b["v"], b["r"]))
    if len(hits) < 0.6 * len(frames):
        return None, f"found {len(hits)}/{len(frames)}"
    h = np.array(hits)
    med = np.median(h, axis=0)
    good = np.hypot(h[:, 0] - med[0], h[:, 1] - med[1]) < 2.0
    if good.sum() < max(1, 0.6 * len(frames)):
        return None, "unstable"
    m = h[good].mean(axis=0)
    return {
        "u": float(m[0]),
        "v": float(m[1]),
        "r": float(m[2]),
        "std": float(h[good, :2].std(axis=0).max()),
    }, "ok"


def confirm_click_color(cams: dict, color_name: str, preview: Path | None = None, motion_check=None) -> dict[str, BallColor]:
    """Interactive click-to-learn ball color window for one or two cameras."""
    win = COLOR_WINDOW
    names = list(cams.keys())
    clicks: dict[str, tuple[int, int] | None] = {k: None for k in names}
    cols: dict[str, BallColor | None] = {k: None for k in names}
    # Keep the orange ball separate from the adjacent red rubber on the LiteArm paddle.
    seed_box = (10, 26, 100, 80) if color_name == "orange" else DEFAULT_BOX[color_name]
    seed_width = 6 if color_name == "orange" else 15
    finders = {k: BallFinder(*seed_box, r_range=(8, 42) if k == "d435" else (4, 45)) for k in names}
    widths = {}
    preview_saved = False
    if preview is not None:
        raw = preview.with_name("ready_color.png")
        if not cv2.imwrite(str(raw), cams["d435"].latest()[0]):
            raise RuntimeError(f"Cannot save D435i image to {raw}")
        print(f"Ready image: {raw}. Type 'ball X Y' to select the D435i ball.", flush=True)

    def on_mouse(ev, x, y, flags, param):
        nonlocal preview_saved
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        x_off = 0
        for name in names:
            w, h, sc = widths[name]
            if x_off <= x < x_off + w and y < h:
                clicks[name] = (int((x - x_off) / sc), int(y / sc))
                preview_saved = False
                return
            x_off += w

    cv2.resizeWindow(win, 678 * len(names), 768)
    cv2.setMouseCallback(win, on_mouse)
    deadline = time.monotonic() + 60.0
    try:
        while time.monotonic() < deadline:
            if motion_check is not None:
                motion_check()
            top_panels, bot_panels = [], []
            all_ok = True
            for name in names:
                img, _ = cams[name].latest()
                if img is None:
                    all_ok = False
                    continue
                if clicks[name] is None and cols[name] is None:
                    b = finders[name].find(img)
                    if b is not None:
                        clicks[name] = (b["u"], b["v"])
                if clicks[name] is not None:
                    cols[name], _ = learn(img, clicks[name], seed_hue_width=seed_width)
                    clicks[name] = None
                sc = 480.0 / img.shape[0]
                w_disp = int(round(img.shape[1] * sc))
                widths[name] = (w_disp, 480, sc)
                vis = img.copy()
                mask_vis = np.zeros_like(img)
                ok_one = False
                if cols[name] is not None:
                    mask = cols[name].mask(img)
                    mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                    b, _ = cols[name].find(img)
                    if b is not None and (name != "d435" or 8 <= b["r"] <= 42):
                        ok_one = True
                        cv2.circle(vis, (int(b["u"]), int(b["v"])), int(b["r"]), (0, 255, 0), 2)
                        cv2.putText(vis, f"{name}: ONE ball OK (r={b['r']:.1f})", (12, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    else:
                        cv2.putText(vis, f"{name}: click ball to refine", (12, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                else:
                    cv2.putText(vis, f"{name}: click the ball", (12, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                all_ok = all_ok and ok_one
                top_panels.append(cv2.resize(vis, (w_disp, 480)))
                bot_panels.append(cv2.resize(mask_vis, (w_disp, 480)))

            if top_panels:
                canvas = np.vstack([np.hstack(top_panels), np.hstack(bot_panels)])
                cv2.imshow(win, canvas)
                if preview is not None and all_ok and not preview_saved:
                    if not cv2.imwrite(str(preview), canvas):
                        raise RuntimeError(f"Cannot save confirmation image to {preview}")
                    print(f"Check {preview} then type 'confirm' in the terminal or press Enter in the window.", flush=True)
                    preview_saved = True
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                return {}
            if preview is not None and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line or line.strip() == "q":
                    return {}
                parts = line.split()
                if len(parts) == 3 and parts[0] == "ball" and all(v.isdecimal() for v in parts[1:]):
                    x, y = map(int, parts[1:])
                    if x < 848 and y < 480:
                        clicks["d435"] = (x, y)
                        preview_saved = False
                if line.strip() == "confirm" and preview_saved:
                    key = 13
            if key in (13, 10) and all_ok:
                return {k: cols[k] for k in names if cols[k] is not None}
        print("Ball confirmation timed out.")
        return {}
    finally:
        cv2.destroyWindow(win)


def solve_and_save(rows, d435_intr, top_intr, up_c, d435_factory, out_path: Path,
                   level_offset: np.ndarray, face_layer: float, truth=None, camera_facing=False,
                   ir_reference: Path | None = None) -> dict:
    res = {
        "robot": "litearm_se_7dof_plan_a",
        "face_normal_grasp_tcp": arm_cfg.TCP_TO_FACE_ROT[:, 2].tolist(),
        "camera_facing": camera_facing,
        "simulation": truth is not None,
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "points": rows,
        "level_offset_deg": np.degrees(level_offset).tolist(),
        "ball_radius_m": R_BALL,
        "face_layer_m": face_layer,
        "up_color": None if up_c is None else list(map(float, up_c)),
        "d435_intrinsics": {"K": np.asarray(d435_intr[0]).tolist(), "dist": np.asarray(d435_intr[1]).tolist()},
    }
    if ir_reference is not None:
        res["ref_frames"] = {"ir": str(ir_reference.resolve())}
    if d435_factory is not None:
        res["d435_factory"] = {
            "R_ir_c": np.asarray(d435_factory["R_ir_c"]).tolist(),
            "t_ir_c": np.asarray(d435_factory["t_ir_c"]).tolist(),
            "K_ir": np.asarray(d435_factory["K_ir"]).tolist(),
            "baseline": float(d435_factory["baseline"]),
        }

    sols = {}
    for name, intr in (("d435", d435_intr), ("top", top_intr)):
        obs_rows = [r for r in rows if r.get(name)]
        P = [np.array(r["P"]) for r in obs_rows]
        uv = [np.array([r[name]["u"], r[name]["v"]]) for r in obs_rows]
        if len(P) < 6:
            if name == "d435":
                print(f"[ERROR] {name}: only {len(P)} detections (need >= 6)")
            continue
        s = solve_cam(P, uv, intr)
        if s is None:
            print(f"[ERROR] {name}: PnP failed")
            continue
        K, dist, rv, tv, inl = s
        e = reproj_err(P, uv, K, dist, rv, tv)
        loo = leave_one_out(P, uv, intr)
        e_mm = np.array([x[1] for x in loo])
        R = cv2.Rodrigues(rv)[0]
        C = -R.T @ tv.ravel()
        sols[name] = (K, dist, rv, tv, loo)
        print(f"[{name}] {len(P)} pts (inliers {len(inl)}): reproj med={np.median(e):.2f}px max={e.max():.2f}px | "
              f"LOO med={np.nanmedian(e_mm):.2f}mm max={np.nanmax(e_mm):.2f}mm | "
              f"cam_pos=({C[0]:+.3f}, {C[1]:+.3f}, {C[2]:+.3f}) m")
        inl_set = set(int(x) for x in inl)
        for idx_p, (rp, em) in enumerate(zip(e, e_mm)):
            if rp > 1.8 or em > 2.2 or idx_p not in inl_set:
                off = obs_rows[idx_p]["offset"]
                print(f"   pt {obs_rows[idx_p]['k'] + 1:2d} off=({off[0]*100:+.0f},{off[1]*100:+.0f},{off[2]*100:+.0f})cm: "
                      f"reproj={rp:.2f}px LOO={em:.2f}mm inlier={idx_p in inl_set}")
        out = {
            "K": K.tolist(),
            "dist": np.asarray(dist).ravel().tolist(),
            "R_cam_from_base": R.tolist(),
            "t_cam_from_base": tv.ravel().tolist(),
            "cam_pos_base": C.tolist(),
            "n_points": len(P),
            "n_inliers": len(inl),
            "reproj_px_median": float(np.median(e)),
            "reproj_px_max": float(e.max()),
            "loo_mm_median": float(np.nanmedian(e_mm)),
            "loo_mm_max": float(np.max(e_mm)),
        }
        if name == "d435":
            out["stream"] = "color 848x480"
            if up_c is not None:
                z_cam = R @ np.array([0.0, 0.0, 1.0])
                ang = float(np.degrees(np.arccos(np.clip(z_cam @ up_c, -1.0, 1.0))))
                out["imu_vs_calib_up_deg"] = ang
                print(f"   IMU up vs calibrated robot +Z: {ang:.2f} deg (expect < 1.0 deg on level base)")
            if d435_factory is not None:
                R_ir_c = np.asarray(d435_factory["R_ir_c"])
                t_ir_c = np.asarray(d435_factory["t_ir_c"])
                R_ir = R_ir_c @ R
                t_ir = R_ir_c @ tv.ravel() + t_ir_c
                out["ir1"] = {
                    "K": np.asarray(d435_factory["K_ir"]).tolist(),
                    "R_cam_from_base": R_ir.tolist(),
                    "t_cam_from_base": t_ir.tolist(),
                    "baseline_m": float(d435_factory["baseline"]),
                    "note": "left infrared, from factory color->IR1 extrinsics",
                }
        else:
            out.update(width=TW, height=TH, intrinsics_from="charuco" if intr is not None else "arm points")
        if truth is not None and name in truth:
            Kt, Rt, tt = truth[name]
            ang = float(np.degrees(np.linalg.norm(cv2.Rodrigues(R @ Rt.T)[0])))
            Ct = -Rt.T @ tt
            print(f"   [sim] vs ground truth: pos_err={1000 * np.linalg.norm(C - Ct):.2f} mm, rot_err={ang:.3f} deg")
        res[name] = out

    if "d435" in sols and "top" in sols:
        errs = []
        Pd = [r for r in rows if r.get("d435")]
        Pt = [r for r in rows if r.get("top")]
        idx_d = {r["k"]: i for i, r in enumerate(Pd)}
        idx_t = {r["k"]: i for i, r in enumerate(Pt)}
        for r in rows:
            if r["k"] in idx_d and r["k"] in idx_t:
                sd = sols["d435"][4][idx_d[r["k"]]][2]
                st = sols["top"][4][idx_t[r["k"]]][2]
                if sd is None or st is None:
                    continue
                o1, d1 = viewing_ray((r["d435"]["u"], r["d435"]["v"]), sd[0], sd[1], sd[2], sd[3])
                o2, d2 = viewing_ray((r["top"]["u"], r["top"]["v"]), st[0], st[1], st[2], st[3])
                errs.append(1000.0 * np.linalg.norm(closest_point(o1, d1, o2, d2) - np.array(r["P"])))
        if errs:
            errs = np.array(errs)
            res["both"] = {
                "triangulation_mm_median": float(np.median(errs)),
                "triangulation_mm_max": float(errs.max()),
                "n": int(len(errs)),
                "pass": bool(np.median(errs) < 5.0 and errs.max() < 10.0),
            }
            print(f"[both] two-cam LOO triangulation: med={np.median(errs):.2f}mm max={errs.max():.2f}mm")

    if "d435" not in res or not rows[0].get("d435"):
        raise RuntimeError("D435i fit or central ball observation missing. Calibration not published.")
    if truth is None and (res["d435"]["n_inliers"] < 8 or not np.isfinite(res["d435"]["loo_mm_max"])
                          or res["d435"]["loo_mm_max"] > 3.0):
        if ir_reference is not None:
            dbg = ir_reference.with_name("failed_calib.json")
            dbg.write_text(json.dumps(res, indent=2) + "\n")
            print(f"Saved diagnostic failed calibration -> {dbg}")
        raise RuntimeError("D435i validation failed. Calibration not published.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pending = out_path.with_suffix(".tmp")
    pending.write_text(json.dumps(res, indent=2) + "\n")
    pending.replace(out_path)
    print(f"Saved calibration -> {out_path}")
    return res


def run_sim_self_test(pose: arm_cfg.LiteArmPose, targets, out_path: Path, camera_facing=False) -> None:
    """Offline end-to-end verification: 7-DOF IK + synthetic D435i PnP + IrBallLocator schema check."""
    rng = np.random.default_rng(42)
    K = np.array([[615.0, 0.0, 424.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]])
    dist = np.zeros(5)
    cam_pos = np.array([0.44, -0.82, 0.62])
    look = arm_cfg.READY_CENTER + np.array([0.0, 0.0, 0.12])
    z_axis = look - cam_pos
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, np.array([0.0, 0.0, 1.0]))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R_true = np.vstack([x_axis, y_axis, z_axis])
    t_true = -R_true @ cam_pos
    rv_true = cv2.Rodrigues(R_true)[0]

    rows = []
    for k, (off, qv) in enumerate(targets):
        P = ball_center_base(pose, qv, np.zeros(7), 0.0, camera_facing)
        uv = cv2.projectPoints(P.reshape(1, 3), rv_true, t_true, K, dist)[0].ravel()
        uv_noisy = uv + rng.normal(0.0, 0.35, 2)
        rows.append({
            "k": k,
            "offset": list(off),
            "q_cmd": qv.tolist(),
            "q_meas": qv.tolist(),
            "P": P.tolist(),
            "d435": {"u": float(uv_noisy[0]), "v": float(uv_noisy[1]), "r": 14.0, "std": 0.2},
        })
    d435_factory = {
        "R_ir_c": np.eye(3),
        "t_ir_c": np.array([-0.015, 0.0, 0.0]),
        "K_ir": np.array([[425.0, 0.0, 424.0], [0.0, 425.0, 240.0], [0.0, 0.0, 1.0]]),
        "baseline": 0.050,
    }
    res = solve_and_save(rows, (K, dist), None, R_true @ np.array([0.0, 0.0, 1.0]),
                         d435_factory, out_path, np.zeros(7), 0.0, truth={"d435": (K, R_true, t_true)},
                         camera_facing=camera_facing)

    # Verify compatibility with tools/ball_stream.py IrBallLocator!
    from ball_stream import IrBallLocator
    loc = IrBallLocator(res, {"g_lo": 150, "g_hi": 255, "r_ref": 14.0},
                        425.0, 425.0, 424.0, 240.0, 0.050)
    err_c0 = float(np.linalg.norm(loc.c0 - arm_cfg.READY_CENTER) * 1000.0)
    print(f"[sim] IrBallLocator c0={np.round(loc.c0 * 1000, 1)} mm (delta from READY_CENTER: {err_c0:.2f} mm) — OK!")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=None, help="Real LiteArm serial port (default auto-detect)")
    parser.add_argument("--speed", type=float, default=0.30, help=f"Slow ramp speed rad/s (max {MAX_RAMP_SPEED})")
    parser.add_argument("--settle", type=float, default=0.8, help="Settle hold time per calibration point (s)")
    parser.add_argument("--color", choices=list(DEFAULT_BOX.keys()), default="orange")
    parser.add_argument("--d435-only", action="store_true", help="Calibrate D435i only (skip top USB camera)")
    parser.add_argument("--no-imu", action="store_true", help="Skip the independent accelerometer check when IMU access is unavailable")
    parser.add_argument("--terminal-confirm", action="store_true", help="Save the marked Ready image and also accept confirmation in the terminal")
    parser.add_argument("--require-grip", action="store_true", help="Compatibility flag. Real runs always check LiteGrip.")
    parser.add_argument("--camera-facing", action="store_true",
                        help="Tilt the Rx180 red face toward the +X/-Y camera")
    parser.add_argument("--tilt-deg", default=None,
                        help="Optional custom face tilt 'roll,pitch' in deg toward camera (e.g. '-25,0' for +Y camera)")
    parser.add_argument("--top-device", type=int, default=None, help="Explicit /dev/videoN for optional top camera")
    parser.add_argument("--face-layer-mm", type=float, default=0.0, help="Extra tape/sheet thickness on paddle face (mm)")
    parser.add_argument("--calib", type=Path, default=CALIB_FILE, help="Optional level offset JSON")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sim", action="store_true", help="Offline dry-run verification without hardware")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation")
    args = parser.parse_args()

    if not 0 < args.speed <= MAX_RAMP_SPEED:
        parser.error(f"--speed must be in (0, {MAX_RAMP_SPEED}] rad/s")

    tilt_deg = None
    if args.tilt_deg is not None:
        parts = [float(x) for x in args.tilt_deg.split(",")]
        if len(parts) != 2:
            parser.error("--tilt-deg must be 'roll,pitch'")
        tilt_deg = (parts[0], parts[1])
        args.camera_facing = True

    pose, _ = load_model_pose()
    targets = plan_calibration_targets(pose, args.camera_facing, tilt_deg=tilt_deg)
    print(f"Planned {len(targets)}/{len(OFFSETS)} reachable 7-DOF calibration poses around READY_CENTER.")
    if len(targets) < 10:
        raise RuntimeError(f"Too few reachable calibration poses: {len(targets)}")

    if args.sim:
        sim_out = OUT_DIR / "sim_litearm_cams_to_base.json"
        run_sim_self_test(pose, targets, sim_out, args.camera_facing)
        return

    # Import hardware camera wrappers from calibrate_cams.py (D435Cam, TopCam).
    from calibrate_cams import D435Cam, TopCam
    from ball_stream import DEFAULT_IR_EXPOSURE_US, DEFAULT_IR_GAIN

    from litegrip_hold import check_grip
    print("LiteGrip:", check_grip())
    motion_check = check_grip

    level_offset = load_level_offset(args.calib, pose.ready)
    face_layer = args.face_layer_mm / 1000.0
    top_intr = None
    if TOP_INTR.exists():
        ti = json.loads(TOP_INTR.read_text())
        top_intr = (np.array(ti["K"]), np.array(ti["dist"]))

    print("Opening RealSense D435i ...")
    if args.no_imu:
        print("[D435i] IMU check disabled. Verify calibration using reprojection and leave-one-out errors.")
    d435 = D435Cam(use_imu=not args.no_imu)
    top = None
    if not args.d435_only:
        dev = args.top_device if args.top_device is not None else find_top_device()
        if dev is not None:
            try:
                top = TopCam(dev)
                print(f"Opened optional top camera on /dev/video{dev}.")
            except Exception as exc:
                print(f"Top camera skipped ({exc}); proceeding with D435i-only.")
        else:
            print("No top USB camera found; proceeding with D435i-only (sufficient for 90 fps IR stereo ball_stream.py).")

    cams = {"d435": d435}
    if top is not None:
        cams["top"] = top

    if not args.yes:
        ans = input("Ball taped to paddle center and workspace clear? Type 'yes' to move arm slowly: ").strip().lower()
        if ans != "yes":
            d435.close()
            if top is not None:
                top.close()
            print("Aborted.")
            return

    frames_dir = OUT_DIR / ("litearm_extrinsic_" + time.strftime("%Y%m%d_%H%M%S"))
    frames_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    up_c = None
    ir0_frame = None

    try:
        # Initialize the desktop and match the tracker's IR settings before enabling motors.
        cv2.namedWindow(COLOR_WINDOW, cv2.WINDOW_NORMAL)
        sensor = d435.pipe.get_active_profile().get_device().first_depth_sensor()
        sensor.set_option(d435.rs.option.enable_auto_exposure, 0)
        sensor.set_option(d435.rs.option.exposure, DEFAULT_IR_EXPOSURE_US)
        sensor.set_option(d435.rs.option.gain, DEFAULT_IR_GAIN)
        if len(collect_frames(d435, n=10)) < 10 or d435.latest_ir() is None:
            raise RuntimeError("Missing D435i color or infrared frames before calibration")
        with RealLiteArmDriver(port=args.port, max_joint_speed=args.speed, set_paddle_payload=True,
                               motion_check=motion_check) as drv:
            print(f"Moving slowly ({args.speed:.2f} rad/s) to first calibration pose ...")
            drv.ramp_to(targets[0][1] - level_offset, max_vel=args.speed)
            hold(drv, targets[0][1] - level_offset, 1.0)
            up_c = d435.up()

            preview = frames_dir / "ready_preview.png" if args.terminal_confirm else None
            cols = confirm_click_color(cams, args.color, preview, motion_check)
            if "d435" not in cols:
                print("Ball color not confirmed; parking safely.")
                return

            # Capture one IR1 frame at ready pose (ball taped on paddle center) to estimate IR gray window.
            ir0_frame = d435.latest_ir()

            print(f"\nCollecting {len(targets)} calibration points ...")
            for k, (off, qv) in enumerate(targets):
                q_cmd = qv - level_offset
                drv.ramp_to(q_cmd, max_vel=args.speed)
                hold(drv, q_cmd, args.settle)
                q_meas = np.mean([drv.state()[1] for _ in range(5)], axis=0)
                P = ball_center_base(pose, q_meas, level_offset, face_layer, args.camera_facing)
                row = {
                    "k": k,
                    "offset": list(off),
                    "q_cmd": q_cmd.tolist(),
                    "q_meas": q_meas.tolist(),
                    "P": P.tolist(),
                }
                for cname, cam in cams.items():
                    if cname not in cols:
                        continue
                    m, why = measure_color(cam, cols[cname], save=frames_dir / f"{k:02d}_{cname}.png")
                    row[cname] = m
                    if m is None:
                        row[cname + "_why"] = why
                q_after = np.mean([drv.state()[1] for _ in range(5)], axis=0)
                row["P_drift_mm"] = float(1000.0 * np.linalg.norm(
                    ball_center_base(pose, q_after, level_offset, face_layer, args.camera_facing) - P
                ))
                rows.append(row)
                d_str = f"({row['d435']['u']:.1f}, {row['d435']['v']:.1f})" if row.get("d435") else f"MISS ({row.get('d435_why')})"
                print(f"  pt {k + 1:2d}/{len(targets)} off=({100 * off[0]:+.0f},{100 * off[1]:+.0f},{100 * off[2]:+.0f})cm | "
                      f"D435i={d_str} | drift={row['P_drift_mm']:.2f}mm")

            drv.ramp_to(targets[0][1] - level_offset, max_vel=args.speed)
    finally:
        d435.close()
        if top is not None:
            top.close()

    if len(rows) >= 6:
        d435_factory = {
            "R_ir_c": d435.R_ir_c,
            "t_ir_c": d435.t_ir_c,
            "K_ir": d435.K_ir,
            "baseline": d435.baseline,
        }
        ir_reference = frames_dir / "ready_ir.png"
        if ir0_frame is None or not cv2.imwrite(str(ir_reference), ir0_frame):
            raise RuntimeError("Could not save IR calibration reference")
        (frames_dir / "raw_points.json").write_text(json.dumps(rows, indent=2) + "\n")
        res = solve_and_save(rows, (d435.K, d435.dist), top_intr, up_c, d435_factory,
                             args.out, level_offset, face_layer, camera_facing=args.camera_facing,
                             ir_reference=ir_reference)
        # Auto-derive IR gray-level window & pixel radius for `tools/ball_stream.py --box`.
        if ir0_frame is not None and "d435" in res and "ir1" in res["d435"] and rows:
            ir1 = res["d435"]["ir1"]
            K_ir = np.asarray(ir1["K"], float)
            R_ir = np.asarray(ir1["R_cam_from_base"], float)
            t_ir = np.asarray(ir1["t_cam_from_base"], float)
            P0 = np.asarray(rows[0]["P"], float)
            pc = R_ir @ P0 + t_ir
            if pc[2] > 0.1:
                u_ir = float(K_ir[0, 0] * pc[0] / pc[2] + K_ir[0, 2])
                v_ir = float(K_ir[1, 1] * pc[1] / pc[2] + K_ir[1, 2])
                r_ir = float(K_ir[0, 0] * R_BALL / pc[2])
                H, W = ir0_frame.shape[:2]
                yy, xx = np.ogrid[:H, :W]
                mask = (xx - u_ir) ** 2 + (yy - v_ir) ** 2 <= (0.65 * r_ir) ** 2
                vals = ir0_frame[mask]
                if vals.size >= 10:
                    g_lo = int(max(30, np.percentile(vals, 10) - 25))
                    g_hi = int(min(255, np.percentile(vals, 95) + 25))
                    box_path = args.out.parent / "ir_ball_box.json"
                    box_path.write_text(json.dumps({"g_lo": g_lo, "g_hi": g_hi, "r_ref": round(r_ir, 2)}, indent=2) + "\n")
                    print(f"Saved IR ball box -> {box_path} (g=[{g_lo}, {g_hi}], r_ref={r_ir:.1f} px)")


if __name__ == "__main__":
    main()
