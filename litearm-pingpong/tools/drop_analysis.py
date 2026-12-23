#!/usr/bin/env python3
"""Drop recording -> the ball's 3D track in the ROBOT frame, the cameras' latency, the accuracy while it moves.

Input: a recording of tools/two_camera_capture.py in infrared mode (normally real/goto_pose.py --backend real
--record 25: ball resting on the levelled paddle, then dropped a few times), logs/calib/cams_to_base.json (both
cameras' poses) and the top camera intrinsics in it.

    python3 tools/drop_analysis.py [recording dir]        (default: the newest logs/camera/two_cam/*)

What it does (only frames with exactly ONE ball-like blob are used -- no guessing):
 1. D435i infrared stereo: left + right pixel -> 3D point in the left infrared camera (disparity) -> robot frame.
    Heights are relative to the ball resting on the paddle (reference step of the recording).
 2. Free flights: the track is cut at the bounces; each piece is fitted with p(t) = p0 + v t + a t^2 / 2 with ONE
    common acceleration a for all pieces. a should be gravity: |a| ~ 9.81 m/s^2 and pointing straight down in the
    robot frame -- an independent check of the whole calibration (scale, rotation), and the angle between a and the
    robot's -z says how much the robot base really is tilted against gravity. The fit residual = the 3D noise.
 3. Top camera latency: its frames carry only the host time when Python got them. Shifting them by L, the stereo
    track (step 2) is projected into the top image at (host time - L); the L with the smallest pixel error is the
    top camera's delay from exposure to Python. The remaining error = how well the two cameras agree in motion.
    (D435i frames carry the hardware exposure time: its delay is printed directly.)
 4. Detection rates during the flights (left image, stereo pairs, top camera).
Results: printed + drop_analysis.json + drop_analysis.png in the recording directory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "logs" / "calib" / "cams_to_base.json"


def newest() -> Path:
    ds = sorted(p for p in (ROOT / "logs" / "camera" / "two_cam").iterdir() if (p / "summary.json").exists())
    return ds[-1]


def dets(cam: dict, key="detections"):
    """(index, det) for frames with exactly one candidate."""
    out = []
    for i, d in enumerate((cam.get(key) or [])[:len(cam["th"])]):
        if d is not None and d.get("n_cand", 1) == 1:
            out.append((i, d))
    return out


COLUMN_HALF = 0.20  # work volume: +-20 cm around the paddle centre, 5 cm below to 70 cm above the face
COLUMN_Z = (-0.05, 0.70)


def column(C):
    """Paddle face centre (x, y, z) at the calibration's home point."""
    P0 = np.array(C["points"][0]["P"])
    return P0 - np.array([0.0, 0.0, C.get("ball_radius_m", 0.02) + C.get("face_layer_m", 0.0)])


def in_column(p, c0):
    return (abs(p[0] - c0[0]) < COLUMN_HALF and abs(p[1] - c0[1]) < COLUMN_HALF
            and COLUMN_Z[0] < p[2] - c0[2] < COLUMN_Z[1])


def cands(d):
    if d is None:
        return []
    if d.get("cands"):
        return [tuple(c[:2]) for c in d["cands"]]
    return [(d["u"], d["v"])] if d.get("u") is not None else []


def stereo_points_gated(S, C, stats=None):
    """Every left x right candidate pair on the same image row -> 3D; keep frames where EXACTLY ONE such 3D point
    lies inside the work volume above the paddle (people, hands, the window are outside it). Returns
    (exposure time, p_base, uL, vL)."""
    Ki = S["d435_intrinsics"]
    fx, fy, cx, cy = Ki["fx"], Ki["fy"], Ki["ppx"], Ki["ppy"]
    B = S["baseline_m"]
    ir = C["d435"]["ir1"]
    R, t = np.array(ir["R_cam_from_base"]), np.array(ir["t_cam_from_base"])
    c0 = column(C)
    d = S["d435"]
    tl = np.array(d["t"], float)
    left, right = d.get("detections") or [], d.get("detections_right") or []
    out, n_amb, n_none = [], 0, 0
    for i in range(min(len(left), len(right), len(tl))):
        Lc, Rc = cands(left[i]), cands(right[i])
        if not Lc or not Rc:
            continue
        pts = []
        for uL, vL in Lc:
            for uR, vR in Rc:
                disp = uL - uR
                if abs(vL - vR) < 4 and 2.0 < disp < 150:
                    Z = fx * B / disp
                    pc = np.array([(uL - cx) * Z / fx, (vL - cy) * Z / fy, Z])
                    pb = R.T @ (pc - t)
                    if in_column(pb, c0):
                        pts.append((pb, uL, vL))
        if len(pts) == 1:
            out.append((tl[i], pts[0][0], pts[0][1], pts[0][2]))
        elif pts:
            n_amb += 1
        else:
            n_none += 1
    if stats is not None:
        stats.update(ambiguous=n_amb, outside=n_none)
    return out


def stereo_points(S, C):
    """Robot-frame 3D points from the infrared pair: (exposure time, p_base, uL, vL)."""
    Ki = S["d435_intrinsics"]
    fx, fy, cx, cy = Ki["fx"], Ki["fy"], Ki["ppx"], Ki["ppy"]
    B = S["baseline_m"]
    ir = C["d435"]["ir1"]
    R, t = np.array(ir["R_cam_from_base"]), np.array(ir["t_cam_from_base"])
    d = S["d435"]
    tl = np.array(d["t"], float)
    right = d.get("detections_right") or []
    out = []
    for i, L in dets(d):
        if i >= len(right) or right[i] is None:
            continue
        disp = L["u"] - right[i]["u"]
        if disp <= 1.0:
            continue
        Z = fx * B / disp
        pc = np.array([(L["u"] - cx) * Z / fx, (L["v"] - cy) * Z / fy, Z])
        out.append((tl[i], R.T @ (pc - t), L["u"], L["v"]))
    return out


def rest_point(S, C):
    """The resting ball from the reference step (left + right images)."""
    r, rr = (S.get("ref") or {}).get("d435") or {}, (S.get("ref") or {}).get("d435_right") or {}
    if not (r.get("found") and rr.get("found")):
        return None
    fake = {"d435_intrinsics": S["d435_intrinsics"], "baseline_m": S["baseline_m"],
            "d435": {"t": [0.0], "th": [0.0], "detections": [{"u": r["u"], "v": r["v"]}],
                     "detections_right": [{"u": rr["u"], "v": rr["v"]}]}}
    p = stereo_points(fake, C)
    return p[0][1] if p else None


def split_flights(t, P, z0, gap=0.04, near=0.03):
    """Runs without gaps, cut at bounces (local z minima near the paddle); contact frames dropped."""
    segs, start = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or t[i] - t[i - 1] > gap:
            run = list(range(start, i))
            cuts = [k for k in range(1, len(run) - 1)
                    if P[run[k], 2] - z0 < near and P[run[k], 2] <= P[run[k - 1], 2] and P[run[k], 2] <= P[run[k + 1], 2]]
            edges = [0] + cuts + [len(run)]
            for a_, b_ in zip(edges[:-1], edges[1:]):
                piece = run[a_ + 1:b_ - 1] if a_ > 0 else run[a_:b_ - 1]
                if len(piece) >= 10:
                    segs.append(np.array(piece))
            start = i
    return segs


def fit_common_accel(t, P, segs, W=None):
    """p_s(t) = p0_s + v_s (t - t_s) + a (t - t_s)^2 / 2 with one shared a. W[i] (3x3) weights point i's residual
    (stereo: the depth direction is ~8x noisier than the image directions). Returns a, per-segment (t_s, t_e, p0,
    v), residuals."""
    ns = len(segs)
    rows, rhs = [], []
    for s, idx in enumerate(segs):
        ts = t[idx[0]]
        for i in idx:
            dt = t[i] - ts
            A = np.zeros((3, 6 * ns + 3))
            for ax in range(3):
                A[ax, 6 * s + ax], A[ax, 6 * s + 3 + ax], A[ax, 6 * ns + ax] = 1.0, dt, 0.5 * dt * dt
            b = P[i].copy()
            if W is not None:
                A, b = W[i] @ A, W[i] @ b
            rows.extend(A)
            rhs.extend(b)
    Am, bm = np.array(rows), np.array(rhs)
    x, *_ = np.linalg.lstsq(Am, bm, rcond=None)
    dof = max(1, len(bm) - len(x))
    chi2 = float(np.sum((Am @ x - bm) ** 2)) / dof
    try:
        cov_a = np.linalg.inv(Am.T @ Am)[-3:, -3:] * chi2
    except np.linalg.LinAlgError:
        cov_a = np.full((3, 3), np.nan)
    fit_common_accel.cov_a = cov_a
    a = x[6 * ns:]
    pars, res = [], []
    for s, idx in enumerate(segs):
        ts = t[idx[0]]
        p0, v = x[6 * s:6 * s + 3], x[6 * s + 3:6 * s + 6]
        pars.append((ts, t[idx[-1]], p0, v))
        for i in idx:
            dt = t[i] - ts
            res.append(P[i] - (p0 + v * dt + 0.5 * a * dt * dt))
    return a, pars, np.array(res)


# free-fall acceleration of a ping-pong ball (40 mm, 2.7 g) in air: buoyancy rho*V and added mass 0.5*rho*V
_V, _M, _RHO = 4 / 3 * np.pi * 0.020 ** 3, 0.0027, 1.2
G_BALL = 9.81 * (_M - _RHO * _V) / (_M + 0.5 * _RHO * _V)


def predict(pars, a, tq, margin=0.004):
    for ts, te, p0, v in pars:
        if ts - margin <= tq <= te + margin:
            dt = tq - ts
            return p0 + v * dt + 0.5 * a * dt * dt
    return None


def correct_moved_d435(d: Path, C: dict, res: dict) -> None:
    """If the D435i was bumped since the calibration: measure its motion from the recording's own frames (background
    tiles + stereo, tools/cam_motion.py) and use the corrected pose for this analysis (C is changed in place)."""
    try:
        import cv2

        from cam_motion import camera_motion, moved_pose
    except ImportError:
        return
    ref = (C.get("ref_frames") or {}).get("ir")
    fL = {int(f.name.split("_")[0]): f for f in (d / "d435").glob("*.jpg")}
    fR = {int(f.name.split("_")[0]): f for f in (d / "d435R").glob("*.jpg")}
    both = sorted(set(fL) & set(fR))
    if not ref or not Path(ref).exists() or len(both) < 2:
        return
    ir = C["d435"]["ir1"]
    K, B = np.array(ir["K"], float), ir["baseline_m"]
    R0, t0 = np.array(ir["R_cam_from_base"]), np.array(ir["t_cam_from_base"])
    refimg = cv2.imread(ref, 0)
    poses = []
    for i in (both[len(both) // 4], both[3 * len(both) // 4]):  # two frames: did it also move DURING the recording?
        r = camera_motion(K, B, refimg, cv2.imread(str(fL[i]), 0), cv2.imread(str(fR[i]), 0))
        if r["ok"]:
            poses.append((moved_pose(R0, t0, r["R"], r["t"]), r))
    if not poses:
        print("（没能从录制画面确认 D435i 的位置：按原标定分析）")
        return
    c0 = column(C) + np.array([0.0, 0.0, 0.15])
    move = [float(1000 * np.linalg.norm((P[0] @ c0 + P[1]) - (R0 @ c0 + t0))) for P, _ in poses]
    if len(poses) == 2:
        dd = float(1000 * np.linalg.norm((poses[0][0][0] @ c0 + poses[0][0][1]) - (poses[1][0][0] @ c0 + poses[1][0][1])))
        if dd > 5.0:  # two estimates of an unmoved camera differ by up to ~3 mm here
            print(f"！D435i 在录制过程中动了（前后两帧的位置差 {dd:.0f} mm）：按后半段的位置修正，前半段的结果不可信")
    (Rn, tn), r = poses[-1]
    if move[-1] < 1.5:
        return
    ir["R_cam_from_base"], ir["t_cam_from_base"] = Rn.tolist(), tn.tolist()
    print(f"D435i 和标定时相比转了 {r['deg']:.2f}°、移了 {r['mm']:.1f} mm（从录制画面的背景测得）：本次分析按修正后的位置算"
          f"（拍子上方的球位置变化 {move[-1]:.0f} mm）")
    res["d435_motion"] = {"deg": r["deg"], "mm": r["mm"], "ball_shift_mm": move[-1]}


def main() -> None:
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else newest()
    S = json.loads((d / "summary.json").read_text())
    C = json.loads(CAL.read_text())
    res = {"dir": str(d)}
    if S.get("d435_mode") != "ir":
        print("这段录制不是红外模式（goto_pose --record 默认是红外）")
        return
    if "d435" not in S or "top" not in S:
        print("这段录制的处理被中断了（Ctrl+C），没有完整的检测结果，分析不了")
        return
    print(f"录制 {d.name}：D435i 红外 {S['d435']['frames']} 帧，顶部 {S['top']['frames']} 帧")
    correct_moved_d435(d, C, res)
    lat_d = np.median(np.array(S["d435"]["th"]) - np.array(S["d435"]["t"]))
    print(f"D435i：曝光（硬件时间戳）→ Python 拿到帧 {1000 * lat_d:.1f} ms")
    res["d435_latency_s"] = float(lat_d)

    st = {}
    sp = stereo_points_gated(S, C, st)
    print(f"红外立体：工作空间（拍子周围 ±{100 * COLUMN_HALF:.0f} cm、拍面上方 {100 * COLUMN_Z[0]:.0f}…{100 * COLUMN_Z[1]:.0f} cm）里"
          f"恰好一个球的帧 {len(sp)}；有几个的（不用）{st['ambiguous']}；左右能配对但都在工作空间外 {st['outside']}")
    mv = S.get("moved_during_recording") or {}
    for cam, v in mv.items():
        if np.hypot(*v) > 2.0:
            print(f"！录制中 {cam} 移动了 {np.hypot(*v):.1f} px：标定对这段录制不成立，结果不可信")
    if len(sp) < 20:
        print(f"红外左右两路都找到球的帧只有 {len(sp)} 帧，太少")
        return
    t = np.array([x[0] for x in sp])
    P = np.array([x[1] for x in sp])
    o = np.argsort(t)
    t, P = t[o], P[o]
    p_rest = rest_point(S, C)
    if p_rest is not None and not in_column(p_rest, column(C)):
        print("！参考步骤里静止的球不在工作空间里（相机移动了？）")
    z0 = p_rest[2] if p_rest is not None else float(np.percentile(P[:, 2], 2))
    print(f"静止在拍子上的球（红外立体）：{np.round(p_rest, 4) if p_rest is not None else '-'} m；"
          f"标定时的拍子中心球位：{np.round(C['points'][0]['P'], 4)} m")
    h = P[:, 2] - z0
    print(f"红外立体：{len(t)} 帧有 3D 点，高度 {100 * h.min():.0f} … {100 * h.max():.0f} cm（相对静止的球）")

    ir = C["d435"]["ir1"]
    R_ir, t_ir = np.array(ir["R_cam_from_base"]), np.array(ir["t_cam_from_base"])
    fx_ir, B = S["d435_intrinsics"]["fx"], S["baseline_m"]
    Zc = np.array([(R_ir @ p + t_ir)[2] for p in P])
    sig_lat, sig_z = Zc / fx_ir * 0.3, Zc ** 2 / (fx_ir * B) * 0.4  # 0.3 px centre noise, 0.4 px disparity noise
    W = np.array([np.diag([1 / sl, 1 / sl, 1 / sz]) @ R_ir for sl, sz in zip(sig_lat, sig_z)])
    segs = split_flights(t, P, z0)
    if not segs:
        print("没切出自由飞行段（丢球了吗？）")
        return
    # keep only pieces that are free flight (not held in the hand): their own fit gives ~g and small residuals
    keep = []
    for idx in segs:
        a1, _, r1 = fit_common_accel(t, P, [idx], W)
        lat = np.linalg.norm((r1 @ R_ir.T)[:, :2], axis=1)  # image-plane part of the residual (precise)
        if 7.0 < np.linalg.norm(a1) < 12.5 and np.median(lat) < 0.004:
            keep.append(idx)
    if not keep:
        print("没有像自由下落的段")
        return
    a, pars, r = fit_common_accel(t, P, keep, W)
    rc = r @ R_ir.T  # residuals in the infrared camera frame: x, y = across the image, z = depth
    g = float(np.linalg.norm(a))
    tilt = float(np.degrees(np.arccos(np.clip(-a[2] / g, -1, 1))))
    ca = fit_common_accel.cov_a
    tilt_sd = float(np.degrees(np.sqrt(max(0.0, ca[0, 0] + ca[1, 1])) / g))
    print(f"\n自由飞行 {len(keep)} 段（{sum(len(k) for k in keep)} 帧）。拟合出的加速度 {np.round(a, 2)} m/s²，大小 {g:.2f}")
    print(f"   乒乓球在空气里下落的加速度应是 {G_BALL:.2f}（不是 9.81：浮力 1.5 % + 带动周围空气的“附加质量” 0.7 %）"
          f"→ 测量的尺度 {g / G_BALL:.3f}（1 = 准确；红外里球只有一侧被照亮，亮斑重心不是球心，会让它略小于 1）")
    # tilt: only along the infrared image's horizontal direction (precise); the depth direction is too noisy.
    # Per piece, then the median (a piece where the ball spins after a bounce curves sideways and is an outlier).
    e_r = np.array([R_ir[0, 0], R_ir[0, 1], 0.0])  # image-right, made exactly horizontal (it has ~1 % z,
    e_r /= np.linalg.norm(e_r)                      # which would project gravity into a fake 0.6 deg lean)
    ax_seg = []
    for idx in keep:
        tt_ = t[idx] - t[idx[0]]
        if tt_[-1] >= 0.2:
            ax_seg.append(2 * np.polyfit(tt_, P[idx] @ e_r, 2)[0])
    if len(ax_seg) >= 5:
        ax_seg = np.array(ax_seg)
        med = float(np.median(ax_seg))
        mad = 1.4826 * float(np.median(np.abs(ax_seg - med)))
        inl = np.abs(ax_seg - med) < 3 * max(mad, 0.05)
        m_ = float(ax_seg[inl].mean())
        se = float(ax_seg[inl].std(ddof=1) / np.sqrt(inl.sum()))
        lean = float(np.degrees(np.arctan2(m_, g)))
        print(f"   重力方向：沿红外画面水平方向（≈ 机器人 {'+x' if abs(e_r[0]) > abs(e_r[1]) else '+y'}）偏 {lean:+.2f}° ± {np.degrees(se / g):.2f}°"
              f"（{inl.sum()} 段，去掉 {len(ax_seg) - inl.sum()} 段离群）；另一水平方向是侧面相机的深度方向，测不准")
        res.update(lean_image_right_deg=lean, lean_image_right_sd_deg=float(np.degrees(se / g)), image_right_axis=e_r.tolist())
    lat_mm, dep_mm = 1000 * np.linalg.norm(rc[:, :2], axis=1), 1000 * np.abs(rc[:, 2])
    print(f"   → 红外立体的 3D 噪声（拟合残差）：横向（画面里）中位 {np.median(lat_mm):.1f} mm，"
          f"深度（离相机远近）中位 {np.median(dep_mm):.1f} mm、90% {np.percentile(dep_mm, 90):.1f} mm")
    res.update(accel=a.tolist(), g=g, tilt_deg=tilt, tilt_sd_deg=tilt_sd, downhill_azimuth_deg=float(np.degrees(np.arctan2(a[1], a[0]))),
               resid_lateral_mm=float(np.median(lat_mm)), resid_depth_mm=float(np.median(dep_mm)), n_flights=len(keep))

    # detection rates inside the flights
    spans = [(t[k[0]], t[k[-1]]) for k in keep]
    tl = np.array(S["d435"]["t"])
    inside = np.zeros(len(tl), bool)
    for a_, b_ in spans:
        inside |= (tl >= a_) & (tl <= b_)
    okS = np.isin(tl, t)  # frames with the one in-volume 3D point
    print(f"飞行中 D435i 帧 {inside.sum()}：左右都找到、算出 3D 的 {100 * (okS & inside).sum() / max(1, inside.sum()):.0f}%")

    # top camera: latency scan
    top = C["top"]
    Kt, Dt = np.array(top["K"]), np.array(top["dist"])
    rv = cv2.Rodrigues(np.array(top["R_cam_from_base"]))[0]
    tv = np.array(top["t_cam_from_base"])
    T = S["top"]
    th = np.array(T["th"], float)
    tb = np.array(T.get("tb", []), float) + S.get("wall_minus_mono", 0.0) if T.get("tb") else None
    c0 = column(C)
    Rt_ = np.array(top["R_cam_from_base"])
    cam_c = -Rt_.T @ tv

    def ray_hits_column(u, v):
        x = cv2.undistortPoints(np.array([[[u, v]]], float), Kt, Dt).ravel()
        dr = Rt_.T @ np.array([x[0], x[1], 1.0])
        for z in np.linspace(c0[2] + COLUMN_Z[0], c0[2] + COLUMN_Z[1], 15):
            s_ = (z - cam_c[2]) / dr[2]
            p = cam_c + s_ * dr
            if abs(p[0] - c0[0]) < COLUMN_HALF and abs(p[1] - c0[1]) < COLUMN_HALF:
                return True
        return False

    # which candidate is the ball: the D435i stereo ball (any time within 0-150 ms before the frame arrived)
    # projects next to exactly one of them (a hand / skin is far from it). Seen from above the falling ball hardly
    # moves in the image, so the unknown latency does not matter for this choice.
    tdet = []
    for i, dd in enumerate((T.get("detections") or [])[:len(T["th"])]):
        cs = [c for c in (dd.get("cands") if dd and dd.get("cands") else ([[dd["u"], dd["v"], dd.get("rs", 18)]] if dd else []))
              if ray_hits_column(c[0], c[1])]
        if not cs:
            continue
        near = (t >= th[i] - 0.150) & (t <= th[i])
        if not near.any():
            continue
        uvp = cv2.projectPoints(P[near].reshape(-1, 3), rv, tv, Kt, Dt)[0].reshape(-1, 2)
        close = [c for c in cs if np.min(np.hypot(uvp[:, 0] - c[0], uvp[:, 1] - c[1])) < 40]
        if len(close) == 1:
            tdet.append((i, {"u": close[0][0], "v": close[0][1], "r": close[0][2] if len(close[0]) > 2 else None}))
    print(f"顶部相机：{len(T['th'])} 帧，和红外立体的球对得上的唯一候选 {len(tdet)} 帧")

    def scan(times, label):
        best = None
        curve = []
        for L in np.arange(-0.05, 0.25, 0.001):
            errs = []
            for i, dd in tdet:
                p = predict(pars, a, times[i] - L)
                if p is None:
                    continue
                uv = cv2.projectPoints(p.reshape(1, 3), rv, tv, Kt, Dt)[0].ravel()
                errs.append(np.hypot(uv[0] - dd["u"], uv[1] - dd["v"]))
            if len(errs) >= 10:
                m = float(np.median(errs))
                curve.append((float(L), m, len(errs)))
                if best is None or m < best[1]:
                    best = (float(L), m, len(errs), np.array(errs))
        if best is None:
            print(f"  {label}：飞行中顶部相机的帧太少，测不出延迟")
            return None, curve
        L, m, n, errs = best
        R_t = np.array(top["R_cam_from_base"])
        depth = float(np.median([(R_t @ p + tv)[2] for p in P]))
        mm = m * depth / Kt[0, 0]
        print(f"  {label}：延迟 {1000 * L:.0f} ms（{n} 帧）；两相机在运动中对上的误差 中位 {m:.1f} px ≈ {1000 * mm:.1f} mm，"
              f"90% {np.percentile(errs, 90):.1f} px")
        return {"latency_s": L, "err_px_median": m, "err_mm_median": mm, "n": n}, curve

    # height from the top camera alone: distance along its viewing ray from the ball's image radius
    R_t = np.array(top["R_cam_from_base"])
    cam_top = -R_t.T @ tv
    zt_t, zt_h = [], []
    for i, dd in tdet:
        if not dd.get("r"):
            continue
        x = cv2.undistortPoints(np.array([[[dd["u"], dd["v"]]]], float), Kt, Dt).ravel()
        ray = R_t.T @ np.array([x[0], x[1], 1.0])
        dist = Kt[0, 0] * 0.020 / dd["r"] * np.linalg.norm(np.array([x[0], x[1], 1.0]))
        zt_t.append(i)
        zt_h.append((cam_top + dist * ray / np.linalg.norm(ray))[2])
    if len(zt_t) >= 20:
        zt_t, zt_h = np.array(zt_t), np.array(zt_h)
        best = None
        for L in np.arange(-0.05, 0.25, 0.001):
            tq = th[zt_t] - L
            zs = np.full(len(tq), np.nan)
            for k_, q in enumerate(tq):
                p_ = predict(pars, a, q)
                if p_ is not None:
                    zs[k_] = p_[2]
            m = np.isfinite(zs)
            if m.sum() < 15:
                continue
            # the radius from segmentation is a little biased (blur, edge threshold): allow scale + offset
            A_ = np.c_[zt_h[m], np.ones(m.sum())]
            coef, *_ = np.linalg.lstsq(A_, zs[m], rcond=None)
            err = float(np.median(np.abs(A_ @ coef - zs[m])))
            if best is None or err < best[1]:
                best = (float(L), err, int(m.sum()), coef.tolist())
        if best:
            print(f"顶部相机延迟（用球在顶部画面里的大小换算高度，和红外的高度曲线对齐）：约 {1000 * best[0]:.0f} ms"
                  f"（{best[2]} 帧，高度对上的误差中位 {1000 * best[1]:.0f} mm；球的大小噪声大，这个值只准到 ±20 ms 左右）")
            res["top_latency_from_height_s"] = best[0]
    # two cameras in motion: the infrared ray through the ball and the top camera's ray through the ball should
    # cross (meet within a few mm) when the top frame is matched to the right infrared time
    c_ir = -R_ir.T @ t_ir
    gap_curve = []
    for L in np.arange(0.0, 0.15, 0.005):
        gaps = []
        for i, dd in tdet:
            k = int(np.argmin(np.abs(t - (th[i] - L))))
            if abs(t[k] - (th[i] - L)) > 0.006:
                continue
            x = cv2.undistortPoints(np.array([[[dd["u"], dd["v"]]]], float), Kt, Dt).ravel()
            d2 = R_t.T @ np.array([x[0], x[1], 1.0])
            d1 = P[k] - c_ir
            n_ = np.cross(d1, d2)
            gaps.append(abs((cam_top - c_ir) @ n_) / np.linalg.norm(n_))
        if len(gaps) >= 20:
            gap_curve.append((float(L), float(np.median(gaps)), len(gaps)))
    if gap_curve:
        gb = min(gap_curve, key=lambda x: x[1])
        g70 = min(gap_curve, key=lambda x: abs(x[0] - res.get("top_latency_from_height_s", gb[0])))
        print(f"两相机在运动中的一致性：红外射线和顶部射线的最近距离 中位 {1000 * g70[1]:.1f} mm（按延迟 {1000 * g70[0]:.0f} ms 配帧，"
              f"{g70[2]} 帧）；这个距离在延迟 {1000 * gb[0]:.0f} ms 时最小（{1000 * gb[1]:.1f} mm）")
        res.update(ray_gap_mm=1000 * g70[1], ray_gap_best_latency_s=gb[0])
    print("顶部相机延迟（按画面位置对齐；球竖直下落时它几乎沿顶部相机的视线走，这个方法不可靠，仅供参考）：")
    r_th, curve = scan(th, "按 Python 收到帧的时间")
    res["top_by_host_time"] = r_th
    if tb is not None and len(tb) == len(th) and np.all(np.array(T["tb"]) > 0):
        r_tb, _ = scan(tb, "按 USB 驱动收到帧的时间")
        res["top_by_driver_time"] = r_tb
    # inside-flight top detection rate at that latency
    if r_th:
        L = r_th["latency_s"]
        tin = np.zeros(len(th), bool)
        for a_, b_ in spans:
            tin |= (th - L >= a_) & (th - L <= b_)
        okT = np.zeros(len(th), bool)
        okT[[i for i, _ in tdet]] = True
        print(f"飞行中顶部相机帧 {tin.sum()}：找到 {100 * (okT & tin).sum() / max(1, tin.sum()):.0f}%")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [3, 2]})
        t00 = t[0]
        ax[0].plot(t - t00, 100 * (P[:, 2] - z0), ".", ms=3, color="0.6", label="IR stereo")
        for ts, te, p0, v in pars:
            tt = np.linspace(ts, te, 50)
            ax[0].plot(tt - t00, 100 * (p0[2] + v[2] * (tt - ts) + 0.5 * a[2] * (tt - ts) ** 2 - z0), "-", lw=1.5)
        ax[0].set_ylabel("height above the resting ball (cm)")
        ax[0].set_xlabel("time (s)")
        ax[0].grid(alpha=0.3)
        ax[0].legend()
        if curve:
            c = np.array(curve)
            ax[1].plot(1000 * c[:, 0], c[:, 1], "-")
            ax[1].set_xlabel("assumed top camera latency (ms)")
            ax[1].set_ylabel("median pixel error")
            ax[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(d / "drop_analysis.png", dpi=110)
    except Exception as e:  # noqa: BLE001
        print("plot failed:", e)
    (d / "drop_analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print("保存：", d / "drop_analysis.json", d / "drop_analysis.png")


if __name__ == "__main__":
    main()
