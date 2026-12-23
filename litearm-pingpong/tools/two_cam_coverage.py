#!/usr/bin/env python3
"""Do the two colour cameras (D435i colour + top USB camera) see the ball over the whole bounce column?

Input: a tools/two_camera_capture.py recording made with the arm at the bounce pose (real/goto_pose.py --record N):
the ball first RESTS on the paddle centre for ~2 s (height reference), then it is dropped from ~40 cm a few times.

D435i -- heights without any robot calibration: the resting ball gives a 3D reference point p0 (direction from its
pixel position, distance from its pixel radius, ball radius 20 mm), the accelerometer gives "up", and every later
detection is intersected with the vertical line p0 + h*up (a dropped ball falls nearly vertically). From that:
 - which heights are inside the image at all (pure geometry: where the vertical line leaves the image),
 - the detections per height band, and the gaps in the track (missed frames while the ball is tracked).
Top camera -- no intrinsics yet: its detections get their heights from the D435i by time. The time shift between
the two cameras is found by matching the top camera's track to the D435i heights (best linear fit over shifts);
that shift is the top camera's latency relative to the D435i exposure time (a first latency measurement).

    python3 tools/two_cam_coverage.py [recording dir]     (default: the newest logs/camera/two_cam/*)

Writes coverage.json, d435_overlay.jpg, top_overlay.jpg, timeline.png into the recording directory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R_BALL = 0.020  # table-tennis ball radius (m)
BINS = np.arange(0.0, 0.551, 0.05)  # height bands (m)


def cam_arrays(c: dict, key: str = "detections"):
    det = (c.get(key) or [])[:len(c["th"])]
    ok = np.array([d is not None for d in det], bool)

    def col(k):
        return np.array([d[k] if d is not None else np.nan for d in det], float)

    return ok, col("u"), col("v"), col("r"), col("elong")


def still_segments(t, ok, u, v, tol=2.5, max_skip=3):
    """Stretches where the ball does not move (consecutive detections within tol px of the first one)."""
    idx = np.nonzero(ok)[0]
    segs, i = [], 0
    while i < len(idx):
        j = i
        while (j + 1 < len(idx) and idx[j + 1] - idx[j] <= max_skip
               and abs(u[idx[j + 1]] - u[idx[i]]) < tol and abs(v[idx[j + 1]] - v[idx[i]]) < tol):
            j += 1
        segs.append((float(t[idx[j]] - t[idx[i]]), int(idx[i]), int(idx[j])))
        i = j + 1
    return segs


def rest_reference(t, ok, u, v, r):
    """The first still stretch >= 0.5 s (the ball lying on the paddle at the start); else the longest one."""
    segs = still_segments(t, ok, u, v)
    if not segs:
        return None
    long_ = [s for s in segs if s[0] >= 0.5]
    dur, i0, i1 = min(long_, key=lambda s: s[1]) if long_ else max(segs)
    m = ok.copy()
    m[:i0] = False
    m[i1 + 1:] = False
    return {"u": float(np.median(u[m])), "v": float(np.median(v[m])), "r": float(np.median(r[m])),
            "t0": float(t[i0]), "t1": float(t[i1]), "dur": dur, "n": int(m.sum()), "i0": i0}


def column_heights(u, v, K, p0, up):
    """Height along the vertical line p0 + h*up closest to each pixel's viewing ray, and the line-ray distance."""
    fx, fy, cx, cy = K
    h = np.full(len(u), np.nan)
    off = np.full(len(u), np.nan)
    for i in np.nonzero(np.isfinite(u))[0]:
        d = np.array([(u[i] - cx) / fx, (v[i] - cy) / fy, 1.0])
        d /= np.linalg.norm(d)
        A = np.stack([up, -d], 1)
        x, *_ = np.linalg.lstsq(A, -p0, rcond=None)
        h[i], off[i] = x[0], np.linalg.norm(A @ x + p0)
    return h, off


def interp_track(tq, t, h, max_gap):
    """Height at query times from the tracked heights; NaN where the neighbouring detections are > max_gap apart."""
    m = np.isfinite(h)
    t, h = t[m], h[m]
    out = np.full(len(tq), np.nan)
    if len(t) < 2:
        return out
    j = np.searchsorted(t, tq)
    for k, (q, jj) in enumerate(zip(tq, j)):
        if 0 < jj < len(t) and t[jj] - t[jj - 1] <= max_gap:
            a = (q - t[jj - 1]) / (t[jj] - t[jj - 1])
            out[k] = (1 - a) * h[jj - 1] + a * h[jj]
    return out


def band_table(h_frame, ok):
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = np.isfinite(h_frame) & (h_frame >= lo - (0.03 if lo == 0 else 0)) & (h_frame < hi)
        rows.append((lo, hi, int(m.sum()), int((m & ok).sum())))
    return rows


def gaps(ok, max_len=30):
    """Lengths of runs of missed frames between two detections (only runs shorter than max_len frames)."""
    idx = np.nonzero(ok)[0]
    d = np.diff(idx) - 1
    return d[(d > 0) & (d < max_len)]


def det_col(c: dict, field: str, key: str = "detections"):
    det = (c.get(key) or [])[:len(c["th"])]
    return np.array([d[field] if (d is not None and d.get(field) is not None) else np.nan for d in det], float)


def color_only(c: dict, ok, u, v, r_ref):
    """The live-usable finder (colour + size only) against the offline one (also needs a change vs the empty
    scene): frames where both agree on the ball, and frames where colour-only picked something else."""
    okc, uc, vc, _, _ = cam_arrays(c, "detections_color")
    n = min(len(ok), len(okc))
    if n == 0:
        return None
    ok, okc, u, v, uc, vc = ok[:n], okc[:n], u[:n], v[:n], uc[:n], vc[:n]
    same = ok & okc & (np.hypot(u - uc, v - vc) < max(6.0, r_ref or 10.0))
    return {"ball_frames": int(ok.sum()), "right": int(same.sum()), "wrong": int((okc & ~same).sum()), "frames": n}


def say_color_check(name: str, rf):
    if not rf:
        print("  （没有录制前的颜色检查）")
        return
    if not rf.get("found"):
        print("  录制前的检查：没在“无球/有球”两张图里找到球")
        return
    if "G" in rf:
        print(f"  录制前的亮度检查：球在拍子上 ({rf['u']:.0f}, {rf['v']:.0f}) px，半径 {rf['r']:.1f} px，亮度 {rf['G']:.0f}，"
              f"周围 {rf['G_ring']:.0f}（差 {rf['G'] - rf['G_ring']:+.0f}）；场景里 {100 * rf['fp']:.2f}% 的像素和球一样亮，"
              f"空画面里像球的块 {rf['false_empty']} 个 → {'只看亮度分得开' if rf['separable'] else '只看亮度分不开'}")
    elif "fp" in rf:
        print(f"  录制前的颜色检查：球在拍子上 ({rf['u']:.0f}, {rf['v']:.0f}) px，半径 {rf['r']:.1f} px，颜色 H {rf['H']:.0f} "
              f"S {rf['S']:.0f} V {rf['V']:.0f}；场景里 {100 * rf['fp']:.2f}% 的像素和球同色，空画面里像球的色块 "
              f"{rf['false_empty']} 个 → {'颜色分得开' if rf['separable'] else '颜色分不开'}")


def newest() -> Path:
    ds = sorted(p for p in (ROOT / "logs" / "camera" / "two_cam").iterdir() if (p / "summary.json").exists())
    return ds[-1]


def frame_file(d: Path, cam: str, i: int):
    fs = sorted((d / cam).glob(f"{i:05d}_*.jpg"))
    if fs:
        return fs[0]
    fs = sorted((d / cam).glob("*.jpg"))
    return fs[min(len(fs) - 1, max(0, i // 2))] if fs else None


def color_of(h):
    if not np.isfinite(h):
        return (160, 160, 160)
    x = float(np.clip(h / 0.5, 0, 1))
    return tuple(int(c) for c in cv2.applyColorMap(np.uint8([[255 * x]]), cv2.COLORMAP_JET)[0, 0])


def main() -> None:
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else newest()
    S = json.loads((d / "summary.json").read_text())
    Ki = S.get("d435_intrinsics") or S["d435_color_intrinsics"]
    ir = S.get("d435_mode") == "ir"
    dname, what = ("D435i 红外", "亮度") if ir else ("D435i 彩色", "颜色")
    K = (Ki["fx"], Ki["fy"], Ki["ppx"], Ki["ppy"])
    W, H = Ki["w"], Ki["h"]
    res: dict = {"dir": str(d)}
    print(f"录制：{d.name}  （球颜色 {S.get('color')}，D435i 曝光 {S['exposure_ms']} ms，增益 {S['gain']}）")

    # ---------------- D435i ----------------
    c = S["d435"]
    global_t = "global" in str(S.get("d435_timestamp_domain", "")).lower()
    ok, u, v, r, el = cam_arrays(c)
    t = np.array(c["t"] if global_t else c["th"], float)[:len(ok)]
    th = np.array(c["th"], float)[:len(ok)]
    lat = (f"；从曝光到 Python 拿到帧 {1000 * np.median(th - np.array(c['t'])):.0f} ms" if global_t else
           "（不是主机时钟，用 Python 收到帧的时间）")
    print(f"\n[{dname}] {c['frames']} 帧，{c['fps']:.0f} fps，找到球 {ok.sum()} 帧；时间戳 "
          f"{S.get('d435_timestamp_domain')}{lat}" + ("（处理被中断，只有一部分）" if S.get("interrupted") else ""))
    refs = S.get("ref") or {}
    say_color_check("D435i", refs.get("d435"))
    rf = refs.get("d435") or {}
    if rf.get("found"):
        ref = {"u": rf["u"], "v": rf["v"], "r": rf["r"], "dur": 0.0, "n": 0, "i0": 0, "src": "ref"}
    else:
        ref = rest_reference(t, ok, u, v, r)
    B = float(S.get("baseline_m") or 0.0)
    rfR = refs.get("d435_right") or {}
    if ref is not None and rfR.get("found") and B > 0 and ref["u"] - rfR["u"] > 0.5:
        ref["Z_stereo"] = K[0] * B / (ref["u"] - rfR["u"])
    upv = S.get("up") or S.get("up_color")
    up = np.array(upv, float) if upv else None
    if up is None:
        up = np.array([0.0, -1.0, 0.0])
        print("  ！没有加速度计数据：假设相机水平（高度只是估计）")
    tilt = np.degrees(np.arcsin(np.clip(-up[2], -1, 1)))
    print(f"  相机光轴{'向下' if tilt >= 0 else '向上'} {abs(tilt):.1f}°（加速度计）")
    if ref is None:
        print("  ！没找到静止在拍子上的球（开头 2 秒球要静止在拍子中心）：算不了高度。只画检测点。")
        h = np.full(len(u), np.nan)
        off = h.copy()
        p0 = None
    else:
        Z0 = ref.get("Z_stereo") or K[0] * R_BALL / ref["r"]
        p0 = Z0 * np.array([(ref["u"] - K[2]) / K[0], (ref["v"] - K[3]) / K[1], 1.0])
        h, off = column_heights(u, v, K, p0, up)
        how = "录制前放在拍子上" if ref.get("src") == "ref" else f"录制开头静止 {ref['dur']:.1f} s"
        how += "，距离用左右视差" if ref.get("Z_stereo") else "，距离用球的像素大小"
        print(f"  高度零点：球在 ({ref['u']:.0f}, {ref['v']:.0f}) px，半径 {ref['r']:.1f} px → 距相机 {Z0:.2f} m（{how}）")
        vis_rows, h_max = [], None
        for hh in np.arange(0.0, 0.801, 0.01):
            p = p0 + hh * up
            uu, vv = K[0] * p[0] / p[2] + K[2], K[1] * p[1] / p[2] + K[3]
            rr = K[0] * R_BALL / p[2]
            inside = rr <= uu < W - rr and rr <= vv < H - rr
            if not inside and h_max is None:
                h_max = hh
            if abs(hh * 100 % 10) < 1e-6:
                vis_rows.append((hh, uu, vv, rr, inside))
        print("  拍子正上方的竖直线在 D435i 画面里：")
        for hh, uu, vv, rr, inside in vis_rows:
            if hh > 0.61:
                break
            print(f"    {100 * hh:3.0f} cm → ({uu:4.0f}, {vv:4.0f}) px，球半径 {rr:4.1f} px  {'在画面内' if inside else '出画面'}")
        res["d435_visible_up_to_m"] = None if h_max is None else float(h_max)
        print(f"  → 球在拍子上方 {'0 到 %.0f cm' % (100 * h_max) if h_max is not None else '0 到 80+ cm'} 都在 D435i 画面里")
        res["d435_ref"] = ref
        hi = h[np.isfinite(h)]
        if len(hi):
            print(f"  检测到的高度范围 {100 * np.nanmin(hi):.0f} … {100 * np.nanmax(hi):.0f} cm；"
                  f"离开竖直线 > 10 cm 的检测 {int(np.sum(off > 0.10))} 个（手里拿着在旁边 / 误检）")
    h_d = interp_track(t, t, h, max_gap=0.1)
    vel = np.gradient(h_d, t) if np.isfinite(h_d).sum() > 3 else np.full(len(t), np.nan)
    moving = np.isfinite(vel) & (np.abs(vel) > 0.2)  # the table counts only frames with the ball moving
    tab_d = band_table(np.where(moving, h_d, np.nan), ok)
    gp = gaps(ok)
    res["d435"] = {"found": int(ok.sum()), "frames": int(len(ok)), "bands": tab_d,
                   "gap_hist": {"1": int((gp == 1).sum()), "2-4": int(((gp >= 2) & (gp <= 4)).sum()),
                                "5-29": int((gp >= 5).sum())}}
    print(f"  跟踪中的漏检：连续漏 1 帧 {res['d435']['gap_hist']['1']} 次，2-4 帧 {res['d435']['gap_hist']['2-4']} 次，"
          f"5-29 帧 {res['d435']['gap_hist']['5-29']} 次")
    co = color_only(c, ok, u, v, ref["r"] if ref else None)
    if co and S.get("ref"):
        print(f"  只用{what}找（实时能用的方法）：球在画面里的 {co['ball_frames']} 帧中找对 {co['right']} 帧；"
              f"{co['wrong']} 帧找到的是别的东西（误检）")
        res["d435_color_only"] = co
    dR = c.get("detections_right")
    if dR and B > 0 and p0 is not None:
        okR, uR, vR, _, _ = cam_arrays(c, "detections_right")
        n = min(len(okR), len(ok))
        both = ok[:n] & okR[:n]
        disp = np.where(both, u[:n] - uR[:n], np.nan)
        Zs = K[0] * B / disp
        P = Zs[:, None] * np.stack([(u[:n] - K[2]) / K[0], (v[:n] - K[3]) / K[1], np.ones(n)], 1)
        h_st = (P - p0) @ up
        lat = np.linalg.norm((P - p0) - h_st[:, None] * up, axis=1)
        dh_ = np.abs(h_st - h[:n])
        if both.sum():
            print(f"  立体（左右两路）：左图找到球的 {int(ok.sum())} 帧中右图也找到 {int(both.sum())} 帧；立体测的高度和"
                  f"“竖直线”高度相差中位数 {100 * np.nanmedian(dh_):.1f} cm（90% {100 * np.nanpercentile(dh_, 90):.1f} cm）；"
                  f"球离拍子中心竖直线的水平距离中位数 {100 * np.nanmedian(lat):.1f} cm")
            res["stereo"] = {"both": int(both.sum()), "dh_med_m": float(np.nanmedian(dh_)),
                             "lateral_med_m": float(np.nanmedian(lat))}
    if ir:
        gin, gout = det_col(c, "gin"), det_col(c, "gout")
        con = gin - gout
        rows = []
        for lo, hi_ in zip(BINS[:-1], BINS[1:]):
            m = np.isfinite(con) & np.isfinite(h) & (h >= lo - (0.03 if lo == 0 else 0)) & (h < hi_)
            if m.sum() >= 3:
                rows.append((lo, hi_, int(m.sum()), float(np.median(gin[m])), float(np.median(gout[m])),
                             float(np.median(con[m])), float(np.percentile(np.abs(con[m]), 10))))
        if rows:
            print("  红外里球和背后的亮度（只有亮度差，没有颜色）：")
            for lo, hi_, n_, gi, go, cm, c10 in rows:
                print(f"    {100 * lo:3.0f}-{100 * hi_:2.0f} cm：{n_:4d} 帧，球 {gi:5.0f}，背后 {go:5.0f}，差 {cm:+5.0f}"
                      f"（最弱 10% 的帧 |差| ≤ {c10:.0f}）")
            res["ir_contrast"] = rows
    fast = np.isfinite(vel) & (np.abs(vel) > 1.0)
    if fast.sum():
        print(f"  快速运动（|竖直速度| > 1 m/s）的帧：{fast.sum()}，其中找到 {int((fast & ok).sum())}"
              f"（{100 * (fast & ok).sum() / fast.sum():.0f}%），拖影长/短轴中位数 {np.nanmedian(el[fast & ok]):.2f}")

    # ---------------- top camera ----------------
    ct = S["top"]
    okt, ut, vt, rt, elt = cam_arrays(ct)
    tt = np.array(ct["th"], float)[:len(okt)]
    print(f"\n[顶部相机] {ct['frames']} 帧，{ct['fps']:.0f} fps，找到球 {okt.sum()} 帧")
    say_color_check("top", refs.get("top"))
    rft = refs.get("top") or {}
    ref_t = ({"u": rft["u"], "v": rft["v"], "r": rft["r"], "i0": 0} if rft.get("found")
             else rest_reference(tt, okt, ut, vt, rt))
    co_t = color_only(ct, okt, ut, vt, ref_t["r"] if ref_t else None)
    if co_t and S.get("ref"):
        print(f"  只用颜色找（实时能用的方法）：球在画面里的 {co_t['ball_frames']} 帧中找对 {co_t['right']} 帧；"
              f"{co_t['wrong']} 帧找到的是别的东西（误检）")
        res["top_color_only"] = co_t
    tb = np.array(ct.get("tb", []), float)[:len(okt)]
    if len(tb) and len(tb) == len(tt) and np.all(tb > 0):
        dl = tt - (tb + S["wall_minus_mono"])
        print(f"  驱动收到帧 → Python 拿到帧：{1000 * np.median(dl):.0f} ms（抖动 {1000 * np.std(dl):.0f} ms）")
    shift, fit = None, None
    if okt.sum() >= 10 and np.isfinite(h).sum() >= 10:
        P = np.stack([ut[okt], vt[okt]], 1)
        P0 = P - P.mean(0)
        axis = np.linalg.svd(P0, full_matrices=False)[2][0]  # main direction of the top track = vertical
        w = (np.stack([ut, vt], 1) - P.mean(0)) @ axis
        best = (-1.0, None, None)
        for s in np.arange(-0.10, 0.40, 0.002):
            hq = interp_track(tt[okt] - s, t, h, max_gap=0.06)
            m = np.isfinite(hq)
            if m.sum() < 15 or np.ptp(hq[m]) < 0.08:
                continue
            A = np.stack([hq[m], np.ones(m.sum())], 1)
            coef, *_ = np.linalg.lstsq(A, w[okt][m], rcond=None)
            pred = A @ coef
            r2 = 1 - np.sum((w[okt][m] - pred) ** 2) / np.sum((w[okt][m] - w[okt][m].mean()) ** 2)
            if r2 > best[0]:
                best = (r2, s, coef)
        if best[1] is not None:
            shift, fit = best[1], best[2]
            print(f"  和 D435i 对时：顶部相机比 D435i 的曝光时刻晚 {1000 * shift:.0f} ms 到达 Python（拟合 R² {best[0]:.3f}；"
                  f"每 10 cm 高度 = {abs(fit[0]) * 0.1:.0f} px）")
            res["top_shift_s"], res["top_fit_r2"], res["top_px_per_m"] = float(shift), float(best[0]), float(abs(fit[0]))
    if shift is not None:
        h_t = interp_track(tt - shift, t, h, max_gap=0.06)
        vt_ = interp_track(tt - shift, t, vel, max_gap=0.06)
        tab_t = band_table(np.where(np.isfinite(vt_) & (np.abs(vt_) > 0.2), h_t, np.nan), okt)
    else:
        h_t = np.full(len(tt), np.nan)
        tab_t = []
        print("  ！对不上时间（球的轨迹太少，或者 D435i 没有高度）：只画检测点")
    res["top"] = {"found": int(okt.sum()), "frames": int(len(okt)), "bands": tab_t}
    gt = gaps(okt)
    print(f"  跟踪中的漏检：连续漏 1 帧 {int((gt == 1).sum())} 次，2-4 帧 {int(((gt >= 2) & (gt <= 4)).sum())} 次，"
          f"5-29 帧 {int((gt >= 5).sum())} 次")

    # ---------------- table ----------------
    print("\n球在运动时（竖直速度 > 0.2 m/s），各高度（拍子上方，按 D435i 测的高度）找到球的比例：")
    print(f"  {'高度':>10s} | {'D435i 找到/帧':>14s} | {'顶部 找到/帧':>13s}")
    for k, (lo, hi_, n, f) in enumerate(tab_d):
        top_s = ""
        if tab_t:
            _, _, n2, f2 = tab_t[k]
            top_s = f"{f2:4d}/{n2:<4d} {('%3.0f%%' % (100 * f2 / n2)) if n2 else '   -'}"
        print(f"  {100 * lo:3.0f}-{100 * hi_:2.0f} cm | {f:5d}/{n:<5d} {('%3.0f%%' % (100 * f / n)) if n else '   -'} | {top_s}")
    print("  （D435i 的比例只算在被跟踪期间的短漏检，顶部相机的比例 = D435i 跟踪到球时顶部相机也找到的比例）")

    # ---------------- pictures ----------------
    fi = d / "d435_ball.jpg" if (d / "d435_ball.jpg").exists() else frame_file(d, "d435", ref["i0"] if ref else 0)
    if fi is not None:
        img = cv2.imread(str(fi))
        if p0 is not None:
            for hh in np.arange(0.0, 0.601, 0.1):
                p = p0 + hh * up
                uu, vv = K[0] * p[0] / p[2] + K[2], K[1] * p[1] / p[2] + K[3]
                rr = K[0] * R_BALL / p[2]
                cv2.circle(img, (int(uu), int(vv)), int(rr), (255, 255, 255), 1)
                cv2.putText(img, f"{int(round(100 * hh))}cm", (int(uu + rr + 4), int(vv + 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        for i in np.nonzero(ok)[0]:
            cv2.circle(img, (int(u[i]), int(v[i])), 2, color_of(h[i]), -1)
        cv2.imwrite(str(d / "d435_overlay.jpg"), img)
    ft = d / "top_ball.jpg" if (d / "top_ball.jpg").exists() else frame_file(d, "top", ref_t["i0"] if ref_t else 0)
    if ft is not None:
        img = cv2.imread(str(ft))
        for i in np.nonzero(okt)[0]:
            cv2.circle(img, (int(ut[i]), int(vt[i])), 3, color_of(h_t[i]), -1)
        if ref_t:
            cv2.circle(img, (int(ref_t["u"]), int(ref_t["v"])), int(ref_t["r"]) + 4, (255, 255, 255), 1)
            print(f"\n顶部相机里球在拍子上时在 ({ref_t['u']:.0f}, {ref_t['v']:.0f}) px，半径 {ref_t['r']:.1f} px")
        cv2.imwrite(str(d / "top_overlay.jpg"), img)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        t00 = t[0]
        ax[0].plot(t - t00, 100 * h, ".", ms=3, label="D435i height (cm)")
        if fit is not None:
            ax[0].plot(tt[okt] - shift - t00, 100 * ((ut[okt] * axis[0] + vt[okt] * axis[1] - P.mean(0) @ axis)
                                                     - fit[1]) / fit[0], "x", ms=4, label="top camera (mapped)")
        ax[0].set_ylabel("height above paddle (cm)")
        ax[0].legend()
        ax[0].grid(alpha=0.3)
        ax[1].plot(t - t00, ok * 1.0, "|", ms=8, label="D435i found")
        ax[1].plot(tt - (shift or 0) - t00, okt * 0.5, "|", ms=8, label="top found")
        ax[1].set_yticks([0.5, 1.0])
        ax[1].set_yticklabels(["top", "D435i"])
        ax[1].set_ylim(0.3, 1.2)
        ax[1].set_xlabel("time (s)")
        fig.tight_layout()
        fig.savefig(d / "timeline.png", dpi=110)
    except Exception as e:  # noqa: BLE001
        print("timeline plot failed:", e)
    (d / "coverage.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"\n图：{d / 'd435_overlay.jpg'}\n    {d / 'top_overlay.jpg'}\n    {d / 'timeline.png'}")


if __name__ == "__main__":
    main()
