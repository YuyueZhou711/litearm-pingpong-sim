#!/usr/bin/env python3
"""Measure how the player really plays the ball to the robot (the training's biggest random variable), and how the
real ball bounces off the printed paddle.

Setup: tools/ball_stream.py --volume return running (it sends every D435i ball position to 127.0.0.1:9870); the arm
holds the lob rally's ready pose (real/goto_pose.py --backend real --target return). Play ~20 balls toward the paddle
the way you will in the rally. Every ball is cut out of the stream, fitted with the flight model (effective gravity,
quadratic drag; robust, weighted by the D435i's noise: mostly along its viewing ray), and printed at once:

  first seen      where the camera first had it (the work volume starts at x = 1.15 m: the player stays out)
  at x = 1.2 m    the fitted path extrapolated back to the player's hand plane: height, sideways position
  speed / angle   at the first point (angle + = upward)
  apex            highest point of the path (above the table)
  T               time from x = 1.1 m (measured, no extrapolation) to the ready face's x (0.45 m)
  arrival         where it crosses x = 0.45 m (y sideways, z height), speed, how steep it comes down
  plays           does the path go through the safe hit zone (spec.RETURN_V4)
  bounce          if it hit the still paddle: normal restitution e (training: 0.70-0.90) and the tangential ratio

Ctrl+C (or --balls N): summary, the training ranges this suggests (+ margins), logs/throws/<time>.jsonl and a figure
logs/figures/fig_throws_<time>.png.

    python tools/record_throws.py [--balls 20]
    python tools/record_throws.py --test 30     # synthetic check of the fitting
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402

R4 = spec.RETURN_V4
G = 9.59  # effective gravity of a table-tennis ball (buoyancy, added mass)
K_DRAG = 0.13
SIGMA = np.array([0.003, 0.016, 0.004])  # m per base axis: the new D435i looks along +y (docs/02_scene_and_cameras.md)
X_HAND = 1.2  # m: the player's hand plane for the extrapolation
OUT = ROOT / "logs" / "throws"


def accel(v):
    return -K_DRAG * np.linalg.norm(v, axis=-1, keepdims=True) * v - np.array([0.0, 0.0, G])


def fly(p, v, dt, n, x_stop=None):
    """n steps of dt (may be negative) -> positions (n + 1, 3), velocities. x_stop: stop once x >= x_stop (backward
    in time drag turns into a push: never integrate further back than needed)."""
    P, V = [p.copy()], [v.copy()]
    for _ in range(n):
        if x_stop is not None and (p[0] >= x_stop or p[2] < -0.5 or np.linalg.norm(v) > 30):
            break
        a = accel(v)
        v1 = v + a * dt
        a1 = accel(v1)
        v1 = v + 0.5 * (a + a1) * dt
        p = p + 0.5 * (v + v1) * dt
        v = v1
        P.append(p.copy())
        V.append(v.copy())
    return np.array(P), np.array(V)


def predict(p0, v0, t):
    """Positions at times t (>= 0) from (p0, v0) at t = 0."""
    n = int(np.ceil(t.max() / 0.002)) + 1
    P, _ = fly(p0, v0, 0.002, n)
    tt = np.arange(n + 1) * 0.002
    return np.stack([np.interp(t, tt, P[:, j]) for j in range(3)], 1)


def fit(t, P):
    """Robust weighted least squares of (p0, v0) at t[0]. -> p0, v0, rms (mm per axis), inliers."""
    from scipy.optimize import least_squares

    t = t - t[0]
    A = np.c_[np.ones_like(t), t, 0.5 * t * t]
    c, *_ = np.linalg.lstsq(A, P, rcond=None)  # constant-acceleration start
    x0 = np.r_[c[0], c[1]]

    def res(x, m):
        return ((predict(x[:3], x[3:], t[m]) - P[m]) / SIGMA).ravel()

    m = np.ones(len(t), bool)
    for _ in range(2):
        sol = least_squares(res, x0, args=(m,), loss="soft_l1", f_scale=2.0)
        r = np.abs((predict(sol.x[:3], sol.x[3:], t) - P) / SIGMA).max(1)
        m = r < 4.0
        x0 = sol.x
        if m.sum() < 6:
            m[:] = True
            break
    rms = 1000 * np.sqrt(np.mean((predict(x0[:3], x0[3:], t[m]) - P[m]) ** 2, 0))
    return x0[:3], x0[3:], rms, m


def paddle_ready():
    """Face centre and normal at the ready pose (as the arm holds it: model angles = READY)."""
    T = UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK).fk(R4.DEFAULT_JOINT_POS)
    return T[:3, 3].copy(), T[:3, 2].copy()


def in_zone(p):
    q = p - np.array(R4.BALL_OFFSET)
    r, phi = np.hypot(q[0], q[1]), np.degrees(abs(np.arctan2(q[1], q[0])))
    Z = R4.HIT_ZONE
    return Z["r"][0] <= r <= Z["r"][1] and phi <= Z["phi_deg"] and Z["z"][0] <= q[2] <= Z["z"][1]


def trim_release(t, P, v_min=1.0):
    """Drop the frames before the throw (the ball held in the hand / lying still): start where it moves > v_min m/s
    for 3 frames in a row."""
    if len(t) < 5:
        return t, P
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) / np.maximum(np.diff(t), 1e-3)
    moving = v > v_min
    for i in range(len(moving) - 2):
        if moving[i] and moving[i + 1] and moving[i + 2]:
            return t[i:], P[i:]
    return t, P


def process(t, P):
    """One ball's measurements -> its numbers (None if not a usable incoming ball)."""
    t, P = trim_release(np.asarray(t, float), np.asarray(P, float))
    if len(t) < 10 or P[0, 0] - P[:, 0].min() < 0.25:
        return None
    c, n = paddle_ready()
    rel = P - c
    dn = rel @ n - spec.BOUNCE.BALL_RADIUS
    lat = np.linalg.norm(rel - np.outer(rel @ n, n), axis=1)
    # the bounce off the paddle: the first close approach to the face after which the ball moves away from it
    kb = None
    for k in range(2, len(t) - 3):
        if dn[k] < 0.04 and lat[k] < R4.PADDLE_RADIUS + 0.03 and dn[k] <= dn[k - 1] and dn[k + 2] > dn[k] + 0.005:
            kb = k
            break
    # the end of the incoming flight: the paddle bounce, a table bounce or the ball leaving
    if kb is None:
        vz = np.gradient(P[:, 2], t)
        up = np.where((P[:, 2] < 0.08) & (vz > 0.5))[0]
        kend = up[0] if len(up) else len(t)
    else:
        kend = kb
    tin, Pin = t[:max(kend - 1, 0)], P[:max(kend - 1, 0)]
    if len(tin) < 8:
        return None
    p0, v0, rms, m = fit(tin, Pin)
    out = {"n": int(len(tin)), "first": P[0].round(3).tolist(), "rms_mm": rms.round(1).tolist(),
           "speed0": float(np.linalg.norm(v0)), "angle0": float(np.degrees(np.arctan2(v0[2], np.hypot(v0[0], v0[1]))))}
    # back to the hand plane, forward to the ready face's x
    back, vb = fly(p0, v0, -0.002, 600, x_stop=X_HAND + 0.002)
    kh = np.where(back[:, 0] >= X_HAND)[0]
    if len(kh):
        out["hand"] = back[kh[0]].round(3).tolist()
        t_hand = -0.002 * kh[0]
    else:
        out["hand"] = None
        t_hand = 0.0
    fwd, vf = fly(p0, v0, 0.002, 800)
    ka = np.where(fwd[:, 0] <= c[0])[0]
    path = np.r_[back[:(kh[0] + 1 if len(kh) else 1)][::-1], fwd[:(ka[0] + 1 if len(ka) else len(fwd))]]
    out["apex"] = float(path[:, 2].max())
    out["plays"] = bool(any(in_zone(p) for p in fwd[: (ka[0] + 40 if len(ka) else len(fwd))]))
    if len(ka):
        pa, va = fwd[ka[0]], vf[ka[0]]
        # T: from x = 1.1 m (inside the camera's work volume: measured, not extrapolated) to the ready face's x
        path_x = np.r_[back[::-1, 0], fwd[1:, 0]]
        i11 = np.where(path_x <= 1.1)[0]
        t11 = (i11[0] - (len(back) - 1)) * 0.002 if len(i11) else 0.0
        if p0[0] < 1.08:  # first seen nearer than 1.1 m (the player stands close): start there, never before the throw
            t11 = 0.0
        out.update(arrival=pa.round(3).tolist(), T=float(0.002 * ka[0] - t11), speed_in=float(np.linalg.norm(va)),
                   descent=float(np.degrees(np.arctan2(-va[2], np.hypot(va[0], va[1])))))
    if kb is not None and len(t) - kb > 7:
        tout, Pout = t[kb + 1:], P[kb + 1:]
        stop = np.where(np.abs(np.diff(tout)) > 0.06)[0]
        if len(stop):
            tout, Pout = tout[:stop[0] + 1], Pout[:stop[0] + 1]
        if len(tout) >= 6:
            p1, v1, _, _ = fit(tout, Pout)
            tb = t[kb]
            vin = predict(p0, v0, np.array([tb - tin[0] - 0.002, tb - tin[0]]))
            vin = (vin[1] - vin[0]) / 0.002
            back1, vback = fly(p1, v1, -0.002, max(1, int(round((tout[0] - tb) / 0.002))))
            vout = vback[-1]
            vn_in, vn_out = float(vin @ n), float(vout @ n)
            vt_in, vt_out = vin - vn_in * n, vout - vn_out * n
            out["bounce"] = {"e": float(-vn_out / vn_in) if vn_in < -0.3 else None,
                             "tangential": float(np.linalg.norm(vt_out) / max(np.linalg.norm(vt_in), 1e-3)),
                             "v_in_n": vn_in, "off_centre_mm": float(1000 * lat[kb])}
    return out


def line(k, r):
    s = f"球 {k}: "
    if r is None:
        return s + "没认出完整的来球（点太少 / 没往机械臂飞）"
    h = r.get("hand")
    s += (f"x=1.2 m 处高 {h[2]:.2f} m、横 {h[1]:+.2f} m；" if h else f"第一次看到 {r['first']}；")
    s += f"速度 {r['speed0']:.1f} m/s、仰角 {r['angle0']:+.0f}°；最高点 {r['apex']:.2f} m"
    if "arrival" in r:
        s += (f"；从 x=1.1 m 到拍子用时 T {r['T']:.2f} s，横 {r['arrival'][1]:+.2f} m、高 {r['arrival'][2]:.2f} m，"
              f"{r['speed_in']:.1f} m/s、下落 {r['descent']:.0f}°")
    s += "；进击球区 ✓" if r["plays"] else "；不进击球区"
    b = r.get("bounce")
    if b and b["e"] is not None:
        s += f"；打在拍子上（离中心 {b['off_centre_mm']:.0f} mm）弹回：e {b['e']:.2f}、切向保留 {b['tangential']:.2f}"
    s += f"   [拟合误差 x/y/z {r['rms_mm'][0]:.0f}/{r['rms_mm'][1]:.0f}/{r['rms_mm'][2]:.0f} mm, {r['n']} 点]"
    return s


def summary(results, stamp):
    R = [r for r in results if r]
    if not R:
        print("没有可用的球")
        return
    def pr(name, vals, unit=""):
        v = np.array([x for x in vals if x is not None], float)
        if len(v):
            print(f"  {name:24s} n {len(v):3d}   min {v.min():6.2f}  p10 {np.percentile(v, 10):6.2f}  median {np.median(v):6.2f}  "
                  f"p90 {np.percentile(v, 90):6.2f}  max {v.max():6.2f} {unit}")
        return v
    print(f"\n==== {len(R)} 个球 ====")
    hz = pr("x=1.2 m 处高度", [r["hand"][2] if r.get("hand") else None for r in R], "m")
    hy = pr("x=1.2 m 处横向", [r["hand"][1] if r.get("hand") else None for r in R], "m")
    pr("速度（第一个点）", [r["speed0"] for r in R], "m/s")
    pr("仰角（第一个点）", [r["angle0"] for r in R], "deg")
    pr("最高点", [r["apex"] for r in R], "m")
    T = pr("T：x=1.1 m 到拍子", [r.get("T") for r in R], "s")
    ay = pr("到达横向 y", [r["arrival"][1] if "arrival" in r else None for r in R], "m")
    az = pr("到达高度 z", [r["arrival"][2] if "arrival" in r else None for r in R], "m")
    pr("到达速度", [r.get("speed_in") for r in R], "m/s")
    pr("下落角", [r.get("descent") for r in R], "deg")
    print(f"  进击球区: {np.mean([r['plays'] for r in R]):.0%}")
    e = pr("拍子恢复系数 e", [r["bounce"]["e"] for r in R if r.get("bounce")], "")
    pr("切向保留", [r["bounce"]["tangential"] for r in R if r.get("bounce") and r["bounce"]["e"] is not None], "")
    print("\n建议的训练范围（实测 p5-p95 外扩 15 %；现在 v4 的值在括号里）：")
    def rng(v, lo_floor=None):
        lo, hi = np.percentile(v, 5), np.percentile(v, 95)
        w = hi - lo
        lo, hi = lo - 0.15 * w, hi + 0.15 * w
        return (round(float(max(lo, lo_floor) if lo_floor is not None else lo), 2), round(float(hi), 2))
    if len(T):
        print(f"  T（x=1.1 m 起，训练的 FLIGHT_T 从出手算）   {rng(T, 0.2)}  （{R4.FLIGHT_T}）")
    if len(hz):
        print(f"  SPAWN_DZ（出手高 - 0.35） {tuple(round(float(x) - R4.READY_FACE[2], 2) for x in rng(hz))}  （{R4.SPAWN_DZ}）")
    if len(hy):
        print(f"  SPAWN_Y                  {rng(hy)}  （{R4.SPAWN_Y}）")
    if len(ay):
        print(f"  到达横向 y（拍子在 +0.10） {rng(ay)}；正向（|y-0.10| < 6 cm）占 {np.mean(np.abs(ay - 0.10) < 0.06):.0%}")
    if len(az):
        print(f"  到达高度 z               {rng(az)}")
    if len(e):
        print(f"  BALL_RESTITUTION         {rng(e)}  （{R4.BALL_RESTITUTION}）")
    figure(results, stamp)


def figure(results, stamp):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib import font_manager as fm

    try:
        fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    except Exception:  # noqa: BLE001
        pass
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6))
    c, n = paddle_ready()
    for r in results:
        if not r or "raw" not in r:
            continue
        P = np.array(r["raw"])
        col = "#2a78d6" if r["plays"] else "#eb6834"
        a1.plot(P[:, 0], P[:, 2], ".", ms=3, color=col, alpha=0.7)
        a2.plot(P[:, 1], P[:, 0], ".", ms=3, color=col, alpha=0.7)
    a1.add_patch(plt.Rectangle((0.40, 0.30), 0.16, 0.05, color="#184f95", alpha=0.4))
    a1.plot(c[0], c[2], "s", color="#0b0b0b")
    a1.set_xlabel("x（m，机械臂正前方）")
    a1.set_ylabel("z（m，离桌面）")
    a1.invert_xaxis()
    a1.set_title("侧视：蓝 = 进击球区，橙 = 不进", loc="left")
    ph = np.radians(np.linspace(-45, 45, 40))
    a2.plot(np.r_[0.40 * np.sin(ph), 0.56 * np.sin(ph[::-1]), 0.40 * np.sin(ph[0])],
            np.r_[0.40 * np.cos(ph), 0.56 * np.cos(ph[::-1]), 0.40 * np.cos(ph[0])], color="#184f95")
    a2.plot(c[1], c[0], "s", color="#0b0b0b")
    a2.set_xlabel("y（m，+ = 机械臂左侧）")
    a2.set_ylabel("x（m）")
    a2.invert_xaxis()
    a2.set_aspect("equal")
    a2.set_title("俯视：击球区", loc="left")
    for a in (a1, a2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    out = ROOT / "logs" / "figures" / f"fig_throws_{stamp}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print("figure:", out)


# ------------------------------------------------------------------------------------------------- synthetic check
def synthetic(n_balls: int):
    """Training-like shots (0.3-0.6 s) + measurements like the new D435i + a bounce off the still paddle (e 0.80)."""
    sys.path.insert(0, str(ROOT / "real"))
    import deploy_return as D

    D.R = R4
    rng = np.random.default_rng(3)
    c, nrm = paddle_ready()
    errs = {"T": [], "apex": [], "ay": [], "az": [], "e": []}
    k = 0
    while k < n_balls:
        s = D.make_shot_zone(rng, kinds=(0,), flight=(0.30, 0.60))
        if s["p0"][0] < X_HAND + 0.05:  # the truth must pass the hand plane x = 1.2 m
            continue
        p, v = s["p0"].copy(), s["v0"].copy()
        k_ = 0.13
        t, P, traj = 0.0, [], []
        bounced = False
        apex = p[2]
        while t < 1.6 and p[2] > 0.02:
            a = -k_ * np.linalg.norm(v) * v - np.array([0, 0, G])
            v1 = v + a * 0.001
            p = p + 0.5 * (v + v1) * 0.001
            v = v1
            t += 0.001
            apex = max(apex, p[2]) if not bounced else apex
            rel = p - c
            if not bounced and rel @ nrm - spec.BOUNCE.BALL_RADIUS < 0 and np.linalg.norm(rel - (rel @ nrm) * nrm) < 0.075:
                vn = v @ nrm
                v = v - 1.8 * vn * nrm
                bounced = True
            traj.append((t, p.copy()))
        # truth: T from x = 1.2 to the face's x, arrival
        tr = np.array([q for _, q in traj])
        tt = np.array([a for a, _ in traj])
        i_h = np.where(tr[:, 0] <= X_HAND)[0]
        i_a = np.where(tr[:, 0] <= c[0])[0]
        if not len(i_h) or not len(i_a) or not bounced:
            continue
        frames = [(a, q) for a, q in traj if 0 < q[0] < 1.15 and q[2] > 0.05]
        fr_t = np.array([a for a, _ in frames])[::11]  # ~90 fps
        fr_p = np.array([q for _, q in frames])[::11] + SIGMA * rng.standard_normal((len(fr_t), 3))
        r = process(fr_t, fr_p)
        if r is None or "T" not in r:
            continue
        errs["T"].append(r["T"] - (tt[i_a[0]] - tt[i_h[0]]))
        errs["apex"].append(r["apex"] - apex)
        errs["ay"].append(r["arrival"][1] - tr[i_a[0], 1])
        errs["az"].append(r["arrival"][2] - tr[i_a[0], 2])
        if r.get("bounce") and r["bounce"]["e"] is not None:
            errs["e"].append(r["bounce"]["e"] - 0.8)
        k += 1
    for kk, v in errs.items():
        v = np.array(v)
        if len(v):
            print(f"  {kk:5s} error: median {np.median(v):+.3f}, p90 |.| {np.percentile(np.abs(v), 90):.3f}  (n {len(v)})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--balls", type=int, default=0, help="stop after this many usable balls (0 = until Ctrl+C)")
    ap.add_argument("--port", type=int, default=9870)
    ap.add_argument("--test", type=int, default=0, help="synthetic check with this many balls (no camera)")
    a = ap.parse_args()
    if a.test:
        synthetic(a.test)
        return
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", a.port))
    except OSError:
        raise SystemExit(f"port {a.port} is taken: close real/deploy_*.py (only one program can read the ball stream)")
    sock.settimeout(0.05)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    fj = open(OUT / f"{stamp}.jsonl", "w")
    print(f"等球：相机程序 tools/ball_stream.py --volume return 要开着；机械臂停在准备姿态。往拍子打球，每个球打完会显示一行。"
          f"\nCtrl+C 结束并汇总（记录：{OUT / (stamp + '.jsonl')}）", flush=True)
    track, results, last = [], [], 0.0
    try:
        while True:
            try:
                m = json.loads(sock.recv(65536))
            except socket.timeout:
                m = None
            now = time.time()
            if m and "ball_base" in m:
                t, p = float(m["t"]), np.array(m["ball_base"], float)
                if track and t - track[-1][0] > 0.12:
                    track = [] if len(track) < 10 else track
                if not track and p[0] < 0.6:
                    continue  # a ball starts on the player's side
                if not track or t > track[-1][0]:
                    track.append((t, p))
                last = now
            if track and now - last > 0.3:  # the ball is gone: one ball done
                tt = np.array([x for x, _ in track])
                PP = np.array([x for _, x in track])
                r = process(tt, PP)
                track = []
                if r is None:
                    continue
                r["raw"] = PP.round(4).tolist()
                r["t_raw"] = (tt - tt[0]).round(4).tolist()
                results.append(r)
                print(line(len(results), r), flush=True)
                fj.write(json.dumps(r) + "\n")
                fj.flush()
                if a.balls and len(results) >= a.balls:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        fj.close()
        summary(results, stamp)


if __name__ == "__main__":
    main()
