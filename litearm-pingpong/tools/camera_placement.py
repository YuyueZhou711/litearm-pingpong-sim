#!/usr/bin/env python3
"""Where to put the D435i for the lob rally: for candidate poses, how early it sees the incoming lob and how precise
its stereo is where it matters -- on the training's shot distribution (spec.RETURN_V4, balls whose path crosses the
hit zone), D435i infrared at 848x480 / 90 fps (fx 426 px, baseline 50 mm, both images must see the ball, 20 px margin).

  lead      : time from the first frame the ball is seen until it reaches the hit zone (the policy's reaction time)
  seen late : share of balls seen less than 0.3 s before the hit zone (measured in MuJoCo: returned 73 % when seen
              >= 0.2 s before, 26 % when later)
  tracked   : share of the last 0.3 s before the hit zone the ball is in view
  noise     : stereo noise along the viewing ray at the hit zone (disparity noise 0.5 px, which gives the ~10 mm of
              today's camera at 0.67 m) and how much of it lands on the robot's y (sideways) and z (height) -- an error
              along x (the flight direction) only shifts the timing a little

    python tools/camera_placement.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT / "source"))
import deploy_return as D  # noqa: E402

from rebot_lab import spec  # noqa: E402

D.R = spec.RETURN_V4
FX, W, H, B, MARGIN, FPS = 426.1, 848, 480, 0.0502, 20.0, 90.0
SIGMA_DISP = 0.5  # px


def look_at(pos, target, portrait=False):
    """R_cam_from_base for a camera at pos looking at target (image x right, y down; portrait: turned 90 deg)."""
    z = np.asarray(target, float) - np.asarray(pos, float)
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rcb = np.stack([x, y, z])
    if portrait:
        Rcb = np.stack([y, -x, z])
    return Rcb


def visible(Rcb, pos, P):
    pc = (P - pos) @ Rcb.T
    Z = pc[:, 2]
    ok = Z > 0.25
    u = FX * pc[:, 0] / np.where(ok, Z, 1) + W / 2
    v = FX * pc[:, 1] / np.where(ok, Z, 1) + H / 2
    uR = u - FX * B / np.where(ok, Z, 1)
    return ok & (u > MARGIN) & (u < W - MARGIN) & (uR > MARGIN) & (uR < W - MARGIN) & (v > MARGIN) & (v < H - MARGIN)


def flights(n=400, seed=0):
    """Played shots: (times, positions until the hit zone, the time the path first enters the zone)."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = D.make_shot_zone(rng, kinds=(0, 1))
        if not s["play"]:
            continue
        p, v, t = s["p0"].copy(), s["v0"].copy(), 0.0
        P, T = [p.copy()], [0.0]
        t_hit = None
        for _ in range(900):
            a = D._accel(v, s["w"], s["k"], s["km"], s["g"])
            v1 = v + a * 0.002
            p = p + 0.5 * (v + v1) * 0.002
            v, t = v1, t + 0.002
            P.append(p.copy())
            T.append(t)
            if D.sector_out(p - np.array(D.R.BALL_OFFSET), D.R.HIT_ZONE) == 0.0:
                t_hit = t
                break
            if p[2] < 0.02:
                break
        if t_hit is not None:
            out.append((np.array(T), np.array(P), t_hit, s))
    return out


def zone_points():
    """Where the ball is when hit: the hit zone (paddle centre) + one ball radius along the ready normal."""
    rr, pp, zz = np.meshgrid(np.linspace(0.40, 0.56, 6), np.radians(np.linspace(-45, 45, 13)), np.linspace(0.30, 0.35, 2))
    return np.c_[(rr * np.cos(pp)).ravel(), (rr * np.sin(pp)).ravel(), zz.ravel()] + np.array(D.R.BALL_OFFSET)


def evaluate(name, pos, target, portrait, F):
    pos = np.asarray(pos, float)
    Rcb = look_at(pos, target, portrait)
    leads, tracked, ns, ys, zs = [], [], [], [], []
    for T, P, t_hit, s in F:
        fr = np.arange(0.0, t_hit, 1.0 / FPS)
        Pf = np.stack([np.interp(fr, T, P[:, j]) for j in range(3)], 1)
        vis = visible(Rcb, pos, Pf)
        leads.append(t_hit - fr[vis][0] if vis.any() else 0.0)
        last = fr > t_hit - 0.3
        tracked.append(vis[last].mean() if last.any() else 0.0)
        ph = P[-1]
        ray = (ph - pos) / np.linalg.norm(ph - pos)
        Z = float((ph - pos) @ Rcb[2])
        sig = Z * Z * SIGMA_DISP / (FX * B)
        ns.append(sig)
        ys.append(abs(ray[1]) * sig)
        zs.append(abs(ray[2]) * sig)
    leads = np.array(leads)
    return {"name": name, "pos": pos.round(2).tolist(), "target": list(target), "portrait": portrait,
            "zone_in_view": float(visible(Rcb, pos, zone_points()).mean()),
            "lead_median": float(np.median(leads)), "lead_p10": float(np.percentile(leads, 10)),
            "seen_late": float(np.mean(leads < 0.3)), "never": float(np.mean(leads == 0.0)),
            "tracked": float(np.mean(tracked)), "noise_mm": 1000 * float(np.median(ns)),
            "noise_y_mm": 1000 * float(np.median(ys)), "noise_z_mm": 1000 * float(np.median(zs))}


def main() -> None:
    cal = json.loads((ROOT / "logs" / "calib" / "cams_to_base.json").read_text())
    ir = cal["d435"]["ir1"]
    Rc, tc = np.array(ir["R_cam_from_base"]), np.array(ir["t_cam_from_base"])
    cur_pos = -Rc.T @ tc
    F = flights()
    print(f"{len(F)} played lobs (training mix of frontal / anywhere in the hit zone, 0.35-1.0 s)\n")
    rows = []
    # today's camera, exactly as calibrated
    leads, tracked = [], []
    for T, P, t_hit, s in F:
        fr = np.arange(0.0, t_hit, 1.0 / FPS)
        Pf = np.stack([np.interp(fr, T, P[:, j]) for j in range(3)], 1)
        pc = Pf @ Rc.T + tc
        Z = pc[:, 2]
        u = ir["K"][0][0] * pc[:, 0] / Z + ir["K"][0][2]
        v = ir["K"][1][1] * pc[:, 1] / Z + ir["K"][1][2]
        uR = u - ir["K"][0][0] * B / Z
        vis = (Z > 0.25) & (u > MARGIN) & (u < W - MARGIN) & (uR > MARGIN) & (uR < W - MARGIN) & (v > MARGIN) & (v < H - MARGIN)
        leads.append(t_hit - fr[vis][0] if vis.any() else 0.0)
        tracked.append(vis[fr > t_hit - 0.3].mean())
    leads = np.array(leads)
    Zh = float(np.median([(P[-1] - cur_pos) @ Rc[2] for _, P, _, _ in F]))
    sig = Zh * Zh * SIGMA_DISP / (FX * B)
    rows.append({"name": "today (calibrated)", "pos": cur_pos.round(2).tolist(), "target": "+y", "portrait": False,
                 "lead_median": float(np.median(leads)), "lead_p10": float(np.percentile(leads, 10)),
                 "seen_late": float(np.mean(leads < 0.3)), "never": float(np.mean(leads == 0.0)),
                 "tracked": float(np.mean(tracked)), "noise_mm": 1000 * sig, "noise_y_mm": 1000 * sig, "noise_z_mm": 0.0})
    C = [
        ("side, further + higher", (0.80, -1.00, 1.00), (0.80, 0.05, 0.75), False),
        ("side, further + higher, portrait", (0.80, -1.00, 1.00), (0.80, 0.05, 0.75), True),
        ("side, 1.3 m away, portrait", (0.80, -1.30, 1.10), (0.80, 0.05, 0.75), True),
        ("front-side diagonal, portrait", (1.40, -0.90, 1.10), (0.70, 0.05, 0.65), True),
        ("behind-above the robot", (-0.40, 0.05, 1.40), (0.90, 0.05, 0.60), False),
        ("behind-above, higher", (-0.30, 0.05, 1.70), (0.85, 0.05, 0.55), False),
        ("high side, looking down", (0.60, -0.80, 1.60), (0.80, 0.05, 0.60), False),
    ]
    for name, pos, tgt, portrait in C:
        rows.append(evaluate(name, pos, tgt, portrait, F))
    print("camera                              position (m)        lead median / 10%   seen <0.3 s  never  tracked  "
          "noise at hit: ray / y / z (mm)")
    for r in rows:
        print(f"{r['name']:34s} {str(r['pos']):20s} {r['lead_median']:5.2f} / {r['lead_p10']:4.2f} s      "
              f"{r['seen_late']:5.0%}     {r['never']:4.0%}   {r['tracked']:5.0%}    "
              f"{r['noise_mm']:5.1f} / {r['noise_y_mm']:4.1f} / {r['noise_z_mm']:4.1f}")
    out = ROOT / "logs" / "calib" / "camera_placement.json"
    out.write_text(json.dumps(rows, indent=1))
    print("\nsaved", out)


if __name__ == "__main__":
    main()
