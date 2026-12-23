#!/usr/bin/env python3
"""Real balls through real/deploy_return.py: what came in, what the arm did, where the return went -- and which
incoming balls work best.

From a run's camera log (<run>_meas.csv: every D435i measurement) each ball is cut out and split at its closest
approach to the robot: before = the incoming flight, after = the return. Both are fitted with the flight model
(tools/record_throws.py). The incoming numbers (height at the hand plane x = 1.2 m, flight time T to the paddle, apex,
arrival, speed, steepness, through the hit zone?) are joined with what the arm did (<run>_balls.jsonl) and the return is
scored like training: where it crosses the player's plane x = 1.2 m against the player's position (the incoming ball's
hand point, at 0.55 m height), score = exp(-d^2 / (2 * 0.30^2)); > 0.5 = back to the player.

    python tools/analyze_rally.py                # the newest real run
    python tools/analyze_rally.py logs/return/return_real_run_<...>.csv [...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import record_throws as RT  # noqa: E402

X_PLAYER = 1.2
TARGET_Z = RT.R4.TARGET_Z
STD = RT.R4.TARGET_STD


def load_meas(run: Path):
    f = run.with_name(run.stem + "_meas.csv")
    M = np.genfromtxt(f, delimiter=",", names=True, dtype=None, encoding=None)
    if M.size == 0:
        return np.zeros(0), np.zeros((0, 3)), np.zeros(0, dtype=object)
    M = np.atleast_1d(M)
    t = np.array(M["t_meas"], float)
    P = np.stack([np.array(M[k], float) for k in ("x", "y", "z")], 1)
    # only what the deploy's filter accepted: the D435i pairs the ball with a wrong blob on the same image row in ~20 %
    # of the frames (depth = robot y off by 10-55 cm, two frames in a row) and the gate drops those
    ok = np.array(M["accepted"], int) == 1
    t, P, ph = t[ok], P[ok], np.array(M["phase"])[ok]
    order = np.argsort(t)
    return t[order], P[order], ph[order]


def segments(t, P, gap=0.25):
    cut = np.r_[0, np.where(np.diff(t) > gap)[0] + 1, len(t)]
    return [(t[a:b], P[a:b]) for a, b in zip(cut[:-1], cut[1:]) if b - a >= 10]


def analyse_ball(t, P):
    t, P = RT.trim_release(t, P)  # not the frames of the ball still in the hand
    k = int(np.argmin(P[:, 0]))  # closest approach: the hit (or where it left the view)
    tin, Pin = t[:k + 1], P[:k + 1]
    if len(tin) < 8 or Pin[0, 0] - Pin[-1, 0] < 0.2:
        return None
    p0, v0, rms, _ = RT.fit(tin, Pin)
    out = {"t0": float(t[0]), "n_in": int(len(tin)), "rms_mm": rms.round(1).tolist(),
           "speed0": float(np.linalg.norm(v0)), "angle0": float(np.degrees(np.arctan2(v0[2], np.hypot(v0[0], v0[1]))))}
    back, _ = RT.fly(p0, v0, -0.002, 600, x_stop=X_PLAYER + 0.002)
    hand = back[-1] if back[-1][0] >= X_PLAYER else None
    out["hand"] = None if hand is None else hand.round(3).tolist()
    t_hand = -0.002 * (len(back) - 1) if hand is not None else 0.0
    fwd, vf = RT.fly(p0, v0, 0.002, 800)
    c, _ = RT.paddle_ready()
    ka = np.where(fwd[:, 0] <= c[0])[0]
    out["apex"] = float(np.r_[back[:, 2], fwd[: (ka[0] + 1 if len(ka) else len(fwd)), 2]].max())
    out["plays"] = bool(any(RT.in_zone(p) for p in fwd[: (ka[0] + 40 if len(ka) else len(fwd))]))
    if len(ka):
        va = vf[ka[0]]
        # T: from x = 1.1 m (inside the camera's work volume: measured, not extrapolated) to the ready face's x
        path_x = np.r_[back[::-1, 0], fwd[1:, 0]]
        i11 = np.where(path_x <= 1.1)[0]
        t11 = (i11[0] - (len(back) - 1)) * 0.002 if len(i11) else 0.0
        if p0[0] < 1.08:  # first seen nearer than 1.1 m (the player stands close): start there, never before the throw
            t11 = 0.0
        out.update(arrival=fwd[ka[0]].round(3).tolist(), T=float(0.002 * ka[0] - t11), speed_in=float(np.linalg.norm(va)),
                   descent=float(np.degrees(np.arctan2(-va[2], np.hypot(va[0], va[1])))))
    # the return
    tout, Pout = t[k + 1:], P[k + 1:]
    out["returned_seen"] = bool(len(tout) >= 6 and Pout[-1, 0] - P[k, 0] > 0.15)
    if out["returned_seen"]:
        p1, v1, _, _ = RT.fit(tout, Pout)
        f1, w1 = RT.fly(p1, v1, 0.002, 1000)
        kx = np.where(f1[:, 0] >= X_PLAYER)[0]
        out["v_out"] = v1.round(2).tolist()
        if len(kx) and f1[kx[0], 2] > 0.0:
            cross = f1[kx[0]]
            tgt = np.array([X_PLAYER, hand[1] if hand is not None else 0.05, TARGET_Z])
            d2 = (cross[1] - tgt[1]) ** 2 + (cross[2] - tgt[2]) ** 2
            out.update(cross=cross.round(3).tolist(), score=float(np.exp(-d2 / (2 * STD ** 2))))
        else:
            out.update(cross=None, score=0.0)  # fell short of the player
    else:
        out["score"] = 0.0
    return out


def join(run: Path, balls):
    f = run.with_name(run.stem + "_balls.jsonl")
    acts = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    for b in balls:
        best = None
        for a in acts:  # the deploy's ball whose policy started during this flight
            if a.get("t_start") is not None and b["t0"] - 0.2 <= a["t_start"] <= b["t0"] + 2.0:
                best = a
                break
        b["arm"] = best
    return balls


def table(balls):
    print(f"{'#':>2} {'hand z/y':>11} {'T':>5} {'apex':>5} {'arrive y/z':>11} {'v_in':>4} {'down':>4} {'zone':>4} | "
          f"{'arm result':22s} | {'return crosses x=1.2 at y/z':26s} score")
    for i, b in enumerate(balls, 1):
        h = b.get("hand")
        ar = b.get("arrival")
        arm = b.get("arm") or {}
        cr = b.get("cross")
        print(f"{i:2d} {('%.2f/%+.2f' % (h[2], h[1])) if h else '    -     ':>11} {b.get('T', float('nan')):5.2f} {b['apex']:5.2f} "
              f"{('%+.2f/%.2f' % (ar[1], ar[2])) if ar else '     -     ':>11} {b.get('speed_in', float('nan')):4.1f} "
              f"{b.get('descent', float('nan')):4.0f} {'yes' if b['plays'] else 'no':>4} | {str(arm.get('result', '?'))[:22]:22s} | "
              f"{(('%+.2f / %.2f' % (cr[1], cr[2])) if cr else ('not seen coming back' if not b['returned_seen'] else 'fell short')):26s} "
              f"{b['score']:.2f}")


def advice(balls):
    B = [b for b in balls if "T" in b]
    if len(B) < 4:
        return
    sc = np.array([b["score"] for b in B])
    print(f"\n{len(B)} balls: returned to the player (score > 0.5) {np.mean(sc > 0.5):.0%}, mean score {sc.mean():.2f}")
    for name, key, edges in (("flight time T from x = 1.1 m (s)", "T", (0.0, 0.3, 0.4, 0.5, 0.65, 2.0)),
                             ("height at the hand (m)", "hand_z", (0.0, 0.4, 0.55, 0.7, 2.0)),
                             ("arrival sideways off the paddle (m)", "off_y", (0.0, 0.06, 0.12, 0.2, 1.0)),
                             ("arrival height (m)", "arr_z", (0.0, 0.28, 0.34, 0.40, 2.0))):
        print(f"  by {name}:")
        for lo, hi in zip(edges[:-1], edges[1:]):
            S = []
            for b in B:
                v = {"T": b["T"], "hand_z": b["hand"][2] if b.get("hand") else None,
                     "off_y": abs(b["arrival"][1] - 0.10) if b.get("arrival") else None,
                     "arr_z": b["arrival"][2] if b.get("arrival") else None}[key]
                if v is not None and lo <= v < hi:
                    S.append(b["score"])
            if S:
                print(f"    {lo:4.2f}-{hi:4.2f}: {len(S):2d} balls, returned {np.mean(np.array(S) > 0.5):4.0%}, mean score {np.mean(S):.2f}")


def main() -> None:
    runs = [Path(x) for x in sys.argv[1:]] or [sorted((ROOT / "logs" / "return").glob("return_real_run_*_meas.csv"))[-1]]
    runs = [r if r.suffix == ".csv" and not r.stem.endswith("_meas") else r.with_name(r.stem.replace("_meas", "") + ".csv")
            for r in runs]
    allb = []
    for run in runs:
        t, P, _ = load_meas(run)
        balls = [b for b in (analyse_ball(*s) for s in segments(t, P)) if b]
        balls = join(run, balls)
        print(f"== {run.name}: {len(balls)} balls")
        table(balls)
        allb += balls
        (run.with_name(run.stem + "_analysis.json")).write_text(json.dumps(balls, indent=1))
    advice(allb)


if __name__ == "__main__":
    main()
