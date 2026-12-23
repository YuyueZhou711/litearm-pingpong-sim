#!/usr/bin/env python3
"""Where the ball really hits the paddle and how the real face is tilted, from a real bounce run's logs
(logs/bounce/bounce_real_run_<time>.csv + _meas.csv: joint angles + every camera measurement).

  impact point : the measured ball at the bottom of each bounce, in the MODEL paddle frame (FK of q + d): how far
                 from the model's face centre the hits land (x = away from the base, y = left at the home pose)
  height       : the lowest measured ball centre above the model face per bounce (34 mm on 2026-12-06 with the old
                 TCP base, 25 mm with the new one before the leveling fix): a real change of the paddle height vs the
                 model shows up here
  real normal  : the impulse of a (nearly frictionless) impact is along the face normal, so the ball's velocity
                 change across the impact (v_out - v_in, fitted with gravity on ~70 ms of frames on each side) points
                 along the REAL face normal. Its angle to the model normal = how the real face is tilted against
                 what the arm believes (a TCP base printed / mounted differently, a joint zero off, a wrong leveling).
                 ONLY A HINT: paddle motion and friction bias it by degrees, and robot y is the D435i's depth axis
                 (2026-12-07 it got the sideways tilt wrong). The true tilt: the ball-roll test (goto_pose --level-check).

    python3 tools/bounce_impacts.py [run ...]       # default: the newest real run; e.g. bounce_real_run_20261206_225359
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402

CHAIN = UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK)
G = np.array([0.0, 0.0, -9.59])  # effective gravity of a table-tennis ball (docs/en/01_hardware.md, section 6)


def load(run: str):
    L = np.genfromtxt(ROOT / "logs" / "bounce" / f"{run}.csv", delimiter=",", names=True)
    M = np.genfromtxt(ROOT / "logs" / "bounce" / f"{run}_meas.csv", delimiter=",", names=True, dtype=None, encoding=None)
    t = L["t"]
    q = np.stack([L[f"q{i}"] for i in range(1, 7)], 1)
    tm = np.array(M["t_meas"], float)
    xyz = np.stack([np.array([float(v) if str(v) not in ("", "nan") else np.nan for v in M[k]]) for k in ("x", "y", "z")], 1)
    ok = np.isfinite(xyz).all(1) & (tm >= t[0]) & (tm <= t[-1]) & np.array(["stereo" in str(w) for w in M["what"]])
    order = np.argsort(tm[ok])
    return t, q, tm[ok][order], xyz[ok][order]


def fit_v(ts, ps, t0):
    """p(t) = p0 + v (t - t0) + G (t - t0)^2 / 2, least squares -> v."""
    dt = ts - t0
    A = np.stack([np.ones_like(dt), dt], 1)
    y = ps - 0.5 * G[None] * dt[:, None] ** 2
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return sol[1]


def analyse(run: str):
    t, q, tm, xyz = load(run)
    qi = np.stack([np.interp(tm, t, q[:, j]) for j in range(6)], 1)
    Ts = [CHAIN.fk(x) for x in qi]
    rel = np.array([[(p - T[:3, 3]) @ T[:3, 0], (p - T[:3, 3]) @ T[:3, 1], (p - T[:3, 3]) @ T[:3, 2]] for p, T in zip(xyz, Ts)])
    h = rel[:, 2]
    imp = []
    for k in range(2, len(h) - 2):
        if h[k] < 0.045 and h[k] <= h[k - 1] and h[k] <= h[k + 1] and h[k - 2] > h[k] and h[k + 2] > h[k] \
                and (not imp or tm[k] - tm[imp[-1]] > 0.15):
            imp.append(k)
    pts, tilt = [], []
    for k in imp:
        pts.append([rel[k, 0], rel[k, 1], h[k]])
        bef = (tm > tm[k] - 0.08) & (tm < tm[k] - 0.012)
        aft = (tm > tm[k] + 0.012) & (tm < tm[k] + 0.08)
        if bef.sum() < 4 or aft.sum() < 4:
            continue
        dv = fit_v(tm[aft], xyz[aft], tm[k]) - fit_v(tm[bef], xyz[bef], tm[k])
        if dv[2] < 1.0:  # not a clean upward impulse
            continue
        n_real = dv / np.linalg.norm(dv)
        T = Ts[k]
        # tilt of the real normal against the model normal, in the model paddle frame (x / y components, deg)
        tilt.append([np.degrees(np.arctan2(n_real @ T[:3, 0], n_real @ T[:3, 2])),
                     np.degrees(np.arctan2(n_real @ T[:3, 1], n_real @ T[:3, 2]))])
    return np.array(pts), np.array(tilt)


def main() -> None:
    runs = sys.argv[1:] or [sorted((ROOT / "logs" / "bounce").glob("bounce_real_run_*_meas.csv"))[-1].name[:-9]]
    for run in runs:
        P, A = analyse(run)
        if len(P) == 0:
            print(run, "no impacts")
            continue
        d = 100 * np.hypot(P[:, 0], P[:, 1])
        print(f"{run}: {len(P)} impacts; hit point vs the model's face centre (cm): forward {100 * np.median(P[:, 0]):+.1f}, "
              f"left {100 * np.median(P[:, 1]):+.1f}; distance median {np.median(d):.1f}, > 5 cm {np.mean(d > 5):.0%}; "
              f"lowest ball centre above the model face {1000 * np.median(P[:, 2]):.0f} mm (34 mm when all was right)")
        if len(A) >= 10:
            se = A.std(0) / np.sqrt(len(A))
            print(f"    real face normal vs the model's ({len(A)} impacts): tilted toward forward {np.median(A[:, 0]):+.2f} deg "
                  f"(+-{se[0]:.2f}), toward left {np.median(A[:, 1]):+.2f} deg (+-{se[1]:.2f})")


if __name__ == "__main__":
    main()
