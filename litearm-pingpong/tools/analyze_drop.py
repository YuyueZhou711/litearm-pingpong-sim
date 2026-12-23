#!/usr/bin/env python3
"""Offline analysis of a recorded drop test (tools/d435_ball_tracker.py -> logs/camera/track_*.csv).

Ground truth for the velocity: every flight segment between two table contacts is a ballistic parabola, so a
least-squares fit p(t) = p0 + v0 (t - tc) + g (t - tc)^2 / 2 (g = 9.81 m/s^2 down) gives the true velocity at every
instant; its residual is the camera's measurement noise.

    python tools/analyze_drop.py logs/camera/track_YYYYmmdd_HHMMSS.csv [--plot out.png]

Reports per flight: measurement noise, fitted free acceleration (checks the IMU 'up' direction and the stereo scale:
should be ~9.81 m/s^2 straight down), EKF velocity error against the parabola, restitution at every bounce, and how
well the EKF state 100 / 200 ms before touchdown predicts the landing point.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

G = np.array([0.0, 0.0, -9.81])


def load(path: Path):
    rows = list(csv.DictReader(open(path)))
    f = lambda k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])  # noqa: E731
    d = {k: f(k) for k in ("t_frame", "t_host", "mx", "my", "mz", "ex", "ey", "ez", "evx", "evy", "evz")}
    d["found"] = np.array([r["found"] == "1" for r in rows])
    tz = [float(r["table_z"]) for r in rows if r["table_z"] not in ("", None)]
    d["table_z"] = tz[-1] if tz else None
    return d


def fit_parabola(t, P, free_acc: bool = False):
    """LSQ fit of p0, v0 (and the acceleration when free_acc) around tc = mean(t)."""
    tc = t.mean()
    s = t - tc
    if free_acc:
        A = np.c_[np.ones_like(s), s, 0.5 * s * s]
        coef = np.linalg.lstsq(A, P, rcond=None)[0]
        p0, v0, acc = coef
    else:
        A = np.c_[np.ones_like(s), s]
        coef = np.linalg.lstsq(A, P - 0.5 * np.outer(s * s, G), rcond=None)[0]
        p0, v0 = coef
        acc = G
    pred = p0 + np.outer(s, v0) + 0.5 * np.outer(s * s, acc)
    return {"tc": tc, "p0": p0, "v0": v0, "acc": acc, "res": P - pred}


def at(fit, t):
    """Position and velocity of the fitted parabola at time(s) t: (3,) for a scalar, (n, 3) for an array."""
    s = np.asarray(t, dtype=float) - fit["tc"]
    if s.ndim == 0:
        return fit["p0"] + fit["v0"] * s + 0.5 * fit["acc"] * s * s, fit["v0"] + fit["acc"] * s
    p = fit["p0"] + np.outer(s, fit["v0"]) + 0.5 * np.outer(s * s, fit["acc"])
    return p, fit["v0"] + np.outer(s, fit["acc"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--ball-radius", type=float, default=0.020)
    ap.add_argument("--contact-cm", type=float, default=1.2, help="ball bottom closer than this to the table = contact")
    ap.add_argument("--min-frames", type=int, default=8)
    ap.add_argument("--plot", type=Path, default=None)
    a = ap.parse_args()

    d = load(a.csv)
    if d["table_z"] is None:
        raise SystemExit("no table height in the recording: let the ball rest on the table for 0.3 s (or press t) first")
    t, ok = d["t_frame"], d["found"]
    M = np.c_[d["mx"], d["my"], d["mz"]]
    E = np.c_[d["ex"], d["ey"], d["ez"]]
    EV = np.c_[d["evx"], d["evy"], d["evz"]]
    h = M[:, 2] - a.ball_radius - d["table_z"]
    print(f"{a.csv.name}: {len(t)} frames over {t[-1] - t[0]:.2f} s, ball found in {100 * ok.mean():.1f}%, "
          f"table z = {d['table_z']:.3f} m, camera latency median {1000 * np.nanmedian(d['t_host'] - t):.1f} ms")

    # flight segments: consecutive detections with the ball clearly above the table
    air = ok & (h > a.contact_cm / 100.0)
    segs, start = [], None
    for i in range(len(t)):
        if air[i] and start is None:
            start = i
        if start is not None and (not air[i] or i == len(t) - 1 or (i > start and t[i] - t[i - 1] > 0.05)):
            end = i if air[i] and i == len(t) - 1 else i - 1
            if end - start + 1 >= a.min_frames:
                segs.append((start, end))
            start = i if air[i] and i > 0 and t[i] - t[i - 1] > 0.05 else None
    if not segs:
        raise SystemExit("no flight segment found (is the ball visible while it falls? enough frames?)")

    fits = []
    print(f"\n{'seg':>3} {'t0':>6} {'dur ms':>6} {'n':>4} {'apex cm':>7} {'noise mm':>8} {'|a| fit':>7} "
          f"{'tilt deg':>8} {'EKF v err m/s':>13}")
    for k, (i0, i1) in enumerate(segs):
        idx = np.arange(i0, i1 + 1)
        idx = idx[ok[idx]]
        fit = fit_parabola(t[idx], M[idx])
        free = fit_parabola(t[idx], M[idx], free_acc=True) if len(idx) >= 12 else None
        _, vref = at(fit, t[idx])
        # skip the first 3 frames after a contact: the EKF has to see the rebound first
        sel = idx[3:] if len(idx) > 6 else idx
        _, vref_s = at(fit, t[sel])
        verr = np.linalg.norm(EV[sel] - vref_s, axis=1)
        noise = np.sqrt(np.mean(fit["res"] ** 2, axis=0)) * 1000
        apex = (max(at(fit, tt)[0][2] for tt in np.linspace(t[idx[0]], t[idx[-1]], 200)) - a.ball_radius - d["table_z"]) * 100
        acc_s, tilt_s = "", ""
        if free is not None:
            acc = free["acc"]
            acc_s = f"{np.linalg.norm(acc):7.2f}"
            tilt_s = f"{np.degrees(np.arccos(np.clip(-acc[2] / np.linalg.norm(acc), -1, 1))):8.1f}"
        fits.append((idx, fit))
        print(f"{k:3d} {t[idx[0]]:6.2f} {1000 * (t[idx[-1]] - t[idx[0]]):6.0f} {len(idx):4d} {apex:7.1f} "
              f"{np.linalg.norm(noise):8.2f} {acc_s:>7} {tilt_s:>8} {np.sqrt(np.mean(verr ** 2)):8.3f} (p95 {np.percentile(verr, 95):.3f})")

    # bounces: the end of one segment and the start of the next one meet at the table
    print("\nbounces (from the parabola fits):")
    for k in range(len(fits) - 1):
        (ia, fa), (ib, fb) = fits[k], fits[k + 1]
        if t[ib[0]] - t[ia[-1]] > 0.15:
            continue
        # contact time: where the falling parabola reaches the table
        zc = d["table_z"] + a.ball_radius
        tt = np.linspace(t[ia[-1]], t[ib[0]], 200)
        z1 = np.array([at(fa, x)[0][2] for x in tt])
        tcont = tt[np.argmin(np.abs(z1 - zc))]
        _, v_in = at(fa, tcont)
        _, v_out = at(fb, tcont)
        if v_in[2] < -0.2:
            print(f"  t = {tcont:.3f} s: in {v_in[2]:+.2f} m/s -> out {v_out[2]:+.2f} m/s, restitution e = {v_out[2] / -v_in[2]:.2f}, "
                  f"horizontal speed {np.linalg.norm(v_in[:2]):.2f} -> {np.linalg.norm(v_out[:2]):.2f} m/s")

    # landing prediction from the EKF state 100 / 200 ms before touchdown (ballistic, no drag)
    print("\nlanding point predicted by the EKF state before touchdown (vs. the parabola fit):")
    zc = d["table_z"] + a.ball_radius
    for idx, fit in fits:
        tt = np.linspace(t[idx[0]], t[idx[-1]] + 0.1, 400)
        z = np.array([at(fit, x)[0][2] for x in tt])
        down = np.nonzero((z[:-1] > zc) & (z[1:] <= zc))[0]
        if not len(down):
            continue
        t_land = tt[down[0]]
        p_land, _ = at(fit, t_land)
        for lead in (0.1, 0.2):
            j = np.nonzero((t >= t_land - lead - 0.006) & (t <= t_land - lead + 0.006) & ~np.isnan(EV[:, 0]))[0]
            j = j[(j >= idx[0]) & (j <= idx[-1])]  # the EKF state must belong to THIS flight (after the last bounce)
            if not len(j):
                continue
            j = j[0]
            p, v = E[j], EV[j]
            # time to reach zc: z + vz s - g s^2/2 = zc
            disc = v[2] ** 2 + 2 * 9.81 * (p[2] - zc)
            if disc < 0:
                continue
            s = (v[2] + np.sqrt(disc)) / 9.81
            p_hat = p + v * s + 0.5 * G * s * s
            print(f"  touchdown t={t_land:.3f}: {int(lead * 1000)} ms ahead -> landing point error "
                  f"{100 * np.linalg.norm(p_hat[:2] - p_land[:2]):.1f} cm, time error {1000 * (t[j] + s - t_land):+.0f} ms")

    if a.plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
        ax[0].plot(t[ok], 100 * h[ok], ".", ms=3, color="#9e9e9e", label="stereo measurement")
        ax[0].plot(t, 100 * (E[:, 2] - a.ball_radius - d["table_z"]), "-", color="#1565c0", lw=1, label="EKF")
        for idx, fit in fits:
            tt = np.linspace(t[idx[0]], t[idx[-1]], 100)
            ax[0].plot(tt, [100 * (at(fit, x)[0][2] - a.ball_radius - d["table_z"]) for x in tt], "k-", lw=1)
            ax[1].plot(tt, [at(fit, x)[1][2] for x in tt], "k-", lw=1.5)
        ax[0].plot([], [], "k-", label="parabola fit (truth)")
        ax[0].set_ylabel("ball height above the table [cm]")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        ax[1].plot(t, EV[:, 2], "-", color="#1565c0", lw=1, label="EKF vz")
        ax[1].plot([], [], "k-", lw=1.5, label="parabola fit vz (truth)")
        ax[1].set_ylabel("vz [m/s]")
        ax[1].set_xlabel("time [s]")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        fig.suptitle(f"Drop test {a.csv.name}")
        a.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.plot, dpi=130)
        print(f"\nsaved {a.plot}")


if __name__ == "__main__":
    main()
