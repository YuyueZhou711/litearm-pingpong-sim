#!/usr/bin/env python3
"""Is the arm's motion smooth? Report on a motor-loop log written by real/carry_ball.py (logs/carry/*_servo.npz).

    python tools/servo_report.py logs/carry/carry_real_YYYYmmdd_HHMMSS_servo.npz

Per phase (move to the start pose / calibration / carry) it shows
  - the timing of the 200 Hz motor loop and of the 50 Hz commands (late / bunched steps make the motion jerky),
  - per joint: how smooth the SENT target is and how smooth the MEASURED joint is (jerk), how far the joint lags
    behind, and how often it STICKS (target moving, joint not) -- friction stick-slip moves a joint in steps even
    when the target is perfectly smooth,
and writes a plot (same name, .png) of sent vs measured for each joint in a 3 s window of each phase.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def pct(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    z = np.load(a.log, allow_pickle=True)
    L, C = z["loop"], z["cmd"]
    marks = [(str(k), float(v)) for k, v in z["marks"]]
    if len(L) < 50:
        raise SystemExit("log too short")
    t, sent, q = L[:, 0], L[:, 1:7], L[:, 7:13]
    names = [k for k, _ in marks if k != "end"]
    bounds = [v for _, v in marks] + [t[-1] + 1]
    phases = []
    for i, k in enumerate(names):
        m = (t >= bounds[i]) & (t < bounds[i + 1])
        if m.sum() > 50:
            phases.append((k, m))
    print(f"{a.log.name}: {len(t)} loop steps over {t[-1] - t[0]:.1f} s, {len(C)} commands")
    for name, m in phases:
        tt, s, qq = t[m], sent[m], q[m]
        dt = np.diff(tt)
        print(f"\n=== {name}: {tt[-1] - tt[0]:.1f} s")
        print(f"  motor loop: period p50 {1000 * pct(dt, 50):.1f} ms, p99 {1000 * pct(dt, 99):.1f} ms, max {1000 * dt.max():.1f} ms;"
              f" {int((dt > 0.010).sum())} gaps > 10 ms ({100 * (dt > 0.010).mean():.1f} %)")
        if len(C):
            cm = (C[:, 0] >= tt[0]) & (C[:, 0] <= tt[-1])
            cd = np.diff(C[cm, 0])
            if len(cd) > 5:
                print(f"  commands  : period p50 {1000 * pct(cd, 50):.1f} ms, p99 {1000 * pct(cd, 99):.1f} ms, "
                      f"max {1000 * cd.max():.1f} ms")
        h = np.median(dt)
        vs, vq = np.diff(s, axis=0) / h, np.diff(qq, axis=0) / h
        js = np.diff(vs, 2, axis=0) / h ** 2
        qs = np.apply_along_axis(lambda c: np.convolve(c, np.ones(5) / 5, mode="same"), 0, qq)
        jq = np.diff(np.diff(qs, axis=0) / h, 2, axis=0)[4:-4] / h ** 2  # 5-sample smoothing: encoder steps
        print(f"  {'joint':5s} {'moves deg':>9s} {'sent jerk':>10s} {'meas jerk':>10s} {'lag deg p95':>11s} {'sticks %':>8s} "
              f"{'steps/s':>7s} {'wobble deg':>10s}")
        # stick-slip amplitude: the tracking error minus its slow (0.4 s) trend -- the error builds up while a joint
        # sticks and collapses when it slips (the encoder reads in 0.022 deg steps: ~0.01 deg is the floor)
        kw = max(3, int(0.4 / h))
        err = s - qq
        err_slow = np.apply_along_axis(lambda c: np.convolve(c, np.ones(kw) / kw, mode="same"), 0, err)
        wob = np.degrees(np.std((err - err_slow)[kw:-kw], axis=0)) if len(err) > 3 * kw else np.zeros(6)
        for j in range(6):
            rng = np.degrees(np.ptp(s[:, j]))
            moving = np.abs(vs[:, j]) > 0.02  # target moving faster than ~1 deg/s
            # stick: target moving, joint (smoothed over 3 steps) not
            vq_s = np.convolve(vq[:, j], np.ones(3) / 3, mode="same")
            stick = moving & (np.abs(vq_s) < 0.2 * np.abs(vs[:, j]))
            # steps: separate bursts of joint motion while the target moves steadily
            burst = (np.abs(vq_s) > 2.0 * np.abs(vs[:, j])) & moving
            n_steps = int(np.sum(np.diff(burst.astype(int)) == 1))
            dur_moving = moving.sum() * h
            lag = np.degrees(np.abs(s[:, j] - qq[:, j]))
            print(f"  j{j + 1:<4d} {rng:9.1f} {np.sqrt(np.mean(js[:, j] ** 2)):10.0f} {np.sqrt(np.mean(jq[:, j] ** 2)):10.0f} "
                  f"{pct(lag, 95):11.2f} {(100 * stick.sum() / max(moving.sum(), 1)):8.0f} "
                  f"{(n_steps / dur_moving if dur_moving > 0.5 else 0):7.1f} {wob[j]:10.3f}")
    print("\nsent jerk >> meas jerk: the target is rough (software); meas jerk >> sent jerk with sticks % / steps/s high:"
          "\nthe joint sticks and jumps (friction) although the target is smooth; loop gaps > 10 ms: timing (CAN / CPU).")
    if a.no_plot:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not available: no plot)")
        return
    fig, ax = plt.subplots(6, len(phases), figsize=(5 * len(phases), 12), squeeze=False)
    for c, (name, m) in enumerate(phases):
        tt, s, qq = t[m], sent[m], q[m]
        # the 3 s window with the most target motion
        k = int(3.0 / np.median(np.diff(tt)))
        act = np.abs(np.diff(s, axis=0)).sum(1)
        i0 = int(np.argmax(np.convolve(act, np.ones(k), mode="valid"))) if len(act) > k else 0
        w = slice(i0, i0 + k)
        for j in range(6):
            ax[j, c].plot(tt[w] - tt[w][0], np.degrees(s[w, j]), lw=1, label="sent")
            ax[j, c].plot(tt[w] - tt[w][0], np.degrees(qq[w, j]), lw=1, label="measured")
            ax[j, c].set_ylabel(f"j{j + 1} deg")
        ax[0, c].set_title(name)
        ax[0, c].legend(fontsize=7)
        ax[-1, c].set_xlabel("s")
    fig.tight_layout()
    out = a.log.with_suffix(".png")
    fig.savefig(out, dpi=90)
    print(f"plot: {out}")


if __name__ == "__main__":
    main()
