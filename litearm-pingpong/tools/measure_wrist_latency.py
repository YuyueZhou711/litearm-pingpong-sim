#!/usr/bin/env python3
"""Measure the wrist camera's real latency against the D435i (whose latency is known, ~10 ms frame -> processed).

Both camera programs must run (tools/d435_ball_tracker.py --udp 127.0.0.1:9870, tools/wrist_ball_cam.py --udp
127.0.0.1:9873); NO controller (this listens on their UDP ports). Move the ball back and forth on the paddle (or
hold it and move it above the paddle) for the recording time, briskly, in both directions.

    python tools/measure_wrist_latency.py --seconds 15

Both streams carry exposure timestamps on the host clock: the D435i's is the hardware one (global time), the wrist
one is 'grab time - --latency-ms' as assumed by wrist_ball_cam.py. The ball's motion in both is cross-correlated:
the lag that lines them up is the ERROR of the wrist's assumed latency (positive: the wrist is even later).
"""

from __future__ import annotations

import argparse
import json
import socket
import time

import numpy as np


def listen(port: int):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", port))
    s.setblocking(False)
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=15.0)
    a = ap.parse_args()
    sd, sw = listen(9870), listen(9873)
    D, W = [], []
    t_end = time.time() + a.seconds
    print(f"recording {a.seconds:.0f} s: move the ball back and forth on the paddle now ...", flush=True)
    while time.time() < t_end:
        for s, out in ((sd, D), (sw, W)):
            try:
                while True:
                    m = json.loads(s.recv(65536))
                    if s is sd and "ball" in m:
                        out.append((m["t"], *m["ball"]))
                    elif s is sw and m.get("found"):
                        out.append((m["t"], *m["px"]))
            except BlockingIOError:
                pass
        time.sleep(0.003)
    print(f"D435i samples {len(D)}, wrist samples {len(W)}")
    if len(D) < 100 or len(W) < 60:
        raise SystemExit("not enough samples from both cameras (both must see the ball while it moves)")
    D, W = np.array(D), np.array(W)
    # dominant motion direction in each camera (PCA), signals normalised
    def main_axis(X):
        X = X - X.mean(0)
        u = np.linalg.svd(X, full_matrices=False)[2][0]
        x = X @ u
        return (x - x.mean()) / (x.std() + 1e-9)
    xd, xw = main_axis(D[:, 1:4]), main_axis(W[:, 1:3])
    t0, t1 = max(D[0, 0], W[0, 0]) + 0.3, min(D[-1, 0], W[-1, 0]) - 0.3
    tt = np.arange(t0, t1, 0.002)
    best = None
    for lag in np.arange(-0.15, 0.30, 0.002):  # wrist sample at time t shows what the D435i saw at t - lag
        yd = np.interp(tt - lag, D[:, 0], xd)
        yw = np.interp(tt, W[:, 0], xw)
        c = abs(np.corrcoef(yd, yw)[0, 1])
        if best is None or c > best[1]:
            best = (lag, c)
    lag, c = best
    print(f"best alignment: wrist timestamps are {1000 * lag:+.0f} ms off (correlation {c:.2f})")
    if c < 0.8:
        print("weak correlation: move the ball more (bigger, back-and-forth motions) and record again")
    else:
        print(f"-> run the wrist camera with --latency-ms {60 + 1000 * lag:.0f} (it assumes 60 now)")


if __name__ == "__main__":
    main()
