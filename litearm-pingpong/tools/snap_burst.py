#!/usr/bin/env python3
"""Record raw D435i IR frame pairs through the RUNNING tracker (tools/d435_ball_tracker.py, command port 9871):
it saves snap_<time>_[LR].png in logs/camera/ for every request. For offline detector checks.

    python tools/snap_burst.py --seconds 15 --hz 10
"""

from __future__ import annotations

import argparse
import json
import socket
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--port", type=int, default=9871)
    a = ap.parse_args()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    input(f"press Enter, then for {a.seconds:.0f} s: drop the ball onto the paddle from 20-30 cm a few times, "
          "and once let it lie on the paddle for 2 s (keep your hand out of the way after letting go) ")
    t_end = time.time() + a.seconds
    n = 0
    while time.time() < t_end:
        s.sendto(json.dumps({"cmd": "snap"}).encode(), ("127.0.0.1", a.port))
        n += 1
        left = t_end - time.time()
        print(f"\r  recording ... {left:4.1f} s left ", end="", flush=True)
        time.sleep(1.0 / a.hz)
    print(f"\n{n} snap requests sent: frames in logs/camera/snap_*_[LR].png")


if __name__ == "__main__":
    main()
