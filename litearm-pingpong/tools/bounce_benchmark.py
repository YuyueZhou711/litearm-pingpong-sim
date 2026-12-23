#!/usr/bin/env python3
"""Robustness benchmark of bounce policies in MuJoCo, through the real-robot code path (real/deploy_bounce.py):
a fixed set of conditions (latency, restitution, friction, camera errors, launch from rest), several balls each,
run in parallel processes. Prints one table row per condition and policy: share of balls bounced for the whole
time, mean time, hits per ball.

    python tools/bounce_benchmark.py deploy/policies/bounce_v7_it2999.npz [more.npz]
"""

from __future__ import annotations

import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# the OLD tracker's errors (7 % stereo scale, learned back with the ball on the paddle): only in --cams tracker
REAL_CAM = "--cams tracker --sim-stereo-scale 0.93 --sim-ray-noise-mm 13"
CONDITIONS = [
    ("drop, nominal", "--start drop"),
    ("launch from rest (relay)", "--mode relay --start launch"),
    ("camera latency 40 ms", "--start drop --sim-latency-ms 40"),
    ("camera latency 60 ms", "--start drop --sim-latency-ms 60"),
    ("cmd 25 ms + friction 0.6 + zero 5 deg", "--start drop --sim-cmd-delay-ms 25 --sim-joint-friction 0.6 --sim-zero-error-deg 5"),
    ("restitution 0.89", "--start drop --sim-ball-damping 25"),
    ("restitution 0.75", "--start drop --sim-ball-damping 140"),
    ("restitution 0.68", "--start drop --sim-ball-damping 200"),
    ("camera at 45 fps", "--start drop --sim-drop 0.5"),
    ("real camera errors, relay mix", f"--mode relay --start mix {REAL_CAM}"),
    ("real camera + 40 ms, relay launch", f"--mode relay --start launch {REAL_CAM} --sim-latency-ms 40"),
]


# tools/ball_stream.py setup (--cams calib): D435i level from the side, measured stereo errors, the ball's real
# free-fall acceleration. The true level is unknown, so tilt conditions sweep the base-frame gravity tilt (deg toward
# +x / +y) and the joint 4 leveling offset error (deg). Measured: +0.7 deg along x (ball), -1.8 deg along y (D435i IMU).
NEW_CAM = ("--cams calib --sim-cam-pos 0.466 -0.565 0.488 --sim-stereo-scale 0.983 --sim-ray-noise-mm 14 "
           "--sim-ball-geff 9.59")
TILT_CONDITIONS = [
    ("level, no tilt", f"--start drop {NEW_CAM}"),
    ("measured tilt (+0.7, -1.8)", f"--start drop {NEW_CAM} --sim-gravity-tilt-deg 0.7 -1.8"),
    ("tilt (+2, -2)", f"--start drop {NEW_CAM} --sim-gravity-tilt-deg 2 -2"),
    ("tilt (+2, -2) + leveling +1.5", f"--start drop {NEW_CAM} --sim-gravity-tilt-deg 2 -2 --sim-level-error-deg 1.5"),
    ("tilt (+2, -2) + leveling -1.5", f"--start drop {NEW_CAM} --sim-gravity-tilt-deg 2 -2 --sim-level-error-deg -1.5"),
    ("tilt (-3, 0)", f"--start drop {NEW_CAM} --sim-gravity-tilt-deg -3 0"),
    ("tilt (0, +3)", f"--start drop {NEW_CAM} --sim-gravity-tilt-deg 0 3"),
    ("leveling +3", f"--start drop {NEW_CAM} --sim-level-error-deg 3"),
    ("measured tilt + 40 ms + 45 fps", f"--start drop {NEW_CAM} --sim-gravity-tilt-deg 0.7 -1.8 --sim-latency-ms 40 --sim-drop 0.5"),
    ("measured tilt + cmd 25 ms + friction + zero 5", f"--start drop {NEW_CAM} --sim-gravity-tilt-deg 0.7 -1.8 "
     "--sim-cmd-delay-ms 25 --sim-joint-friction 0.6 --sim-zero-error-deg 5"),
]


def run(policy: str, name: str, args: str, balls: int, seconds: float, seed: int) -> tuple:
    relay = "--mode relay" in args
    n = max(2, balls // 2) if relay else balls
    cmd = [sys.executable, str(ROOT / "real" / "deploy_bounce.py"), "--backend", "mujoco", "--policy", policy, "--yes",
           "--episodes", str(n), "--max-s", str(2 * seconds if relay else seconds), "--seed", str(seed), *args.split()]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout
    if relay:
        m = re.search(r"relay: (\d+) catches, (\d+) launches, (\d+) hits, ([\d.]+) s bouncing", out)
        ends = re.findall(r"bounce over after [\d.]+ s, \d+ hits: (.+)", out)
        if not m:
            return name, "ERROR", out[-400:]
        launches, hits, bs = int(m.group(2)), int(m.group(3)), float(m.group(4))
        fails = len(ends)
        return name, f"{launches - fails}/{launches} launches bounced to the end", f"{hits / max(n, 1):.0f} hits/ball, {bs / max(n, 1):.1f} s/ball"
    m = re.search(r"(\d+) balls: (\d+)% lasted [\d.]+ s, mean ([\d.]+) s, ([\d.]+) hits per ball", out)
    if not m:
        return name, "ERROR", out[-400:]
    return name, f"{m.group(2)}% of {m.group(1)} balls", f"mean {m.group(3)} s, {m.group(4)} hits/ball"


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+")
    ap.add_argument("--balls", type=int, default=8, help="balls per condition (relay: half)")
    ap.add_argument("--only", default="", help="comma-separated words: run only the conditions containing one")
    ap.add_argument("--repeats", type=int, default=1, help="independent runs (seeds) per condition, summed")
    ap.add_argument("--set", choices=["default", "tilt"], default="default",
                    help="tilt: the 2026-12-06 camera setup with an unknown true level (gravity tilt, leveling error)")
    ap.add_argument("--extra", default="", help="arguments appended to every condition, e.g. the camera layout: "
                    "--extra=\"--sim-cam-pos 0.466 -0.565 0.488 --sim-stereo-scale 0.983 --sim-ray-noise-mm 14\"")
    a = ap.parse_args()
    pols, balls, seconds = a.policies, a.balls, 10.0
    conds = [(n, f"{x} {a.extra}".strip()) for n, x in (TILT_CONDITIONS if a.set == "tilt" else CONDITIONS) if not a.only or any(w.strip() in n for w in a.only.split(","))]
    jobs = [(p, n, x, balls, seconds, 11 + i + 100 * r) for p in pols for i, (n, x) in enumerate(conds)
            for r in range(a.repeats)]
    with ThreadPoolExecutor(max_workers=14) as ex:
        res = list(ex.map(lambda j: (j[0], *run(*j)), jobs))
    for p in pols:
        print(f"\n=== {Path(p).stem}")
        for pol, name, r1, r2 in res:
            if pol == p:
                print(f"  {name:40s} {r1:38s} {r2}")


if __name__ == "__main__":
    main()
