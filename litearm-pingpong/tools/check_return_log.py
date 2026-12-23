#!/usr/bin/env python3
"""Check a rally log (real/deploy_return.py) for joints driven to the edge of their window.

When the policy runs on states it never saw in training (a wrong ball estimate, a ball behind the paddle, a stroke
started late) its raw actions grow far beyond [-1, 1] and the joint targets pile up at the window limits, several
joints at once. In shadow mode the arm does not move but the targets are still logged, so run this after every
shadow session, before letting the arm move.

    python tools/check_return_log.py                 # newest logs/return/return_*.csv
    python tools/check_return_log.py logs/return/return_real_shadow_<time>.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import spec  # noqa: E402

EDGE_DEG = 1.5  # a joint this close to its window limit counts as "at the edge"
# normal strokes of the shipped policy (MuJoCo, 40 lobs): never two joints at the edge at once, one joint at most
# 0.24 s there (J5 while swinging), |raw| at most 2.3. The failure: J2 / J3 / J4 / J6 pinned together, raw up to 12.
MAX_JOINTS_AT_EDGE = 1
MAX_EDGE_S = 0.4
RAW_MAX = 3.0


def newest_log() -> Path:
    logs = [p for p in (ROOT / "logs" / "return").glob("return_*.csv") if not p.stem.endswith("_meas")]
    if not logs:
        raise SystemExit("no logs/return/return_*.csv yet: run real/deploy_return.py first")
    return max(logs, key=lambda p: p.stat().st_mtime)


def at_edge(x: np.ndarray, lim: np.ndarray) -> np.ndarray:
    return (x < lim[:, 0] + EDGE_DEG) | (x > lim[:, 1] - EDGE_DEG)


def longest_run(mask: np.ndarray, t: np.ndarray) -> float:
    """Longest stretch of consecutive True steps, in seconds (a gap > 0.2 s starts a new stroke)."""
    best, start = 0.0, None
    for i, m in enumerate(mask):
        if m and start is not None and t[i] - t[i - 1] > 0.2:
            start = i
        if m and start is None:
            start = i
        if not m:
            start = None
        if start is not None:
            best = max(best, t[i] - t[start] + 0.02)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", type=Path, default=None)
    ap.add_argument("--spec", choices=["v4", "v0"], default="v4", help="joint window of the policy (v4: RETURN_V4)")
    a = ap.parse_args()
    f = a.log or newest_log()
    rows = list(csv.DictReader(open(f)))
    if not rows:
        raise SystemExit(f"{f}: no policy steps logged (no ball was played)")
    col = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    t = col("t")
    q = np.degrees(np.stack([col(f"q{i}") for i in range(1, 7)], 1))
    tgt = np.degrees(np.stack([col(f"target{i}") for i in range(1, 7)], 1))
    raw = np.stack([col(f"raw{i}") for i in range(1, 7)], 1)
    shadow = bool(col("shadow").max() > 0)
    lim = np.degrees((spec.RETURN_V4 if a.spec == "v4" else spec.RETURN).JOINT_LIMITS)
    strokes = 1 + int(np.sum(np.diff(t) > 0.2))

    print(f"{f.name}: {strokes} strokes, {len(t)} policy steps{' (shadow: the arm did not move)' if shadow else ''}")
    print("joint   window (deg)       target min .. max   at the edge   measured min .. max")
    for j in range(6):
        lo, hi = lim[j]
        print(f"J{j + 1}   {lo:7.1f} .. {hi:6.1f}   {tgt[:, j].min():7.1f} .. {tgt[:, j].max():6.1f}   "
              f"{100 * np.mean(at_edge(tgt, lim)[:, j]):6.1f} %     {q[:, j].min():7.1f} .. {q[:, j].max():6.1f}")
    warn = []
    sets = [("target", tgt)] + ([] if shadow else [("measured", q)])
    for name, x in sets:
        e = at_edge(x, lim)
        n = e.sum(1)
        if n.max() > MAX_JOINTS_AT_EDGE:
            k = int(np.argmax(n))
            joints = ", ".join(f"J{j + 1}" for j in np.flatnonzero(e[k]))
            warn.append(f"{name}: {n.max()} joints at their window limit at the same time ({joints}, t = {t[k]:.2f} s)")
        for j in range(6):
            s_run = longest_run(e[:, j], t)
            if s_run > MAX_EDGE_S:
                warn.append(f"{name}: J{j + 1} held at its window limit for {s_run:.2f} s")
    big = np.abs(raw).max(1)
    print(f"raw actions: |raw| > 1 in {100 * np.mean(big > 1):.0f} % of the steps, max {big.max():.1f} "
          f"(normal strokes stay below {RAW_MAX:.0f})")
    if big.max() > RAW_MAX:
        warn.append(f"raw action up to {big.max():.1f}: the policy is outside what it was trained on")
    if warn:
        print("\nWARNING")
        for w in warn:
            print("  " + w)
        print("Do not run the arm for real yet. Usual causes: the ball estimate is off (camera calibration, a moved\n"
              "camera, stereo mismatches near the paddle), balls thrown outside the hit zone, the zero offsets changed\n"
              "after a power cut (redo the leveling), or the policy was trained with another camera view.\n"
              "See docs/demo3_table_tennis.md.")
    else:
        print("\nOK: no joints pinned at their limits, raw actions in the normal range")


if __name__ == "__main__":
    main()
