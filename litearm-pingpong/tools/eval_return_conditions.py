#!/usr/bin/env python3
"""A return policy in MuJoCo (the real deploy code) under several disturbances, all in parallel, plus how close every
stroke gets to the training joint window (spec.RETURN.JOINT_LIMITS), from the deploy CSV logs:

    python tools/eval_return_conditions.py deploy/policies/return_lob_v3_safe_it2998.npz
    ... --lateral     # instead: lobs arriving at fixed sideways positions (base-frame y), both sides of the arm
    ... --height      # instead: lobs arriving at fixed heights, and lobs of fixed flight times (high / flat)

Per condition: hit / returned (score > 0.5) / mean score, safety stops, worst joint speed, paddle acceleration, tracking
lag, and the smallest margin to the joint window during the stroke and at its last step (the "end pose").
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import spec  # noqa: E402

R = spec.RETURN
CONDITIONS = {
    "base": [],
    "outliers 5%": ["--sim-outlier-prob", "0.05"],
    "outliers 15%": ["--sim-outlier-prob", "0.15"],
    "latency 35 ms": ["--sim-latency-ms", "35"],
    "base tilt 1 deg": ["--sim-level-error-deg", "1.0"],
    "zero error 5 deg": ["--sim-zero-error-deg", "5"],
    "bouncier ball": ["--sim-ball-damping", "25"],
}
LATERAL = {f"arrive y {y:+.2f}": ["--sim-aim-y", f"{y - 0.02:.2f}", f"{y + 0.02:.2f}"]
           for y in (0.30, 0.22, 0.14, 0.06, -0.02, -0.10, -0.18, -0.26)}
HEIGHT = {**{f"arrive z {z:.2f}": ["--sim-aim-z", f"{z - 0.02:.2f}", f"{z + 0.02:.2f}"]
              for z in (0.20, 0.27, 0.35, 0.43, 0.50)},
          **{f"flight {t:.2f} s": ["--sim-flight-t", f"{t - 0.02:.2f}", f"{t + 0.02:.2f}"]
             for t in (0.30, 0.40, 0.52, 0.65, 0.80)}}
SEEDS = (31, 32)
BALLS = 15


def margins(csv_path: Path):
    """(smallest margin to the window over all strokes, smallest margin at the stroke ends), deg per joint."""
    a = np.genfromtxt(csv_path, delimiter=",", names=True)
    if a.size < 2:
        return None, None
    t = a["t"]
    q = np.stack([a[f"q{i}"] for i in range(1, 7)], 1)
    lo, hi = R.JOINT_LIMITS[:, 0], R.JOINT_LIMITS[:, 1]
    m = np.degrees(np.minimum(q - lo, hi - q))
    ends = np.r_[np.where(np.diff(t) > 0.1)[0], len(t) - 1]  # strokes are separate in time
    return m.min(0), m[ends].min(0)


def main() -> None:
    pol = sys.argv[1]
    conds = LATERAL if "--lateral" in sys.argv else HEIGHT if "--height" in sys.argv else CONDITIONS
    py = sys.executable
    jobs = []
    for name, extra in conds.items():
        for s in SEEDS:
            p = subprocess.Popen([py, str(ROOT / "real" / "deploy_return.py"), "--backend", "mujoco", "--policy", pol,
                                  "--balls", str(BALLS), "--seed", str(s), "--yes", *extra],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=ROOT)
            jobs.append((name, p))
    rows = {}
    for name, p in jobs:
        r = rows.setdefault(name, {"n": 0, "hit": 0, "good": 0, "score": 0.0, "stops": 0, "dq": np.zeros(6),
                                   "acc": 0.0, "lag": np.zeros(6), "m_all": np.full(6, 1e9), "m_end": np.full(6, 1e9)})
        for line in p.communicate()[0].splitlines():
            if line.startswith("  ball") and ", hit " in line:
                r["n"] += 1
                r["hit"] += "hit True" in line
                sc = float(line.split("score ")[1].split(",")[0])
                r["score"] += sc
                r["good"] += sc > 0.5
            if line.startswith("stopping after the safety stop"):
                r["stops"] += 1
            if line.startswith("motion:"):
                w = line.split("worst ")
                r["dq"] = np.maximum(r["dq"], eval(w[1].split(";")[0]))
                r["acc"] = max(r["acc"], float(w[2].split(" ")[0]))
                r["lag"] = np.maximum(r["lag"], eval(w[3]))
            if line.startswith("log:"):
                ma, me = margins(Path(line.split("log: ")[1]))
                if ma is not None:
                    r["m_all"] = np.minimum(r["m_all"], ma)
                    r["m_end"] = np.minimum(r["m_end"], me)
    print(f"policy {pol}, {len(SEEDS)} x {BALLS} balls per condition\n")
    print(f"{'condition':18s} {'balls':>5s} {'hit':>5s} {'ret':>5s} {'score':>6s} {'stops':>5s} {'max|dq|':>8s} "
          f"{'acc':>5s}  worst lag (deg)        min margin to window, stroke / end (deg)")
    for name, r in rows.items():
        n = max(r["n"], 1)
        print(f"{name:18s} {r['n']:5d} {r['hit'] / n:5.0%} {r['good'] / n:5.0%} {r['score'] / n:6.2f} {r['stops']:5d} "
              f"{r['dq'].max():8.1f} {r['acc']:5.0f}  {np.round(r['lag']).astype(int).tolist()}  "
              f"{np.round(r['m_all']).astype(int).tolist()} / {np.round(r['m_end']).astype(int).tolist()}")


if __name__ == "__main__":
    main()
