"""System identification helpers shared by real/sysid_real.py, scripts/sysid_sim.py and tools/compare_sysid.py.

Idea: send the SAME joint-target sequence to the real arm and to the simulator, record the joint
angles, overlay the curves. If they do not overlap, change the sim (armature, damping, delay ...)
until they do. Then the policy trained in sim sees the same dynamics it will meet on the robot.

CSV format (one row per sample):  t, tgt_1..tgt_6, q_1..q_6
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import spec

HEADER = ["t"] + [f"tgt_{i + 1}" for i in range(spec.NUM_JOINTS)] + [f"q_{i + 1}" for i in range(spec.NUM_JOINTS)]


def step_test_targets(
    base: np.ndarray, joints: list[int], amplitude: float, hold_s: float, dt: float = spec.CONTROL_DT
) -> np.ndarray:
    """Targets sampled every `dt`: for each joint (0-based), base -> +amp -> -amp -> base, each held `hold_s`."""
    base = np.asarray(base, dtype=float)
    n_hold = int(round(hold_s / dt))
    seq = [np.repeat(base[None], n_hold, axis=0)]
    for j in joints:
        for offset in (+amplitude, -amplitude, 0.0):
            tgt = base.copy()
            tgt[j] += offset
            seq.append(np.repeat(tgt[None], n_hold, axis=0))
    out = np.concatenate(seq, axis=0)
    return np.clip(out, spec.REACH.JOINT_LIMITS[:, 0], spec.REACH.JOINT_LIMITS[:, 1])


def save_csv(path: Path, rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        t0 = rows[0][0] if rows else 0.0
        for r in rows:
            w.writerow([f"{r[0] - t0:.6f}"] + [f"{v:.6f}" for v in r[1:]])


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    n = spec.NUM_JOINTS
    return data[:, 0], data[:, 1 : 1 + n], data[:, 1 + n : 1 + 2 * n]
