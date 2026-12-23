#!/usr/bin/env python3
"""Is every corner of the reach target box reachable with the commanded orientation, within
spec.REACH.JOINT_LIMITS? Run this after changing TARGET_X/Y/Z, TARGET_RPY or JOINT_LIMITS.

    python tools/check_reach_box.py

A target the arm cannot reach teaches the policy nothing except to strain at a joint limit.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain, _rpy_to_mat  # noqa: E402

R = spec.REACH


def main() -> None:
    chain = UrdfChain(spec.SDK_URDF, tip_link=spec.EE_LINK)
    lim = R.JOINT_LIMITS
    # TARGET_RPY uses Isaac Lab's quat_from_euler_xyz convention = Rz(yaw) Ry(pitch) Rx(roll)
    Rd = _rpy_to_mat(*R.TARGET_RPY)

    def err(q, p):
        T = chain.fk(q)
        rot = -0.5 * sum(np.cross(T[:3, i], Rd[:, i]) for i in range(3))
        return np.r_[T[:3, 3] - p, 0.15 * rot]

    def ik(p, q):
        for _ in range(300):
            e = err(q, p)
            J = np.zeros((6, 6))
            for k in range(6):
                dq = np.zeros(6)
                dq[k] = 1e-5
                J[:, k] = (err(q + dq, p) - e) / 1e-5
            q = np.clip(q - 0.5 * J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), lim[:, 0], lim[:, 1])
        T = chain.fk(q)
        ang = np.degrees(np.arccos(np.clip((np.trace(Rd.T @ T[:3, :3]) - 1) / 2, -1, 1)))
        return q, float(np.linalg.norm(T[:3, 3] - p)), float(ang)

    ee0 = chain.fk(R.DEFAULT_JOINT_POS)[:3, 3]
    print(f"default pose {R.DEFAULT_JOINT_POS} -> gripper_end at {np.round(ee0, 3)} m")
    ok = True
    for x, y, z in itertools.product(R.TARGET_X, R.TARGET_Y, R.TARGET_Z):
        p = np.array([x, y, z])
        seeds = [R.DEFAULT_JOINT_POS] + [
            np.clip(R.DEFAULT_JOINT_POS + np.random.default_rng(s).uniform(-0.6, 0.6, 6), lim[:, 0], lim[:, 1])
            for s in range(1, 8)
        ]
        q, ep, er = min((ik(p, s.copy()) for s in seeds), key=lambda r: r[1] + r[2] / 1000)
        good = ep < 5e-3 and er < 3.0
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} target {p}: pos err {ep * 1000:6.1f} mm, rot err {er:5.1f} deg, q {np.round(q, 2)}")
    print("RESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
