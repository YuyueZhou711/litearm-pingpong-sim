#!/usr/bin/env python3
"""Find the bounce home pose: paddle face level (normal up), tool axis pointing forward, face center at
a chosen point in the robot base frame. Prints the joint angles to paste into spec.BOUNCE.

    python tools/pick_bounce_pose.py --x 0.36 --z 0.32
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402


def paddle_in_gripper_end() -> np.ndarray:
    props = json.loads((ROOT / "hardware" / "out" / "tool_props.json").read_text())
    T = np.eye(4)  # paddle axes == gripper_end axes (x = tool axis, z = face normal)
    T[:3, 3] = props["frames_gripper_end_m"]["paddle_face_center"]
    return T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, default=0.36)
    ap.add_argument("--y", type=float, default=0.0)
    ap.add_argument("--z", type=float, default=0.32)
    a = ap.parse_args()

    c6 = UrdfChain(spec.SDK_URDF, tip_link=spec.EE_LINK)
    T6p = paddle_in_gripper_end()
    lim = spec.URDF_JOINT_LIMITS
    target = np.array([a.x, a.y, a.z])

    def err(q):
        T = c6.fk(q) @ T6p
        rot = -0.5 * sum(np.cross(T[:3, i], np.eye(3)[:, i]) for i in range(3))
        return np.r_[T[:3, 3] - target, 0.3 * rot]

    q = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    for _ in range(400):
        e = err(q)
        J = np.zeros((6, 6))
        for k in range(6):
            d = np.zeros(6)
            d[k] = 1e-6
            J[:, k] = (err(q + d) - e) / 1e-6
        q = np.clip(q - 0.5 * J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e), lim[:, 0], lim[:, 1])
    T = c6.fk(q) @ T6p
    print(f"residual {np.linalg.norm(err(q)):.2e}")
    print("DEFAULT_JOINT_POS =", np.array2string(np.round(q, 4), separator=", "))
    print("paddle center", np.round(T[:3, 3], 4), " normal", np.round(T[:3, 2], 4))


if __name__ == "__main__":
    main()
