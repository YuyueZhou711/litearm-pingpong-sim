#!/usr/bin/env python3
"""Ready pose for table-tennis returns (forward-facing paddle, assets/b601_rs/urdf/b601_rs_return.urdf): for candidate
face centres in front of the robot, the joint angles (IK on the face centre + normal, the round face may turn about
its normal), the margin to the joint limits, the hitting window (face positions reachable with the same face
direction within --max-dq rad of every joint) and how long the D435i sees a ball coming from the player before it
reaches the face (logs/calib/cams_to_base.json).

    python tools/pick_return_pose.py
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

CHAIN = UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK)  # --paddle fwd: spec.RETURN_URDF
LIM = np.asarray(spec.URDF_JOINT_LIMITS, float)
LO, HI = LIM[:, 0] + np.radians(3), LIM[:, 1] - np.radians(3)


def face(q):
    T = CHAIN.fk(q)
    return T[:3, 3].copy(), T[:3, 2].copy()


def ik(q0, p, n, iters=80):
    """Damped least squares on (centre, normal)."""
    q = np.clip(np.asarray(q0, float).copy(), LO, HI)
    for _ in range(iters):
        c, nn = face(q)
        r = np.r_[c - p, 0.3 * (nn - n)]
        if np.linalg.norm(r[:3]) < 5e-4 and np.linalg.norm(nn - n) < 5e-3:
            break
        J = np.zeros((6, 6))
        for j in range(6):
            dq = np.zeros(6)
            dq[j] = 1e-4
            c2, n2 = face(q + dq)
            J[:, j] = (np.r_[c2 - p, 0.3 * (n2 - n)] - r) / 1e-4
        q = np.clip(q + np.clip(-J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), r), -0.2, 0.2), LO, HI)
    c, nn = face(q)
    return q, float(np.linalg.norm(c - p)), float(np.degrees(np.arccos(np.clip(nn @ n, -1, 1))))


def d435_view():
    C = json.loads((ROOT / "logs" / "calib" / "cams_to_base.json").read_text())
    ir = C["d435"]["ir1"]
    K, R, t, B = np.array(ir["K"]), np.array(ir["R_cam_from_base"]), np.array(ir["t_cam_from_base"]), ir["baseline_m"]

    def vis(p):
        pc = R @ p + t
        if pc[2] < 0.15:
            return False
        uL, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
        return 15 < uL < 833 and 15 < uL - K[0, 0] * B / pc[2] < 833 and 15 < v < 465
    return vis


def seen_ms(vis, p, speed=3.5, start_x=1.75, lob_T=None):
    """How long before reaching the face the D435i sees a ball from the player: a flat push at `speed`, or a lob
    taking lob_T seconds (drag-free aim)."""
    g = np.array([0, 0, -9.6])
    p0 = np.array([start_x, 0.5 * p[1], p[2] + 0.10])
    T = lob_T if lob_T else np.linalg.norm(p - p0) / speed
    v = (p - p0) / T - 0.5 * g * T
    q, tt, seen = p0.copy(), 0.0, None
    while q[0] > p[0] and tt < 2:
        if seen is None and vis(q):
            seen = tt
        v = v + (g - 0.13 * np.linalg.norm(v) * v) * 0.001
        q = q + v * 0.001
        tt += 0.001
    return 1000 * (tt - seen) if seen is not None else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paddle", choices=["up", "fwd"], default="up",
                    help="up: the face-up bounce paddle, tilted toward the player (lob returns, default); fwd: the "
                         "forward-facing paddle (hardware/make_tools.py --fwd)")
    ap.add_argument("--up-deg", type=float, default=10.0, help="fwd: face normal tilted up from horizontal")
    ap.add_argument("--tilt-deg", type=float, nargs="+", default=[30.0, 45.0],
                    help="up: face normal tilted from vertical toward the player (+x)")
    ap.add_argument("--max-dq", type=float, default=0.5, help="rad per joint for the hitting window")
    a = ap.parse_args()
    global CHAIN
    if a.paddle == "fwd":
        CHAIN = UrdfChain(spec.RETURN_FWD_URDF, tip_link=spec.PADDLE_LINK)
        normals = [np.array([np.cos(np.radians(a.up_deg)), 0.0, np.sin(np.radians(a.up_deg))])]
    else:
        normals = [np.array([np.sin(np.radians(d)), 0.0, np.cos(np.radians(d))]) for d in a.tilt_deg]
    vis = d435_view()
    seeds = [spec.BOUNCE.DEFAULT_JOINT_POS] + [spec.BOUNCE.DEFAULT_JOINT_POS + np.random.default_rng(k).normal(0, 0.3, 6)
                                                for k in range(12)]
    rows = []
    for n, x, y, z in [(n, x, y, z) for n in normals for x in (0.40, 0.45, 0.50) for y in (0.0, 0.10)
                       for z in (0.35, 0.42, 0.50)]:
                print(f"normal {np.round(n, 2)}: ", end="")
                p = np.array([x, y, z])
                sols = []
                for s in seeds:
                    q, ep, en = ik(s, p, n)
                    if ep < 0.002 and en < 1.0:
                        sols.append((float(np.min(np.r_[q - LIM[:, 0], LIM[:, 1] - q])), q))
                if not sols:
                    print(f"({x:.2f}, {y:+.2f}, {z:.2f}): not reachable")
                    continue
                margin, q_r = max(sols, key=lambda s: s[0])
                G = []
                for dy in np.arange(-0.20, 0.201, 0.04):
                    for dz in np.arange(-0.20, 0.201, 0.04):
                        q, ep, en = ik(q_r, p + np.array([0, dy, dz]), n, iters=50)
                        if ep < 0.002 and en < 1.5 and np.max(np.abs(q - q_r)) < a.max_dq:
                            G.append((dy, dz))
                G = np.array(G)
                ms = seen_ms(vis, p, lob_T=0.65 if a.paddle == "up" else None)
                rows.append((x, y, z, q_r, margin, G, ms))
                print(f"({x:.2f}, {y:+.2f}, {z:.2f}): q (deg) {np.round(np.degrees(q_r)).astype(int).tolist()}, margin "
                      f"{np.degrees(margin):3.0f} deg; window dy {G[:, 0].min():+.2f}..{G[:, 0].max():+.2f}, dz "
                      f"{G[:, 1].min():+.2f}..{G[:, 1].max():+.2f} ({len(G)}/121); D435i sees the ball the last {ms:.0f} ms")


if __name__ == "__main__":
    main()
