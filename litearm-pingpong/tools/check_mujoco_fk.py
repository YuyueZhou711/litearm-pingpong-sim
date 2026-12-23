#!/usr/bin/env python3
"""Do the official MuJoCo model (used for sim2sim and dry runs) and the SDK URDF agree?

    python tools/check_mujoco_fk.py

Compares the gripper_end pose for random joint angles. A large error means the two models use
different joint signs or zero positions, and a policy validated in MuJoCo would NOT transfer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain, mat_to_quat_wxyz  # noqa: E402


def main() -> None:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(spec.MUJOCO_XML))
    d = mujoco.MjData(m)
    qadr = [m.joint(n).qposadr[0] for n in spec.JOINT_NAMES]
    ee = m.body(spec.EE_LINK).id
    base = m.body("base_link").id
    chain = UrdfChain(spec.SDK_URDF, tip_link=spec.EE_LINK)

    rng = np.random.default_rng(0)
    lim = spec.URDF_JOINT_LIMITS
    worst_p = worst_r = 0.0
    for _ in range(200):
        q = rng.uniform(lim[:, 0], lim[:, 1])
        d.qpos[:] = 0
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        Rb = d.xmat[base].reshape(3, 3)
        p_mj = Rb.T @ (d.xpos[ee] - d.xpos[base])
        R_mj = Rb.T @ d.xmat[ee].reshape(3, 3)
        T = chain.fk(q)
        worst_p = max(worst_p, float(np.linalg.norm(p_mj - T[:3, 3])))
        dq = abs(float(np.dot(mat_to_quat_wxyz(R_mj), mat_to_quat_wxyz(T[:3, :3]))))
        worst_r = max(worst_r, 2 * np.arccos(min(1.0, dq)))
    print(f"MuJoCo model: {spec.MUJOCO_XML.relative_to(spec.PROJECT_ROOT)}")
    print(f"max gripper_end position error {worst_p * 1000:.3f} mm, orientation error {np.degrees(worst_r):.3f} deg")
    print("RESULT:", "PASS" if worst_p < 2e-3 and np.degrees(worst_r) < 1.0 else "FAIL")


if __name__ == "__main__":
    main()
