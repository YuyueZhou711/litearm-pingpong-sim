"""Minimal URDF forward kinematics in pure numpy (no ROS / Pinocchio / Isaac needed).

Used for:
  * cross-checking Isaac Lab / MuJoCo against the URDF (scripts/check_fk.py, tools/check_mujoco_fk.py)
  * deploy-time safety checks on the real arm (real/deploy_reach.py refuses targets that put the
    end effector below the table)
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_angle(axis: np.ndarray, q: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s, C = np.cos(q), np.sin(q), 1.0 - np.cos(q)
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (w, x, y, z), w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def mat_to_rpy(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> extrinsic XYZ roll/pitch/yaw (same convention as Isaac Lab's quat_from_euler_xyz).
    At gimbal lock (pitch = +-90 deg) yaw is set to 0."""
    if abs(R[2, 0]) > 1.0 - 1e-9:
        if R[2, 0] < 0:  # pitch = +pi/2
            return np.array([np.arctan2(R[0, 1], R[1, 1]), np.pi / 2, 0.0])
        return np.array([np.arctan2(-R[0, 1], R[1, 1]), -np.pi / 2, 0.0])
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


@dataclass
class _Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4
    axis: np.ndarray


class UrdfChain:
    """Serial chain from the URDF root link to `tip_link`."""

    def __init__(self, urdf_path: str | Path, tip_link: str = "gripper_end"):
        root = ET.parse(str(urdf_path)).getroot()
        joints: dict[str, _Joint] = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
            rpy = np.array([float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()])
            T = np.eye(4)
            T[:3, :3] = _rpy_to_mat(*rpy)
            T[:3, 3] = xyz
            a = j.find("axis")
            axis = np.array([float(v) for v in a.get("xyz").split()]) if a is not None else np.array([1.0, 0, 0])
            jt = _Joint(j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"), T, axis)
            joints[jt.child] = jt  # each link has exactly one parent joint in a tree
        # walk from tip to root
        chain: list[_Joint] = []
        link = tip_link
        while link in joints:
            chain.append(joints[link])
            link = joints[link].parent
        self.root_link = link
        self.chain = list(reversed(chain))
        self.joint_names = [j.name for j in self.chain if j.type in ("revolute", "continuous", "prismatic")]
        # per-link frames are handy for debugging
        self.link_names = [self.root_link] + [j.child for j in self.chain]

    def fk_all(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """Return {link_name: 4x4 pose in root frame} for every link on the chain."""
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape[0] != len(self.joint_names):
            raise ValueError(f"expected {len(self.joint_names)} joint values ({self.joint_names}), got {q.shape[0]}")
        T = np.eye(4)
        out = {self.root_link: T.copy()}
        k = 0
        for j in self.chain:
            T = T @ j.origin
            if j.type in ("revolute", "continuous"):
                M = np.eye(4)
                M[:3, :3] = _axis_angle(j.axis, q[k])
                T = T @ M
                k += 1
            elif j.type == "prismatic":
                M = np.eye(4)
                M[:3, 3] = j.axis / np.linalg.norm(j.axis) * q[k]
                T = T @ M
                k += 1
            out[j.child] = T.copy()
        return out

    def fk(self, q: np.ndarray) -> np.ndarray:
        """4x4 pose of the tip link in the root frame."""
        return self.fk_all(q)[self.link_names[-1]]
