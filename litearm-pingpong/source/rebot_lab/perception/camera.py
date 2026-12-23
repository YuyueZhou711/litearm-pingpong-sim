"""Rectified stereo camera model (D435i infrared pair): projection, triangulation, measurement covariance.

Conventions: camera frame = OpenCV (x right, y down, z forward), pixel (u, v) with u to the right, v down.
T_base_cam is the pose of the LEFT camera in the robot base frame (4x4). The right camera sits `baseline` metres
along the left camera's +x axis (rectified pair, identical intrinsics).

Real D435i: read fx, fy, cx, cy of the rectified IR stream and the IR1->IR2 baseline from pyrealsense2
(`profile.get_video_stream_profile().get_intrinsics()`, `get_extrinsics_to()`), and T_base_cam from
perception/calibrate (ball on the probe + forward kinematics).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """4x4 pose (OpenCV camera axes) of a camera at `eye` looking at `target`."""
    eye, target, up = (np.asarray(x, dtype=float) for x in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([r, d, f])
    T[:3, 3] = eye
    return T


@dataclass
class StereoCamera:
    width: int = 848
    height: int = 480
    fx: float = 430.0
    fy: float = 430.0
    cx: float = 424.0
    cy: float = 240.0
    baseline: float = 0.050  # m, D435i
    T_base_cam: np.ndarray = field(default_factory=lambda: np.eye(4))

    # geometry
    def to_cam(self, p_base) -> np.ndarray:
        R, t = self.T_base_cam[:3, :3], self.T_base_cam[:3, 3]
        return R.T @ (np.asarray(p_base, dtype=float) - t)

    def to_base(self, p_cam) -> np.ndarray:
        return self.T_base_cam[:3, :3] @ np.asarray(p_cam, dtype=float) + self.T_base_cam[:3, 3]

    def project(self, p_base) -> tuple[float, float, float, float]:
        """(uL, vL, uR, vR) of a 3D point in the base frame."""
        x, y, z = self.to_cam(p_base)
        uL = self.cx + self.fx * x / z
        v = self.cy + self.fy * y / z
        uR = self.cx + self.fx * (x - self.baseline) / z
        return uL, v, uR, v

    def radius_px(self, p_base, radius_m: float) -> float:
        return self.fx * radius_m / max(self.to_cam(p_base)[2], 1e-6)

    def triangulate(self, uL: float, vL: float, uR: float, vR: float | None = None) -> np.ndarray | None:
        """Ball center in the base frame from a matched left/right detection (rectified pair)."""
        disp = uL - uR
        if disp <= 0.5:
            return None
        z = self.fx * self.baseline / disp
        v = vL if vR is None else 0.5 * (vL + vR)
        p_cam = np.array([(uL - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z])
        return self.to_base(p_cam)

    def meas_cov(self, p_base, sigma_px: float = 0.15) -> np.ndarray:
        """Covariance (base frame) of a triangulated point for sigma_px centroid noise in each image.
        Depth error grows with z^2: sigma_z = z^2 / (f B) * sqrt(2) sigma_px."""
        x, y, z = self.to_cam(p_base)
        d = self.fx * self.baseline / z
        # Jacobian of (x, y, z) w.r.t. (uL, v, uR)
        J = np.array([
            [z / self.fx - x / d, 0.0, x / d],
            [-y / d, z / self.fy, y / d],
            [-z / d, 0.0, z / d],
        ])
        S = np.diag([sigma_px ** 2, 0.5 * sigma_px ** 2, sigma_px ** 2])
        R = self.T_base_cam[:3, :3]
        return R @ (J @ S @ J.T) @ R.T

    # MuJoCo helper
    def mujoco_cameras(self, name: str = "stereo") -> list[dict]:
        """Two MuJoCo cameras (left, right) with this geometry, for tools/mujoco_bounce_scene.build_model(cameras=...)."""
        R, t = self.T_base_cam[:3, :3], self.T_base_cam[:3, 3]
        r, d = R[:, 0], R[:, 1]
        fovy = float(np.degrees(2.0 * np.arctan(0.5 * self.height / self.fy)))
        xyaxes = np.r_[r, -d]  # MuJoCo camera: x right, y up, looks along -z
        return [
            {"name": f"{name}_left", "pos": t, "xyaxes": xyaxes, "fovy": fovy},
            {"name": f"{name}_right", "pos": t + self.baseline * r, "xyaxes": xyaxes, "fovy": fovy},
        ]
