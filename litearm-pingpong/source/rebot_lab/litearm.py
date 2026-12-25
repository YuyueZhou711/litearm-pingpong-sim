"""LiteArm SE simulation geometry and seven-axis pose targets. No hardware interface."""

from __future__ import annotations

import numpy as np
import yaml

from . import spec
from .carry import PaddleIK, frame_from_normal
from .urdf_fk import UrdfChain

ASSET_DIR = spec.PROJECT_ROOT / "assets" / "litearm_full"
URDF = ASSET_DIR / "urdf" / "litearm_with_gripper.urdf"
MJCF = ASSET_DIR / "mjcf" / "robot.xml"
JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
TCP = "grasp_tcp"

# Calibrated top-bottom clamp (Plan A, Rx180 flange and paddle transform) for real penhold paddle:
#   - Paddle butt rests against LiteGrip metal crossbar (25.5 mm in gripper_base = -41.0 mm in grasp_tcp +X;
#     crossbar-to-finger-tip = 87.0 mm matches CAD 112.53 - 25.53 mm).
#   - Total length 237.3 mm, red rubber playable face 145.2 mm (L) x 148.5 mm (W), thickness 10.5 mm.
#   - Handle thickness 23.73 mm -> per-finger opening = (23.73 - 2.0) / 2 = 10.865 mm.
#   - Playable face center = (237.3 - 145.2 / 2) = 164.7 mm from butt -> +123.7 mm along grasp_tcp +X.
#   - Total mass 139.1 g, measured CoM = 134.35 mm from butt -> exact split: 104.27 g face + 34.83 g handle.
FINGER_OPENING = 0.010865  # per finger, m (23.73 mm inner jaw gap)
PADDLE_TOTAL_LENGTH = 0.2373
HANDLE_BUTT_X = -0.0410  # butt position along grasp_tcp +X (m)
HANDLE_LENGTH = 0.0870   # butt to finger tip along handle (m)
HANDLE_WIDTH = 0.032     # penhold handle width (m)
HANDLE_THICKNESS = 0.02373
FACE_RADIUS = 0.0735     # average of 145.2/2 (72.6 mm) and 148.5/2 (74.25 mm)
FACE_THICKNESS = 0.0105
FACE_MASS = 0.10427
HANDLE_MASS = 0.03483
# Top-bottom clamp (Plan A) + measured +90 deg flange mounting offset about ee_link +Z (= grasp_tcp +X):
#   - Relative to URDF grasp_tcp, paddle frame rotates Rx(+90 deg) * Rx(+90 deg) = Rx(180 deg) = diag(1, -1, -1)
#     so paddle +Z (hitting-face normal) is grasp_tcp -Z (= ee_link -Y), pointing world +Z at ready.
#   - Verified on real arm (/dev/ttyACM0, 2026-12-22): folded pose gives face normal [0.098, 0.334, 0.937] (20.4 deg from +Z).
TCP_TO_FACE_ROT = np.diag([1.0, -1.0, -1.0])
TCP_TO_FACE_QUAT = np.array([0.0, 1.0, 0.0, 0.0])  # wxyz for Rx(180 deg)
TCP_TO_FACE = TCP_TO_FACE_ROT @ np.array([0.1237, 0.0, FACE_THICKNESS / 2])  # [0.1237, 0.0, -0.00525] in grasp_tcp
READY_CENTER = np.array([0.44, 0.0, 0.36])
MAX_SPEED = 1.0  # rad/s, command slew rate ceiling for simulation and deployment
MAX_MEASURED_SPEED = 1.8  # rad/s, measured velocity watchdog (matches RealLiteArmDriver under factory PD gains)
# Per-joint action window around ready (rad): expanded on J2/J3/J4/J7 to unlock +-5.5 cm level X reach
# (10.5 cm total vs legacy 4.3 cm) and +-10 deg pitch/roll, with all 128 extreme corners collision-free
# (min paddle z = 0.120 m, min joint margin >= 0.35 rad to pose.window).
LEGACY_BOUNCE_SPAN = 0.065
BOUNCE_SPAN = np.array([0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16])  # rad about ready, per joint
LIMIT_MARGIN = 0.08  # rad, leave travel for tracking transients
# Factory MIT gains and torque limits read from physical LiteArm SE (firmware Litearm1.14.0-7J).
REAL_KP = (400.0, 400.0, 300.0, 300.0, 50.0, 50.0, 50.0)
REAL_KD = (5.0, 5.0, 4.0, 5.0, 2.5, 2.5, 2.5)
REAL_TAU_MAX = (78.0, 78.0, 21.0, 21.0, 10.0, 10.0, 10.0)


class LiteArmPose:
    """Hold the face center and yaw while varying the two horizontal normal components."""

    def __init__(self, limits):
        metadata = yaml.safe_load((ASSET_DIR / "robot.yaml").read_text())
        self.home = np.array([metadata["initial_qpos"][name] for name in JOINT_NAMES])
        chain = UrdfChain(URDF, TCP)
        if tuple(chain.joint_names) != JOINT_NAMES:
            raise ValueError(f"Unexpected LiteArm chain: {chain.joint_names}")
        self.window = limits + np.array([LIMIT_MARGIN, -LIMIT_MARGIN])
        self.ik = PaddleIK(chain, self.window)
        # Two-step IK continuation (home -> Rx(+90 deg) branch -> Rx(180 deg) ready) keeps damped IK
        # on the smooth high-margin branch (min limit margin ~0.58 rad at J4) instead of hitting J6/J7 limits.
        r_mid = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        t_mid = r_mid @ np.array([0.1237, 0.0, FACE_THICKNESS / 2])
        seed, err_mid = self.ik.solve(self.home, READY_CENTER - r_mid.T @ t_mid, r_mid.T, iters=60)
        if np.linalg.norm(err_mid) > 1e-6:
            raise ValueError(f"Unreachable intermediate seed pose, residual {err_mid}")
        tcp_rot = TCP_TO_FACE_ROT.T  # Rx(180 deg): flange +90 deg + top-bottom clamp
        self.ready, error = self.ik.solve(seed, READY_CENTER - tcp_rot @ TCP_TO_FACE, tcp_rot, iters=60)
        if np.linalg.norm(error) > 1e-6:
            raise ValueError(f"Unreachable level pose, residual {error}")

    def face(self, q):
        tcp, rotation = self.ik.fk(q)
        return tcp + rotation @ TCP_TO_FACE, rotation @ TCP_TO_FACE_ROT

    def target(self, previous, tilt):
        """Warm-start damped 6x7 IK, preserving the previous posture in redundant directions."""
        horizontal_sq = tilt @ tilt
        if not 0 <= horizontal_sq < 1:
            raise ValueError(f"Invalid paddle tilt: {tilt}")
        normal = np.r_[tilt, np.sqrt(1.0 - horizontal_sq)]
        face_rot = frame_from_normal(normal, np.array([1.0, 0.0, 0.0]))
        tcp_rot = face_rot @ TCP_TO_FACE_ROT.T
        tcp = READY_CENTER - tcp_rot @ TCP_TO_FACE
        q, error = self.ik.solve(previous, tcp, tcp_rot, iters=2)
        if np.linalg.norm(error) > 1e-3:
            # A step input can require more iterations than the shaped balance commands.
            q, error = self.ik.solve(q, tcp, tcp_rot, iters=10)
        if np.linalg.norm(error) > 1e-3:
            raise ValueError(f"Unreachable tilt {tilt}, residual {error}")
        # Scale all joints together to preserve the direction of the IK increment.
        delta = q - previous
        return previous + delta / max(1.0, np.max(np.abs(delta)) / (MAX_SPEED * spec.CONTROL_DT))
