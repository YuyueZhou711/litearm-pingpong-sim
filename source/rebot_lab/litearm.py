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

# Calibrated top-bottom clamp (Plan A, TCP rolled -90 deg about +X) for real penhold paddle:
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
# Top-bottom clamp: grasp_tcp +Y points down (world -Z) at ready; paddle frame rotates +90 deg about +X
# so paddle +Z is upward hitting-face normal and paddle +Y is world +Y.
TCP_TO_FACE_ROT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
TCP_TO_FACE_QUAT = np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0])  # wxyz for Rx(+90 deg)
TCP_TO_FACE = TCP_TO_FACE_ROT @ np.array([0.1237, 0.0, FACE_THICKNESS / 2])  # [0.1237, -0.00525, 0] in grasp_tcp
READY_CENTER = np.array([0.44, 0.0, 0.36])
MAX_SPEED = 1.0  # rad/s, URDF value for this simulation
BOUNCE_SPAN = 0.065  # rad about ready, per axis
LIMIT_MARGIN = 0.08  # rad, leave travel for tracking transients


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
        tcp_rot = TCP_TO_FACE_ROT.T  # Rx(-90 deg): finger axis vertical (top-bottom clamp)
        self.ready, error = self.ik.solve(self.home, READY_CENTER - tcp_rot @ TCP_TO_FACE, tcp_rot, iters=60)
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
