"""Numpy re-implementation of what Isaac Lab does around the policy, for the real robot.

Training (Isaac Lab)                              Deployment (this file)
------------------------------------------------  -----------------------------------------
mdp.joint_pos_rel / joint_vel_rel / last_action   build_reach_obs()
EMAJointPositionToLimitsAction.process_actions    EmaJointTargets.__call__()
EMAJointPositionToLimitsAction.reset              EmaJointTargets.reset()
exact joint velocity from PhysX                   FiniteDiffVelocity (RobStride velocity
                                                  feedback can be stale, the SDK itself
                                                  recommends differentiating positions)
"""

from __future__ import annotations

import numpy as np


class EmaJointTargets:
    """policy output in [-1, 1] -> joint position targets, identical to Isaac Lab's
    EMAJointPositionToLimitsAction (scale=1, rescale_to_limits=True)."""

    def __init__(self, joint_limits: np.ndarray, alpha: float):
        self.lower = np.asarray(joint_limits, dtype=np.float64)[:, 0]
        self.upper = np.asarray(joint_limits, dtype=np.float64)[:, 1]
        self.alpha = float(alpha)
        n = self.lower.shape[0]
        self.prev_target = np.zeros(n)
        self.last_raw = np.zeros(n, dtype=np.float32)

    def reset(self, q_now: np.ndarray) -> None:
        # Isaac Lab: "On reset, the previous action is initialized to the current joint positions"
        self.prev_target = np.clip(np.asarray(q_now, dtype=np.float64), self.lower, self.upper)
        self.last_raw[:] = 0.0

    def __call__(self, raw_action: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        a = np.clip(raw.astype(np.float64), -1.0, 1.0)
        target = (a + 1.0) * 0.5 * (self.upper - self.lower) + self.lower  # math_utils.unscale_transform
        ema = self.alpha * target + (1.0 - self.alpha) * self.prev_target
        ema = np.clip(ema, self.lower, self.upper)
        self.prev_target = ema
        self.last_raw = raw.copy()  # mdp.last_action returns the raw (unclipped) action
        return ema


class FiniteDiffVelocity:
    """Joint velocity from successive position samples + first-order low-pass filter."""

    def __init__(self, n: int, cutoff_hz: float = 40.0):
        self.cutoff_hz = cutoff_hz
        self.q_prev: np.ndarray | None = None
        self.t_prev: float | None = None
        self.v = np.zeros(n)

    def update(self, q: np.ndarray, t: float) -> np.ndarray:
        if self.q_prev is not None and self.t_prev is not None and t > self.t_prev:
            dt = t - self.t_prev
            raw = (q - self.q_prev) / dt
            a = dt / (dt + 1.0 / (2.0 * np.pi * self.cutoff_hz))
            self.v = self.v + a * (raw - self.v)
        self.q_prev = np.array(q, dtype=np.float64)
        self.t_prev = t
        return self.v.copy()


def build_reach_obs(
    q: np.ndarray,
    dq: np.ndarray,
    default_q: np.ndarray,
    target_pos_b: np.ndarray,
    target_quat_wxyz_b: np.ndarray,
    last_raw_action: np.ndarray,
) -> np.ndarray:
    """Same order as ReachEnvCfg.ObservationsCfg.PolicyCfg."""
    obs = np.concatenate(
        [
            np.asarray(q) - np.asarray(default_q),
            np.asarray(dq),
            np.asarray(target_pos_b),
            np.asarray(target_quat_wxyz_b),
            np.asarray(last_raw_action),
        ]
    ).astype(np.float32)
    return obs


def quat_from_euler_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """(w, x, y, z), same convention as isaaclab.utils.math.quat_from_euler_xyz."""
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    return np.array(
        [
            cy * cr * cp + sy * sr * sp,
            cy * sr * cp - sy * cr * sp,
            cy * cr * sp + sy * sr * cp,
            sy * cr * cp - cy * sr * sp,
        ]
    )


class NumpyMLPPolicy:
    """The exported actor (Gemm + ELU layers, raw observations in, actions out) in plain numpy, so the real-robot
    python needs no onnxruntime. Weights: tools/onnx_to_npz.py (W{i}, b{i} for every layer, in order)."""

    def __init__(self, npz_path):
        z = np.load(npz_path)
        n = len([k for k in z.files if k.startswith("W")])
        self.W = [z[f"W{i}"].astype(np.float64) for i in range(n)]
        self.b = [z[f"b{i}"].astype(np.float64) for i in range(n)]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, np.float64).reshape(-1)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = W @ x + b
            if i < len(self.W) - 1:
                x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))  # ELU(alpha=1)
        return x.astype(np.float32)
