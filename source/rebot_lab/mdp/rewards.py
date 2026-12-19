"""Reach rewards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_mul

from ..compat import t, to_wxyz

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _target_pose_w(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 7): pos + quat (Isaac Lab order) in robot base frame
    root_pos, root_quat = t(asset.data.root_pos_w), t(asset.data.root_quat_w)
    pos_w, _ = combine_frame_transforms(root_pos, root_quat, cmd[:, :3])
    quat_w = quat_mul(root_quat, cmd[:, 3:7])
    return pos_w, quat_w


def ee_position_error(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Distance (m) between the end effector and the target. Used with a negative weight."""
    asset = env.scene[asset_cfg.name]
    pos_w, _ = _target_pose_w(env, command_name, asset_cfg)
    ee_w = t(asset.data.body_pos_w)[:, asset_cfg.body_ids[0]]
    return torch.norm(ee_w - pos_w, dim=-1)


def ee_position_tanh(env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """1 - tanh(d / std): close to 1 only when really close. Gives a sharp 'last centimeter' signal."""
    return 1.0 - torch.tanh(ee_position_error(env, command_name, asset_cfg) / std)


def ee_orientation_error(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Angle (rad) between the end-effector orientation and the target orientation."""
    asset = env.scene[asset_cfg.name]
    _, quat_w = _target_pose_w(env, command_name, asset_cfg)
    ee_quat_w = t(asset.data.body_quat_w)[:, asset_cfg.body_ids[0]]
    return quat_error_magnitude(ee_quat_w, quat_w)


def pose_command_wxyz(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """The target pose command as the policy sees it: position (3) + quaternion in (w, x, y, z) order.

    Isaac Lab 3.0 switched its quaternions to (x, y, z, w). The reach policy and the real-robot code
    (policy_io.build_reach_obs) use (w, x, y, z), so the observation is pinned to that order on every version.
    """
    cmd = env.command_manager.get_command(command_name)
    return torch.cat([cmd[:, :3], to_wxyz(cmd[:, 3:7])], dim=-1)
