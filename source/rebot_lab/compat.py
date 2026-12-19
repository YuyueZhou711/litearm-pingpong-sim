"""Run the same project code on Isaac Lab 2.3.x (Isaac Sim 5.1) and Isaac Lab 3.0 (Isaac Sim 6.2).

What changed in 3.0 that this project touches:
  * asset data (robot.data.joint_pos, ball.data.root_pos_w, ...) are warp-backed ProxyArray objects:
    `.torch` gives the torch tensor view. `t(x)` works for both versions.
  * quaternions are (x, y, z, w) instead of (w, x, y, z). Everything inside Isaac Lab is consistent, so
    only code that talks to the outside world (our numpy FK, the real-robot observation of the reach task)
    needs `to_wxyz`.
  * joint targets / state writes have explicit `*_index` variants (the old names are deprecated).
  * actuator solver limits are called joint_effort_limit / joint_velocity_limit.
  * PhysX scene settings live in `sim.physics = PhysxCfg(...)` instead of `sim.physx`.
  * the rsl_rl train / play scripts became one CLI (`isaaclab_rl.entrypoints`), rsl-rl 5.x configs use
    separate actor / critic model cfgs.

Safe to import before the Isaac Sim app is launched (it only looks for packages, it does not import them).
"""

from __future__ import annotations

import importlib.util

ISAACLAB3: bool = importlib.util.find_spec("isaaclab_physx") is not None
"""True on Isaac Lab >= 3.0 (the PhysX backend became its own package there)."""

QUAT_XYZW: bool = ISAACLAB3


def t(x):
    """Asset data as a torch tensor on both versions (3.0: ProxyArray.torch, 2.x: already a tensor)."""
    return x.torch if hasattr(x, "torch") else x


def to_wxyz(q):
    """Isaac Lab quaternion(s) -> (w, x, y, z). Works for torch tensors and numpy arrays (last dim = 4)."""
    return q[..., [3, 0, 1, 2]] if QUAT_XYZW else q


def set_joint_position_target(asset, target, joint_ids=None, env_ids=None):
    if hasattr(asset, "set_joint_position_target_index"):
        asset.set_joint_position_target_index(target=target, joint_ids=joint_ids, env_ids=env_ids)
    else:
        asset.set_joint_position_target(target, joint_ids=joint_ids, env_ids=env_ids)


def write_joint_state(asset, pos, vel, env_ids=None):
    if hasattr(asset, "write_joint_position_to_sim_index"):
        asset.write_joint_position_to_sim_index(position=pos, env_ids=env_ids)
        asset.write_joint_velocity_to_sim_index(velocity=vel, env_ids=env_ids)
    else:
        asset.write_joint_state_to_sim(pos, vel, env_ids=env_ids)


def body_masses(asset):
    """(num_envs, num_bodies) masses in kg as a CPU torch tensor."""
    if ISAACLAB3:
        return t(asset.data.body_mass).detach().cpu()
    return asset.root_physx_view.get_masses().detach().cpu()


def physx_view(asset):
    """The asset's PhysX tensor view (3.0: root_view, returns warp arrays; 2.x: root_physx_view, torch)."""
    return asset.root_view if ISAACLAB3 else asset.root_physx_view


def get_materials(asset):
    """(num_envs, num_shapes, 3) static friction / dynamic friction / restitution, CPU torch tensor."""
    mats = physx_view(asset).get_material_properties()
    if ISAACLAB3:
        import warp as wp

        mats = wp.to_torch(mats)
    return mats.clone()


def set_materials(asset, mats, env_ids) -> None:
    import torch

    env_ids = torch.as_tensor(env_ids).cpu()
    if ISAACLAB3:
        import warp as wp

        physx_view(asset).set_material_properties(
            wp.from_torch(mats.contiguous(), dtype=wp.float32), wp.from_torch(env_ids.to(torch.int32), dtype=wp.int32)
        )
    else:
        physx_view(asset).set_material_properties(mats, env_ids)


def write_root_state(asset, state, env_ids=None) -> None:
    """state = (N, 13): position, quaternion (Isaac Lab order), linear velocity, angular velocity."""
    if hasattr(asset, "write_root_pose_to_sim_index"):
        asset.write_root_pose_to_sim_index(root_pose=state[:, :7].contiguous(), env_ids=env_ids)
        asset.write_root_velocity_to_sim_index(root_velocity=state[:, 7:].contiguous(), env_ids=env_ids)
    else:
        asset.write_root_state_to_sim(state, env_ids=env_ids)


def set_body_force_world(asset, forces, body_ids=None) -> None:
    """Force (N, num_bodies, 3) in the WORLD frame at each body's COM, applied every physics step until changed.
    Isaac Lab 3.0: the permanent wrench composer; 2.x: set_external_force_and_torque(is_global=True)."""
    import torch

    torques = torch.zeros_like(forces)
    comp = getattr(asset, "permanent_wrench_composer", None)
    if comp is not None and hasattr(comp, "set_forces_and_torques_index"):
        comp.set_forces_and_torques_index(forces=forces, torques=torques, body_ids=body_ids, is_global=True)
    else:
        asset.set_external_force_and_torque(forces, torques, body_ids=body_ids, is_global=True)
