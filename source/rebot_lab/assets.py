"""Isaac Lab articulation config for the reBot B601-RS (RobStride motors).

Import only after the Isaac Sim app has been launched.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from . import spec
from .compat import ISAACLAB3


def _per_joint(values, idx) -> dict[str, float]:
    return {spec.JOINT_NAMES[i]: float(values[i]) for i in idx}


_RS06 = (0, 1, 2)  # joint1-3
_RS00 = (3, 4, 5)  # joint4-6
# solver-side torque / speed clamps: renamed in Isaac Lab 3.0 (same meaning)
_EFFORT_KEY, _VEL_KEY = ("joint_effort_limit", "joint_velocity_limit") if ISAACLAB3 else ("effort_limit_sim", "velocity_limit_sim")


def _actuator(expr: str, idx) -> ImplicitActuatorCfg:
    return ImplicitActuatorCfg(
        joint_names_expr=[expr],
        stiffness=_per_joint(spec.MIT_KP, idx),
        damping=_per_joint(spec.MIT_KD, idx),
        armature=_per_joint(spec.ARMATURE, idx),
        friction=0.0,
        **{_EFFORT_KEY: _per_joint(spec.EFFORT_LIMIT, idx), _VEL_KEY: _per_joint(spec.VELOCITY_LIMIT_SIM, idx)},
    )


def make_b601_rs_cfg(urdf_path=spec.REACH_URDF, default_joint_pos=spec.REACH.DEFAULT_JOINT_POS) -> ArticulationCfg:
    """B601-RS spawned straight from the URDF (Isaac Lab converts it to USD on first use and caches it).

    The actuators reproduce the motor-side MIT controller: tau = kp*(q_des-q) + kd*(0-dq), saturated at
    the motor peak torque. kp/kd are the SDK defaults from spec.py; the real deploy script sends the
    very same kp/kd over CAN.
    """
    spawn = sim_utils.UrdfFileCfg(
        asset_path=str(urdf_path),
        # Isaac Lab 3.0's URDF importer anchors its fix_base joint to the robot's own Xform, and every cloned
        # env then gets pulled onto env 0. There the base is fixed by Isaac Lab instead (fix_root_link below).
        fix_base=not ISAACLAB3,
        merge_fixed_joints=False,  # keep gripper_end as its own body: it is our end-effector frame
        self_collision=False,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    )
    if ISAACLAB3:
        # 3.0 schema fragments + spawner-level fix_root_link: the PhysX manager then creates one world joint per
        # cloned env (the legacy cfg route fails to move the root's Newton attributes off the referenced asset)
        from isaaclab_physx.sim.schemas import PhysxArticulationCfg

        spawn.articulation_props = [
            PhysxArticulationCfg(enabled_self_collisions=False, solver_position_iteration_count=8,
                                 solver_velocity_iteration_count=0)
        ]
        spawn.fix_root_link = True
    else:
        spawn.make_instanceable = True  # 3.0: always instanceable, the field is ignored
    return ArticulationCfg(
        spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos={name: float(v) for name, v in zip(spec.JOINT_NAMES, default_joint_pos)},
            joint_vel={name: 0.0 for name in spec.JOINT_NAMES},
        ),
        actuators={"rs06": _actuator("joint[1-3]", _RS06), "rs00": _actuator("joint[4-6]", _RS00)},
        soft_joint_pos_limit_factor=1.0,  # action rescaling must use exactly the URDF (= spec) limits
    )


REBOT_B601_RS_CFG = make_b601_rs_cfg()
