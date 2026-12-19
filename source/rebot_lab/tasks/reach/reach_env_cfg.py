"""Reach task for the reBot B601-RS: move the gripper to a random target pose.

No ball, so this is a cheap way to debug the sim2real pipeline (joint signs, PD gains, latency, deployment code,
safety) before the ping-pong task. It uses the same action type, control rate and actuator model as the ping-pong
policy.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise  # additive by default (2.x alias: AdditiveUniformNoiseCfg)

from rebot_lab import mdp, spec
from rebot_lab.assets import REBOT_B601_RS_CFG

R = spec.REACH
EE = SceneEntityCfg("robot", body_names=[spec.EE_LINK])


# scene: the arm bolted to a table (the ground plane is the table top, z = 0)
@configclass
class ReachSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = REBOT_B601_RS_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0)
    )


# commands: a random target pose for gripper_end, in the robot base frame
@configclass
class CommandsCfg:
    ee_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=spec.EE_LINK,
        resampling_time_range=(R.RESAMPLE_S, R.RESAMPLE_S),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=R.TARGET_X,
            pos_y=R.TARGET_Y,
            pos_z=R.TARGET_Z,
            roll=(R.TARGET_RPY[0], R.TARGET_RPY[0]),
            pitch=(R.TARGET_RPY[1], R.TARGET_RPY[1]),
            yaw=(R.TARGET_RPY[2], R.TARGET_RPY[2]),
        ),
    )


# actions: policy output in [-1, 1] -> joint limits -> EMA smoothing -> (random delay) -> PD
@configclass
class ActionsCfg:
    arm_action = mdp.DelayedEMAJointPositionToLimitsActionCfg(
        asset_name="robot",
        joint_names=list(spec.JOINT_NAMES),
        preserve_order=True,
        scale=1.0,
        rescale_to_limits=True,
        alpha=R.EMA_ALPHA,
        delay_range=R.ACTION_DELAY_STEPS,
    )


# observations (25 dims). The order is the order the real robot must use (rebot_lab.policy_io.build_reach_obs).
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, noise=Unoise(n_min=-R.NOISE_JOINT_POS, n_max=R.NOISE_JOINT_POS)
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, noise=Unoise(n_min=-R.NOISE_JOINT_VEL, n_max=R.NOISE_JOINT_VEL)
        )
        pose_command = ObsTerm(func=mdp.pose_command_wxyz, params={"command_name": "ee_pose"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


# events = domain randomization. Each line is a guess about what may differ on the real arm.
@configclass
class EventCfg:
    # start each episode from a slightly different pose
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.3, 0.3), "velocity_range": (0.0, 0.0)},
    )
    # motor PD is not exactly what the datasheet says
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    # rotor inertia is unknown -> randomize it widely
    joint_armature = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "armature_distribution_params": (0.5, 2.0),
            "operation": "scale",
        },
    )
    # gripper / cables / future paddle mass
    ee_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[spec.EE_LINK]),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )


# rewards
@configclass
class RewardsCfg:
    ee_pos = RewTerm(func=mdp.ee_position_error, weight=-0.2, params={"asset_cfg": EE, "command_name": "ee_pose"})
    ee_pos_fine = RewTerm(
        func=mdp.ee_position_tanh, weight=0.1, params={"asset_cfg": EE, "std": 0.1, "command_name": "ee_pose"}
    )
    ee_ori = RewTerm(func=mdp.ee_orientation_error, weight=-0.1, params={"asset_cfg": EE, "command_name": "ee_pose"})
    # smoothness: start tiny, increase later via the curriculum (first learn to reach, then to be gentle)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": SceneEntityCfg("robot")})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    action_rate = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -0.005, "num_steps": 4500}
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "joint_vel", "weight": -0.001, "num_steps": 4500}
    )


# environment
@configclass
class ReachEnvCfg(ManagerBasedRLEnvCfg):
    scene: ReachSceneCfg = ReachSceneCfg(num_envs=4096, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.sim.dt = spec.SIM_DT
        self.decimation = spec.DECIMATION  # -> 50 Hz policy, same as the real deploy loop
        self.sim.render_interval = self.decimation
        self.episode_length_s = R.EPISODE_S
        self.viewer.eye = (1.2, 1.2, 0.9)
        self.viewer.lookat = (0.3, 0.0, 0.3)


@configclass
class ReachEnvCfg_PLAY(ReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 1.5
        self.observations.policy.enable_corruption = False
