"""Ping-pong bouncing with the printed paddle on the reBot B601-RS (base task).

The policy sees the ball state from the simulator (with a little noise). The later configs (bounce_v5_env_cfg.py)
change the ball observation and the randomization ranges.

Actor (policy) observation, 24 dims, order matters (real-robot deploy must build the same vector):
    joint_pos_rel(6) | joint_vel(6) | ball pos in base frame(3) | ball vel in base frame(3) | last_action(6)
Critic observation (training only, "asymmetric actor-critic"): exact ball state + paddle pose.

Reward weights are a first guess: Isaac Lab multiplies every reward by the step time (0.02 s), so an
event reward that should be worth +1 per hit needs weight 50.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.schemas.schemas_cfg import CollisionPropertiesCfg, MassPropertiesCfg, RigidBodyPropertiesCfg
from isaaclab.sim.spawners.materials import PreviewSurfaceCfg, RigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise  # additive by default (2.x alias: AdditiveUniformNoiseCfg)

from rebot_lab import mdp, spec
from rebot_lab.compat import ISAACLAB3
from rebot_lab.assets import make_b601_rs_cfg
from rebot_lab.urdf_fk import UrdfChain

# B = spec.BOUNCE; PADDLE = the "paddle" link (origin at the face center, +z = face normal)
B = spec.BOUNCE
PADDLE = SceneEntityCfg("robot", body_names=[spec.PADDLE_LINK])
BALL = SceneEntityCfg("ball")

# paddle face center at the home pose, robot base frame (numpy FK of the same URDF)
_T_home = UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK).fk(B.DEFAULT_JOINT_POS)
PADDLE_HOME = tuple(float(v) for v in _T_home[:3, 3])
BALL_SPAWN = (PADDLE_HOME[0], PADDLE_HOME[1], PADDLE_HOME[2] + B.BALL_RADIUS + B.SPAWN_HEIGHT)
PADDLE_RADIUS = 0.075
# nominal ball restitution range that gives the wanted EFFECTIVE range (spec.BOUNCE.BALL_RESTITUTION):
#   effective = LOSS * (e_ball + e_paddle) / 2   (PhysX "average" combine after tensor-API writes)
_E_P, _LOSS = B.PADDLE_NOMINAL_RESTITUTION, B.PHYSX_RESTITUTION_LOSS
BALL_NOMINAL_RESTITUTION = tuple(min(1.0, 2.0 * e / _LOSS - _E_P) for e in B.BALL_RESTITUTION)


# scene
@configclass
class BounceSceneCfg(InteractiveSceneCfg):
    # everything under {ENV_REGEX_NS} is cloned per env, the ground and the light are shared
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(physics_material=RigidBodyMaterialCfg(restitution=0.8, restitution_combine_mode="max")),
    )
    # arm from the paddle URDF (motors: assets.py), initial joints = bounce home pose (face level, ~0.44 m ahead, ~0.36 m high)
    robot: ArticulationCfg = make_b601_rs_cfg(spec.BOUNCE_URDF, B.DEFAULT_JOINT_POS).replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )
    # ball: 2 cm radius, 2.7 g rigid body; linear_damping stands in for air drag; restitution and friction are
    # randomized in EventCfg (the 0.85 here is overwritten at startup)
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        init_state=RigidObjectCfg.InitialStateCfg(pos=BALL_SPAWN, lin_vel=(0.0, 0.0, 0.0)),  # rot: identity (wxyz/xyzw differ)
        spawn=sim_utils.SphereCfg(
            radius=B.BALL_RADIUS,
            mass_props=MassPropertiesCfg(mass=B.BALL_MASS),
            rigid_props=RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_depenetration_velocity=10.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                linear_damping=B.BALL_LINEAR_DAMPING,
                disable_gravity=False,
            ),
            collision_props=CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.005, rest_offset=0.0),
            # "max": the ball's restitution wins against the paddle's (default 0) material
            physics_material=RigidBodyMaterialCfg(
                static_friction=0.3, dynamic_friction=0.3, restitution=0.85,
                friction_combine_mode="average", restitution_combine_mode="max",
            ),
            visual_material=PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
        ),
    )
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0)
    )


# actions: same action type as the reach task
@configclass
class ActionsCfg:
    # policy output (about [-1, 1]) -> 6 joint targets: linear map onto the joint window (spec.BOUNCE.JOINT_LIMITS),
    # EMA (alpha 0.3), then a random delay of delay_range physics steps before the PD drive. See mdp/actions.py.
    arm_action = mdp.DelayedEMAJointPositionToLimitsActionCfg(
        asset_name="robot",
        joint_names=list(spec.JOINT_NAMES),
        preserve_order=True,
        scale=1.0,
        rescale_to_limits=True,
        alpha=B.EMA_ALPHA,
        delay_range=B.ACTION_DELAY_STEPS,
    )


# observations
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # actor input, 24 dims in this order: joint_pos (minus home) 6 | joint_vel 6 | ball pos + vel (base frame) 6 |
        # last action 6. Must match the vector built in real/deploy_bounce.py.
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-B.NOISE_JOINT_POS, n_max=B.NOISE_JOINT_POS))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-B.NOISE_JOINT_VEL, n_max=B.NOISE_JOINT_VEL))
        # ball: delayed true state + noise + dropout (later configs use PredictedBallObservation / KalmanBallObservation)
        ball = ObsTerm(
            func=mdp.BallStateObservation,
            params={
                "delay_range": B.BALL_OBS_DELAY_STEPS,
                "pos_noise_std": B.BALL_POS_NOISE,
                "vel_noise_std": B.BALL_VEL_NOISE,
                "dropout_prob": B.BALL_OBS_DROPOUT,
            },
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    # critic input, 30 dims: noiseless ground truth plus paddle position and normal. Training only, so it may use
    # what the robot cannot measure.
    @configclass
    class CriticCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        ball_pos = ObsTerm(func=mdp.ball_pos_b)
        ball_vel = ObsTerm(func=mdp.ball_vel_b)
        paddle_pos = ObsTerm(func=mdp.paddle_pos_b, params={"paddle_cfg": PADDLE})
        paddle_normal = ObsTerm(func=mdp.paddle_normal_b, params={"paddle_cfg": PADDLE})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# events (resets + domain randomization)
@configclass
class EventCfg:
    # mode: startup = once at launch, reset = at every episode start, interval = at random intervals
    # episode start: joints within +-0.05 rad of home
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset, mode="reset",
        params={"position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0)},
    )
    # episode start: ball near SPAWN_HEIGHT above the face, random position and velocity (later configs use
    # mdp.reset_ball_mixture)
    reset_ball = EventTerm(
        func=mdp.reset_root_state_uniform, mode="reset",
        params={
            "pose_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.05, 0.05)},
            "velocity_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.3, 0.1)},
            "asset_cfg": BALL,
        },
    )
    # ball/paddle restitution and friction: the most important sim2real parameter of this task.
    # BOTH materials must be written: after a tensor-API write PhysX averages ball and paddle restitution, and an
    # unset paddle (e = 0) silently halves the bounce. The ball material is drawn from 64 bins.
    paddle_material = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={
            "asset_cfg": PADDLE,
            "static_friction_range": (0.5, 0.5),
            "dynamic_friction_range": (0.5, 0.5),
            "restitution_range": (B.PADDLE_NOMINAL_RESTITUTION, B.PADDLE_NOMINAL_RESTITUTION),
            "num_buckets": 1,
        },
    )
    ball_material = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={
            "asset_cfg": BALL,
            "static_friction_range": (0.2, 0.5),
            "dynamic_friction_range": (0.2, 0.5),
            "restitution_range": BALL_NOMINAL_RESTITUTION,
            "num_buckets": 64,
        },
    )
    # domain randomization: ball mass x0.95-1.05, paddle mass x0.85-1.15, motor PD gains x0.8-1.2 (per episode),
    # rotor inertia x0.5-2
    ball_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": BALL, "mass_distribution_params": (0.95, 1.05), "operation": "scale"},
    )
    paddle_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": PADDLE, "mass_distribution_params": (0.85, 1.15), "operation": "scale"},
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains, mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    joint_armature = EventTerm(
        func=mdp.randomize_joint_parameters, mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "armature_distribution_params": (0.5, 2.0),
            "operation": "scale",
        },
    )
    # small random horizontal velocity kick to the flying ball every 1-3 s: stands in for spin, drag and air flow errors
    ball_push = EventTerm(
        func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(1.0, 3.0),
        params={"velocity_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)}, "asset_cfg": BALL},
    )


# rewards
@configclass
class RewardsCfg:
    # per-step reward = sum(weight * value * 0.02 s). Continuous terms: weight * value = points per second; event
    # terms (1 on the step it happens): weight * 0.02 = points per event.
    alive = RewTerm(func=mdp.is_alive, weight=1.0)  # +1 per second while the ball is alive
    # each bounce is scored at its apex: exp(-((h - TARGET_APEX) / TARGET_APEX_STD)^2), +1 on target. Hits only
    # count above HIT_MIN_UP_SPEED, without that gate the policy dribbles the ball 2 cm high at 8 hits/s.
    apex_event = RewTerm(
        func=mdp.BallApexEvent, weight=50.0,  # x 0.02 s = up to +1 per bounce
        params={"target": B.TARGET_APEX, "std": B.TARGET_APEX_STD, "radius": B.BALL_RADIUS, "paddle_cfg": PADDLE},
    )
    # valid hit (ball sent up faster than HIT_MIN_UP_SPEED): +0.5 each
    hit = RewTerm(
        func=mdp.PaddleHit, weight=25.0,  # x 0.02 s = +0.5 per (high enough) hit
        params={"paddle_cfg": PADDLE, "radius": B.BALL_RADIUS, "paddle_radius": PADDLE_RADIUS,
                "min_up_speed": B.HIT_MIN_UP_SPEED},
    )
    # ball in the air: exp(-(d / 0.05)^2) of its horizontal distance to the face center, up to +1 per second
    over_paddle = RewTerm(
        func=mdp.ball_over_paddle, weight=1.0, params={"std": 0.05, "radius": B.BALL_RADIUS, "paddle_cfg": PADDLE}
    )
    # ball lying on the face: -2 per second, so the policy does not just hold it
    resting = RewTerm(func=mdp.ball_resting, weight=-2.0, params={"radius": B.BALL_RADIUS, "paddle_cfg": PADDLE})
    tilt = RewTerm(func=mdp.paddle_tilt, weight=-1.0, params={"paddle_cfg": PADDLE})  # face tilt: 1 - cos(angle)
    # paddle center distance from home (m): keeps the rally in the middle of the workspace
    drift = RewTerm(func=mdp.paddle_drift, weight=-2.0, params={"home": PADDLE_HOME, "paddle_cfg": PADDLE})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)  # squared difference of consecutive actions
    # squared joint speeds
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-3, params={"asset_cfg": SceneEntityCfg("robot")})
    # 1 on the step the episode ends by a lost ball / out of range (not time-out): -2 once
    dropped = RewTerm(func=mdp.is_terminated, weight=-100.0)  # x 0.02 s = -2 when the ball is lost


@configclass
class TerminationsCfg:
    # any true term ends and resets the env. time_out is not a failure (no dropped penalty, PPO bootstraps from it).
    # ball_dropped: ball center 3 cm below the paddle center, or < 6 cm above the table; ball_out: more than 25 cm
    # horizontally from the paddle home.
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    ball_dropped = DoneTerm(func=mdp.ball_dropped, params={"margin": 0.03, "paddle_cfg": PADDLE})
    ball_out = DoneTerm(func=mdp.ball_out_of_reach, params={"max_dist": 0.25, "home": PADDLE_HOME})


# environment
@configclass
class BounceEnvCfg(ManagerBasedRLEnvCfg):
    # 4096 parallel envs, 1.5 m apart
    scene: BounceSceneCfg = BounceSceneCfg(num_envs=4096, env_spacing=1.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        # physics step 5 ms (200 Hz), policy every 4 steps (50 Hz), episode 10 s
        self.sim.dt = spec.SIM_DT
        self.decimation = spec.DECIMATION  # 50 Hz policy
        self.sim.render_interval = self.decimation
        self.episode_length_s = B.EPISODE_S
        # contact settings that matter for a 2.7 g bouncing ball
        physx = dict(
            bounce_threshold_velocity=0.01,  # PhysX default 0.2-0.5 m/s: slower impacts would not bounce at all
            friction_correlation_distance=0.00625,
            gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
            gpu_total_aggregate_pairs_capacity=16 * 1024,
        )
        if ISAACLAB3:
            from isaaclab_physx.physics import PhysxCfg

            self.sim.physics = PhysxCfg(**physx)
        else:
            for k, v in physx.items():
                setattr(self.sim.physx, k, v)
        self.viewer.eye = (1.1, -0.9, 0.8)
        self.viewer.lookat = (0.36, 0.0, 0.40)
        self.viewer.origin_type = "env"  # camera relative to env 0, not the world origin (between envs)


@configclass
class BounceEnvCfg_PLAY(BounceEnvCfg):
    # play version: 16 envs, no observation noise or ball kicks (for viewing / ONNX export)
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.ball_push = None
