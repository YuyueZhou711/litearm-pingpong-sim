"""Bounce with the real-setup effects added (v5). Same 24-dim observation, 6-dim EMA joint-target action and base
rewards as BounceEnvCfg. Values: spec.BOUNCE_V5, see docs/05_training.md.

  start      hand drop / toss from 10-45 cm (75 %) or ball put onto the paddle (25 %): the policy launches it
  ball       effective restitution 0.70-0.90 (orange ball on the printed paddle, not measured yet), mass +-10 %,
             random kicks in flight (spin, air)
  robot      command latency 10-45 ms, joint friction 0-1.3 x the identified values, constant target offsets
             (zero / leveling residuals), PD gains +-20 %, rotor inertia x0.5-2, the deploy's target rate cap
  perception remaining ball latency 0-40 ms, 4 mm / 0.08 m/s noise, 5 % dropouts, 6 mm calibration bias
  reward     base + a small J3 torque penalty (J3 runs near its rated torque: heat)

BounceV6..V10 below each inherit the previous config and change one thing; the observation (24) and action (6) stay
the same, so all of them share the deploy code. Values: spec.BOUNCE_V5 ... BOUNCE_V10.
"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from rebot_lab import mdp, spec
from rebot_lab.tasks.bounce.bounce_env_cfg import (
    BALL,
    PADDLE_HOME,
    BounceEnvCfg,
    RewardsCfg,
)

V = spec.BOUNCE_V5
# nominal restitution that gives the wanted effective 0.70-0.90 (same inversion as bounce_env_cfg.py)
_E_P, _LOSS = V.PADDLE_NOMINAL_RESTITUTION, V.PHYSX_RESTITUTION_LOSS
BALL_NOMINAL_RESTITUTION_V5 = tuple(min(1.0, 2.0 * e / _LOSS - _E_P) for e in V.BALL_RESTITUTION)


# base rewards + a squared-torque penalty on J3: it carries most of the gravity load and ran near its rated torque (heat)
@configclass
class BounceV5RewardsCfg(RewardsCfg):
    torque_j3 = RewTerm(
        func=mdp.joint_torques_l2, weight=V.TORQUE_J3_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint3"])},
    )


@configclass
class BounceV5EnvCfg(BounceEnvCfg):
    rewards: BounceV5RewardsCfg = BounceV5RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = V.EPISODE_S  # 12 s (600 steps)
        # start: joint reset range +-0.02 rad; ball start is a mix (mdp.reset_ball_mixture): 75 % hand drop (10-45 cm above
        # the face), 25 % put onto the paddle (3-6 cm drop, the policy has to launch it)
        ev = self.events
        ev.reset_robot_joints.params["position_range"] = (-V.RESET_JOINT_RANGE, V.RESET_JOINT_RANGE)
        ev.reset_ball = EventTerm(
            func=mdp.reset_ball_mixture, mode="reset",
            params={
                "home": PADDLE_HOME, "radius": V.BALL_RADIUS, "high_range": V.SPAWN_HIGH_RANGE,
                "low_range": V.SPAWN_LOW_RANGE, "low_prob": V.SPAWN_LOW_PROB, "xy_range": V.SPAWN_XY_RANGE,
                "vel_xy": V.SPAWN_VEL_XY, "vel_z": V.SPAWN_VEL_Z, "ball_cfg": BALL,
            },
        )
        # ball: effective restitution 0.70-0.90, mass x0.9-1.1, random kicks in flight up to +-0.1 m/s per axis
        ev.ball_material.params["restitution_range"] = BALL_NOMINAL_RESTITUTION_V5
        ev.ball_mass.params["mass_distribution_params"] = V.BALL_MASS_SCALE
        p = V.BALL_PUSH_VEL
        ev.ball_push.params["velocity_range"] = {"x": (-p, p), "y": (-p, p), "z": (-p, p)}
        # actions (mdp/actions.py): command delay 2-9 physics steps (10-45 ms), constant per-episode joint bias (std
        # 0.01 rad ~ 0.6 deg, zero / leveling residual), target rate cap 6 rad/s (as the real driver), joint friction =
        # identified values x 0-1.3 (Coulomb + viscous)
        act = self.actions.arm_action
        act.delay_range = V.ACTION_DELAY_STEPS
        act.target_bias_std = V.TARGET_BIAS_STD
        act.max_target_rate = V.MAX_TARGET_RATE
        act.friction_c = tuple(float(x) for x in spec.JOINT_FRICTION_C)
        act.friction_v = tuple(float(x) for x in spec.JOINT_FRICTION_V)
        act.friction_scale_range = V.FRICTION_SCALE
        # joint velocity noise +-0.2 rad/s (the real velocity is a finite difference); ball: remaining delay 0-2 policy
        # steps (0-40 ms), position noise 4 mm, velocity noise 0.08 m/s, 5 % dropouts (hold last), constant 6 mm bias
        # per episode (camera calibration error)
        pol = self.observations.policy
        pol.joint_vel.noise.n_min, pol.joint_vel.noise.n_max = -V.NOISE_JOINT_VEL, V.NOISE_JOINT_VEL
        pol.ball.params = {
            "delay_range": V.BALL_OBS_DELAY_STEPS,
            "pos_noise_std": V.BALL_POS_NOISE,
            "vel_noise_std": V.BALL_VEL_NOISE,
            "dropout_prob": V.BALL_OBS_DROPOUT,
            "pos_bias_std": V.BALL_POS_BIAS_STD,
        }


@configclass
class BounceV5EnvCfg_PLAY(BounceV5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.ball_push = None


# v6: base rewards (not the J3 torque term) + L1 joint deviation from home (spec.BOUNCE_V6)
W = spec.BOUNCE_V6


# pose penalty -0.5 * sum|q - q_home|: without it the policy bounces from a reconfigured arm (base yaw + counter-rotating
# wrist), which is violent on the real arm and leaves the wrist no margin
@configclass
class BounceV6RewardsCfg(RewardsCfg):
    pose = RewTerm(func=mdp.joint_deviation_l1, weight=W.POSE_WEIGHT)


@configclass
class BounceV6EnvCfg(BounceV5EnvCfg):
    rewards: BounceV6RewardsCfg = BounceV6RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_rate.weight = W.ACTION_RATE_WEIGHT  # -0.02 (base: -0.01)


@configclass
class BounceV6EnvCfg_PLAY(BounceV6EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.ball_push = None


# v7: also launch a ball that lies still on the face (spec.BOUNCE_V7)
X = spec.BOUNCE_V7


@configclass
class BounceV7EnvCfg(BounceV6EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # low_prob / rest_prob are fractions of ALL episodes: rest is drawn among the non-low ones
        # start mix: 30 % ball resting on the face (zero velocity, +-4 cm, arm within +-0.03 rad of home, ball placed from
        # the FK of that pose), 15 % small drop onto the paddle, 55 % hand drop
        prm = self.events.reset_ball.params
        prm["low_prob"] = X.SPAWN_LOW_PROB
        prm["rest_prob"] = X.SPAWN_REST_PROB / (1.0 - X.SPAWN_LOW_PROB)
        prm["rest_xy"] = X.SPAWN_REST_XY
        prm["rest_joint_range"] = X.REST_JOINT_RANGE
        prm["urdf"] = str(spec.BOUNCE_URDF)
        prm["tip"] = spec.PADDLE_LINK
        prm["joint_names"] = tuple(spec.JOINT_NAMES)


# v8: ball observation as the real pipeline delivers it (spec.BOUNCE_V8, mdp.PredictedBallObservation)
Y = spec.BOUNCE_V8


@configclass
class BounceV8EnvCfg(BounceV7EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm
        from rebot_lab.tasks.bounce.bounce_env_cfg import PADDLE

        # mimics the real BallEKF: newest measurement is 0-3 policy steps (0-60 ms) old, per-episode frame loss 0-40 %,
        # predicted to now with gravity + paddle reflection (nominal restitution 0.82); right after an impact the
        # prediction is a guess, as on the robot
        self.observations.policy.ball = ObsTerm(
            func=mdp.PredictedBallObservation,
            params={
                "paddle_cfg": PADDLE,
                "latency_range": Y.OBS_LATENCY_STEPS,
                "dropout_max": Y.OBS_DROPOUT_MAX,
                "max_age": Y.OBS_MAX_AGE,
                "e_nom": Y.EKF_RESTITUTION,
                "radius": Y.BALL_RADIUS,
                "pos_noise_std": Y.BALL_POS_NOISE,
                "vel_noise_std": Y.BALL_VEL_NOISE,
                "pos_bias_std": Y.BALL_POS_BIAS_STD,
            },
        )


# v9: Kalman-filtered ball estimate (spec.BOUNCE_V9, mdp.KalmanBallObservation)
Z = spec.BOUNCE_V9


@configclass
class BounceV9EnvCfg(BounceV8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm
        from rebot_lab.tasks.bounce.bounce_env_cfg import PADDLE

        # two noisy position frames per policy step (~100 fps), each lost with a per-episode probability of 0-60 %, go
        # into a small Kalman filter that is predicted to now. Velocity converges over several frames, as in the real BallEKF.
        self.observations.policy.ball = ObsTerm(
            func=mdp.KalmanBallObservation,
            params={
                "paddle_cfg": PADDLE,
                "latency_range": Z.OBS_LATENCY_STEPS,
                "dropout_max": Z.OBS_DROPOUT_MAX,
                "e_nom": Z.EKF_RESTITUTION,
                "radius": Z.BALL_RADIUS,
                "meas_std": Z.OBS_MEAS_STD,
                "q_acc": Z.OBS_Q_ACC,
                "impact_vel_std": Z.OBS_IMPACT_VEL_STD,
                "pos_noise_std": Z.OBS_EXTRA_POS_NOISE,
                "vel_noise_std": Z.OBS_EXTRA_VEL_NOISE,
                "pos_bias_std": Z.BALL_POS_BIAS_STD,
            },
        )


# v10: hidden paddle tilt (spec.BOUNCE_V10, mdp.joint_pos_rel_believed)
W10 = spec.BOUNCE_V10


@configclass
class BounceV10EnvCfg(BounceV9EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm
        from isaaclab.utils.noise import UniformNoiseCfg as Unoise

        # larger joint zero errors b (wrist J4/J6: 0.026 rad ~ 1.5 deg), hidden from the policy: the motor reaches
        # target + b (mdp/actions.py), the policy reads q - b (mdp.joint_pos_rel_believed), so the real face orientation
        # differs from what it believes, like an unknown true level on the robot
        self.actions.arm_action.target_bias_std = tuple(float(x) for x in W10.TARGET_BIAS_STD)
        n = W10.NOISE_JOINT_POS
        self.observations.policy.joint_pos = ObsTerm(func=mdp.joint_pos_rel_believed, params={"action_name": "arm_action"},
                                                     noise=Unoise(n_min=-n, n_max=n))
