"""Catch-and-balance with the printed paddle on the reBot B601-RS.

A ball is dropped from 10-30 cm above the paddle (+-4 cm off center). Training uses the full loop latency (camera
0-80 ms, command 0-30 ms), tracker noise, dropouts and calibration bias (spec.CATCH). The arm must absorb the bounces
and keep the ball resting on the face, near the center, for the whole episode. It must not bounce the ball actively.

Everything the robot sees and does is the same as in the bounce task (24-dim observation, EMA joint targets,
MIT PD), so the same deploy chain runs this policy. What changes:
  * reset: drop height / offset (spec.CATCH)
  * rewards: ball resting at the center (goal), ball centered, ball height and speed relative to the paddle
    (penalties: bounces must die out, the ball must not roll), plus the usual smoothness terms
  * a constant random joint-target offset per episode (spec.CATCH.TARGET_BIAS_STD): the real arm's static
    errors (joint friction, gravity model) are sub-degree, and a sub-degree tilt already rolls the ball off
"""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from rebot_lab import mdp, spec
from rebot_lab.tasks.bounce.bounce_env_cfg import PADDLE, PADDLE_HOME, BounceEnvCfg

C = spec.CATCH


@configclass
class CatchRewardsCfg:
    alive = RewTerm(func=mdp.is_alive, weight=1.0)
    # goal: ball resting near the face center (x 0.02 s per step -> up to +3 per second)
    rest_centered = RewTerm(
        func=mdp.ball_rest_centered, weight=3.0,
        params={"std": 0.03, "radius": C.BALL_RADIUS, "rest_height": C.REST_HEIGHT, "rest_speed": C.REST_SPEED,
                "paddle_cfg": PADDLE},
    )
    centered = RewTerm(func=mdp.ball_centered, weight=1.0, params={"std": 0.04, "paddle_cfg": PADDLE})
    # bounces must die out (no active bouncing) and the ball must not roll
    height = RewTerm(
        func=mdp.ball_height_above_face, weight=-3.0,
        params={"radius": C.BALL_RADIUS, "max_height": 0.35, "paddle_cfg": PADDLE},
    )
    ball_speed = RewTerm(func=mdp.ball_speed_rel_paddle, weight=-0.5, params={"paddle_cfg": PADDLE})
    tilt = RewTerm(func=mdp.paddle_tilt, weight=-0.5, params={"paddle_cfg": PADDLE})
    # anchor the arm to the home pose: without it the policy caught the ball but parked the paddle 13 cm low and
    # sideways in a twisted pose with joint5 pinned at its window limit
    drift = RewTerm(func=mdp.paddle_drift, weight=-4.0, params={"home": PADDLE_HOME, "paddle_cfg": PADDLE})
    pose = RewTerm(func=mdp.joint_deviation_l1, weight=-0.3)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-3)
    dropped = RewTerm(func=mdp.is_terminated, weight=-100.0)  # x 0.02 s = -2 when the ball is lost


@configclass
class CatchEnvCfg(BounceEnvCfg):
    rewards: CatchRewardsCfg = CatchRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = C.EPISODE_S
        # drop point: SPAWN_HEIGHT above the face center, randomized by the reset event below
        self.scene.ball.init_state.pos = (PADDLE_HOME[0], PADDLE_HOME[1], PADDLE_HOME[2] + C.BALL_RADIUS + C.SPAWN_HEIGHT)
        lo, hi = C.SPAWN_HEIGHT_RANGE
        xy = C.SPAWN_XY_RANGE
        self.events.reset_ball.params["pose_range"] = {
            "x": (-xy, xy), "y": (-xy, xy), "z": (lo - C.SPAWN_HEIGHT, hi - C.SPAWN_HEIGHT),
        }
        self.events.reset_ball.params["velocity_range"] = {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.2, 0.0)}
        # small random kicks to the ball: also hit a ball resting on the paddle (air flow, vibration, spin)
        self.events.ball_push.params["velocity_range"] = {"x": (-0.03, 0.03), "y": (-0.03, 0.03)}
        self.actions.arm_action.target_bias_std = C.TARGET_BIAS_STD
        # camera -> policy latency / noise / dropout / calibration bias, and policy -> motor latency (spec.CATCH)
        self.observations.policy.ball.params = {
            "delay_range": C.BALL_OBS_DELAY_STEPS,
            "pos_noise_std": C.BALL_POS_NOISE,
            "vel_noise_std": C.BALL_VEL_NOISE,
            "dropout_prob": C.BALL_OBS_DROPOUT,
            "pos_bias_std": C.BALL_POS_BIAS_STD,
        }
        self.actions.arm_action.delay_range = C.ACTION_DELAY_STEPS


@configclass
class CatchEnvCfg_PLAY(CatchEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.ball_push = None
