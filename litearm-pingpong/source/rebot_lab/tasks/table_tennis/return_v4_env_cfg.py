"""Lob rally with safe zones (spec.RETURN_V4, docs/demo3_table_tennis.md): the arm plays only the balls whose path crosses the SAFE
hitting zone and never moves the paddle out of the safe motion zone (tools/return_workspace.py); any other ball: stay at
the ready pose. Same observation (25) and action (6) as ReturnEnvCfg; joint window from b601_rs_return_v4.urdf.

Shots (the biggest unknown): a mix of frontal lobs (every height), anywhere in the zone, just outside it and clearly out
of reach; flight 0.35-1.0 s; the player anywhere 1.0-1.4 m in front; the return goes back to where the player is.
"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from rebot_lab import mdp, spec
from rebot_lab.assets import make_b601_rs_cfg

from .return_env_cfg import _BALL_OBS, BALL, PADDLE, ReturnEnvCfg

R4 = spec.RETURN_V4
HOME = tuple(float(x) for x in R4.DEFAULT_JOINT_POS)
READY_NORMAL = (0.5, 0.0, 0.8660)  # the ready face's normal (30 deg toward the player)


@configclass
class ReturnV4EnvCfg(ReturnEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = make_b601_rs_cfg(spec.RETURN_V4_URDF, R4.DEFAULT_JOINT_POS).replace(
            prim_path="{ENV_REGEX_NS}/Robot")
        # shots
        self.events.reset_ball = EventTerm(
            func=mdp.reset_incoming_ball_zone, mode="reset",
            params={"ready_face": R4.READY_FACE, "hit_zone": R4.HIT_ZONE, "mix": R4.SHOT_MIX, "frontal_dy": R4.FRONTAL_DY,
                    "out_near": R4.OUT_NEAR, "out_far": R4.OUT_FAR, "spawn_x": R4.SPAWN_X, "spawn_y": R4.SPAWN_Y,
                    "spawn_dz": R4.SPAWN_DZ, "flight_t": R4.FLIGHT_T, "spin_max": R4.SPIN_MAX, "drag_k": R4.DRAG_K,
                    "magnus_k": R4.MAGNUS_K, "gravity_eff": R4.GRAVITY_EFF, "target_z": R4.TARGET_Z,
                    "ball_offset": R4.BALL_OFFSET, "ball_cfg": BALL},
        )
        # the motion-zone wall on the commands (as the deploy)
        self.actions.arm_action.wall_zone = R4.MOTION_ZONE
        self.actions.arm_action.wall_urdf = str(spec.RETURN_V4_URDF)
        self.actions.arm_action.wall_tip = spec.PADDLE_LINK
        # observations: steeper lobs in the filter's velocity prior; the critic knows the label and the target
        obs = dict(_BALL_OBS)
        obs["v_prior_std"] = R4.OBS_V_PRIOR_STD
        self.observations.policy.ball = ObsTerm(func=mdp.ReturnBallObservation, params=obs)
        self.observations.critic.flags = ObsTerm(func=mdp.tt_flags_v4)
        # rewards
        rw = self.rewards
        rw.reach_out = None  # the zones replace the "not in front of the ready face" and "not sideways" penalties
        rw.lateral = None
        rw.pose.weight = -0.05  # ReturnEnvCfg: -0.2; balls at the side of the zone need the arm to move there
        rw.window_margin.params["limits"] = R4.JOINT_LIMITS.tolist()
        rw.calm = RewTerm(func=mdp.tt_calm, weight=-3.0, params={"home": HOME})
        rw.zone_out = RewTerm(func=mdp.tt_zone_out, weight=-20.0, params={"paddle_cfg": PADDLE, "zone": R4.MOTION_ZONE})
        rw.zone_stop = RewTerm(func=mdp.zone_violation, weight=-100.0,  # x 0.02 s = -2 when the episode is stopped
                               params={"paddle_cfg": PADDLE, "zone": R4.MOTION_ZONE, "stop": R4.MOTION_STOP})
        rw.wall = RewTerm(func=mdp.tt_wall, weight=-2.0)  # a dropped target (pushing through the wall)
        rw.tilt = RewTerm(func=mdp.tt_tilt, weight=-1.0,
                          params={"paddle_cfg": PADDLE, "normal": READY_NORMAL, "free_deg": R4.TILT_FREE_DEG})
        # terminations
        self.terminations.zone_violation = DoneTerm(
            func=mdp.zone_violation, params={"paddle_cfg": PADDLE, "zone": R4.MOTION_ZONE, "stop": R4.MOTION_STOP})


@configclass
class ReturnV4EnvCfg_PLAY(ReturnV4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
