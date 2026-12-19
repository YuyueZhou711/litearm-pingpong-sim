"""Lob rally on the reBot B601-RS with the face-up printed paddle (spec.RETURN, docs/demo3_table_tennis.md). One
incoming ball per episode: the player's lob from 1.5-2 m in front (drag, Magnus, random spin, 0.5-0.8 s flight); the
paddle, tilted toward the player, meets it with an upward stroke and sends it back on a lob.

Actor observation, 25 dims, order matters (the deploy builds the same vector):
    joint_pos_rel as read by the encoders(6) | joint_vel(6) | ball p(3), v(3), seen(1) from the side D435i | last_action(6)
Critic (training only): true joints, true ball (p, v), paddle pose, hit flag + spin + air parameters, hidden joint
zero errors, last action.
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
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from rebot_lab import mdp, spec
from rebot_lab.assets import make_b601_rs_cfg
from rebot_lab.compat import ISAACLAB3

R = spec.RETURN
B = spec.BOUNCE
PADDLE = SceneEntityCfg("robot", body_names=[spec.PADDLE_LINK])
BALL = SceneEntityCfg("ball")
# effective restitution = LOSS * (e_ball + e_paddle) / 2 after PhysX's tensor-API material writes (bounce task notes)
_E_P, _LOSS = B.PADDLE_NOMINAL_RESTITUTION, B.PHYSX_RESTITUTION_LOSS
BALL_NOMINAL_RESTITUTION = tuple(min(1.0, 2.0 * e / _LOSS - _E_P) for e in R.BALL_RESTITUTION)


@configclass
class ReturnSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(physics_material=RigidBodyMaterialCfg(restitution=0.8, restitution_combine_mode="max")),
    )
    robot: ArticulationCfg = make_b601_rs_cfg(spec.RETURN_URDF, R.DEFAULT_JOINT_POS).replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.75, 0.05, 0.5)),
        spawn=sim_utils.SphereCfg(
            radius=R.BALL_RADIUS,
            mass_props=MassPropertiesCfg(mass=R.BALL_MASS),
            rigid_props=RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_depenetration_velocity=10.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                linear_damping=0.0,  # drag: mdp.BallAeroAction (quadratic + Magnus)
                angular_damping=0.0,
                disable_gravity=False,
            ),
            # large contact offset: the solver sees the paddle coming before the 4-7 m/s impact (no CCD on GPU)
            collision_props=CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.03, rest_offset=0.0),
            physics_material=RigidBodyMaterialCfg(
                static_friction=0.3, dynamic_friction=0.3, restitution=0.85,
                friction_combine_mode="average", restitution_combine_mode="max",
            ),
            visual_material=PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
        ),
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0))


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
        target_bias_std=tuple(float(x) for x in R.TARGET_BIAS_STD),
        max_target_rate=R.MAX_TARGET_RATE,
        friction_c=tuple(float(x) for x in spec.JOINT_FRICTION_C),
        friction_v=tuple(float(x) for x in spec.JOINT_FRICTION_V),
        friction_scale_range=R.FRICTION_SCALE,
    )
    ball_aero = mdp.BallAeroActionCfg(asset_name="ball")  # 0-dim: air forces every physics step


def _camera():
    """The side D435i's left infrared camera from the extrinsic calibration (None: fall back to the x / z box)."""
    import json

    f = spec.PROJECT_ROOT / "logs" / "calib" / "cams_to_base.json"
    if not f.exists():
        return None
    ir = json.loads(f.read_text())["d435"]["ir1"]
    K = ir["K"]
    return {"R": ir["R_cam_from_base"], "t": ir["t_cam_from_base"], "fx": K[0][0], "fy": K[1][1], "cx": K[0][2],
            "cy": K[1][2], "B": ir["baseline_m"], "W": 848, "H": 480}


_BALL_OBS = {
    "cam": _camera(), "margin_px": (10.0, 40.0),
    "latency_range": R.OBS_LATENCY_STEPS, "dropout_max": R.OBS_DROPOUT_MAX, "vis_x": (1.3, 1.3), "vis_z": (0.0, 2.0),
    "meas_std": R.OBS_MEAS_STD, "bias_std": R.OBS_BIAS_STD, "q_acc": R.OBS_Q_ACC, "g": 9.6, "ready_face": R.READY_FACE,
    "v_prior": R.OBS_V_PRIOR, "v_prior_std": R.OBS_V_PRIOR_STD,
    "noise_scale": R.OBS_NOISE_SCALE, "view_wide_prob": R.VIEW_WIDE_PROB, "view_wide_x": R.VIEW_WIDE_X,
    "view_wide_z": R.VIEW_WIDE_Z, "outlier_prob": R.OBS_OUTLIER_PROB, "outlier_mag": R.OBS_OUTLIER_MAG, "gate": R.OBS_GATE,
}


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel_believed, params={"action_name": "arm_action"},
                            noise=Unoise(n_min=-B.NOISE_JOINT_POS, n_max=B.NOISE_JOINT_POS))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-spec.BOUNCE_V5.NOISE_JOINT_VEL,
                                                                 n_max=spec.BOUNCE_V5.NOISE_JOINT_VEL))
        ball = ObsTerm(func=mdp.ReturnBallObservation, params=_BALL_OBS)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        ball_pos = ObsTerm(func=mdp.ball_pos_b)
        ball_vel = ObsTerm(func=mdp.ball_vel_b)
        paddle_pos = ObsTerm(func=mdp.paddle_pos_b, params={"paddle_cfg": PADDLE})
        paddle_normal = ObsTerm(func=mdp.paddle_normal_b, params={"paddle_cfg": PADDLE})
        flags = ObsTerm(func=mdp.tt_flags)
        bias = ObsTerm(func=mdp.hidden_bias, params={"action_name": "arm_action"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset, mode="reset",
        params={"position_range": (-R.RESET_JOINT_RANGE, R.RESET_JOINT_RANGE), "velocity_range": (0.0, 0.0)},
    )
    reset_ball = EventTerm(
        func=mdp.reset_incoming_ball, mode="reset",
        params={"ready_face": R.READY_FACE, "spawn_x": R.SPAWN_X, "spawn_y": R.SPAWN_Y, "spawn_dz": R.SPAWN_DZ,
                "flight_t": R.FLIGHT_T, "aim_dy": R.AIM_DY, "aim_dz": R.AIM_DZ, "spin_max": R.SPIN_MAX,
                "drag_k": R.DRAG_K, "magnus_k": R.MAGNUS_K, "gravity_eff": R.GRAVITY_EFF, "ball_cfg": BALL},
    )
    paddle_material = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={"asset_cfg": PADDLE, "static_friction_range": R.PADDLE_FRICTION, "dynamic_friction_range": R.PADDLE_FRICTION,
                "restitution_range": (_E_P, _E_P), "num_buckets": 16},
    )
    ball_material = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={"asset_cfg": BALL, "static_friction_range": (0.2, 0.5), "dynamic_friction_range": (0.2, 0.5),
                "restitution_range": BALL_NOMINAL_RESTITUTION, "num_buckets": 64},
    )
    ball_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": BALL, "mass_distribution_params": R.BALL_MASS_SCALE, "operation": "scale"},
    )
    paddle_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": PADDLE, "mass_distribution_params": (0.85, 1.15), "operation": "scale"},
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "stiffness_distribution_params": (0.8, 1.2),
                "damping_distribution_params": (0.8, 1.2), "operation": "scale"},
    )
    joint_armature = EventTerm(
        func=mdp.randomize_joint_parameters, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "armature_distribution_params": (0.5, 2.0),
                "operation": "scale"},
    )


@configclass
class RewardsCfg:
    hit = RewTerm(func=mdp.tt_hit, weight=50.0)  # x 0.02 s = +1
    returned = RewTerm(func=mdp.tt_return, weight=250.0)  # x 0.02 s = up to +5 (near the player's chest)
    miss = RewTerm(func=mdp.tt_miss, weight=-50.0)  # -1
    stroke = RewTerm(func=mdp.tt_stroke, weight=25.0, params={"v_max": R.STROKE_V_MAX})  # up to +0.5 at the hit
    reach_out = RewTerm(func=mdp.tt_reach_out, weight=-25.0,
                        params={"ready_x": R.READY_FACE[0], "slack": R.REACH_SLACK})  # down to -0.5
    track = RewTerm(func=mdp.tt_track, weight=1.0, params={"paddle_cfg": PADDLE, "std": 0.04})
    face = RewTerm(func=mdp.tt_face, weight=1.0, params={"paddle_cfg": PADDLE, "target": R.TARGET})
    pose = RewTerm(func=mdp.joint_pose_l1, weight=-0.2, params={"home": tuple(float(x) for x in R.DEFAULT_JOINT_POS)})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    # gentle (the TCP bases) and frontal
    paddle_acc = RewTerm(func=mdp.tt_paddle_acc, weight=-0.1, params={"paddle_cfg": PADDLE, "a_free": R.PADDLE_ACC_FREE})
    # no corner pose, calm after the ball is gone
    recover = RewTerm(func=mdp.tt_recover, weight=-2.0, params={"home": tuple(float(x) for x in R.DEFAULT_JOINT_POS)})
    window_margin = RewTerm(func=mdp.joint_window_margin, weight=-1.0,
                            params={"limits": R.JOINT_LIMITS.tolist(), "frac": R.WINDOW_MARGIN})
    raw_excess = RewTerm(func=mdp.raw_action_excess, weight=-0.1)
    joint_vel_soft = RewTerm(func=mdp.joint_vel_soft, weight=-0.5, params={"limit": R.JOINT_VEL_SOFT})
    lateral = RewTerm(func=mdp.tt_lateral, weight=-1.0,
                      params={"paddle_cfg": PADDLE, "ready_y": R.READY_FACE[1], "slack": R.LATERAL_SLACK})
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-3, params={"asset_cfg": SceneEntityCfg("robot")})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    judged = DoneTerm(
        func=mdp.TableTennisJudge,
        params={"paddle_cfg": PADDLE, "radius": R.BALL_RADIUS, "paddle_radius": R.PADDLE_RADIUS, "target": R.TARGET,
                "target_std": R.TARGET_STD, "post_s": R.POST_EVENT_S},
    )


@configclass
class ReturnEnvCfg(ManagerBasedRLEnvCfg):
    scene: ReturnSceneCfg = ReturnSceneCfg(num_envs=4096, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.sim.dt = spec.SIM_DT
        self.decimation = spec.DECIMATION
        self.sim.render_interval = self.decimation
        self.episode_length_s = R.EPISODE_S
        physx = dict(
            bounce_threshold_velocity=0.01,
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
        self.viewer.eye = (1.8, -1.2, 1.0)
        self.viewer.lookat = (0.8, 0.05, 0.45)
        self.viewer.origin_type = "env"


@configclass
class ReturnEnvCfg_PLAY(ReturnEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
