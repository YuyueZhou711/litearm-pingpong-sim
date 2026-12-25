"""Headless LiteArm SE tasks for Isaac Lab 3.0, using its native Newton builder."""

from __future__ import annotations

import mujoco_warp as mjw
import newton
import numpy as np
import torch
import warp as wp

from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonBuilderCfg, NewtonCfg

from .. import litearm as arm
from .. import spec
from ..ball_mjcf import BALL_DAMPING, BALL_STIFFNESS, PHYSICS_DT
from ..carry import frame_from_normal
from ..litearm_mjcf import build_spec
from .bounce.agents.rsl_rl_ppo_cfg import BouncePPORunnerCfg, RslRlMLPModelCfg
from .table_tennis.agents.rsl_rl_ppo_cfg import ReturnPPORunnerCfg

BALL = spec.BOUNCE
STEPS = round(spec.CONTROL_DT / PHYSICS_DT)


@configclass
class LiteBounceCfg(DirectRLEnvCfg):
    seed = 42
    decimation = STEPS
    episode_length_s = 16.0
    action_space = 7
    observation_space = 27
    state_space = 75
    rally = False
    randomize = True
    curriculum = True
    curriculum_warmup_steps = 300 * 24   # iters 0..300: easy/moderate base difficulty
    curriculum_ramp_steps = 1500 * 24    # iters 300..1800: smooth ramp to 100% full Sim2Real DR
    target_rate = arm.MAX_SPEED
    target_rate_min = 0.80               # per-episode slew-rate DR [0.80, 1.00] rad/s (covers 0.85 & 1.0 deploy)
    arm_meshes = True

    # Initial ball & joint distribution (easy -> hard over curriculum).
    spawn_xy_easy = 0.04                 # m
    spawn_xy_hard = 0.08                 # m (+-8 cm covers eccentric real hand drops)
    spawn_vxy_easy = 0.08                # m/s
    spawn_vxy_hard = 0.28                # m/s (covers real hand tosses up to ~0.29 m/s)
    spawn_z_range = (0.10, 0.45)         # m above paddle face
    spawn_vz_range = (-0.50, 0.15)       # m/s
    low_spawn_prob = 0.12                # fraction starting with a short 3..6 cm drop
    rest_spawn_prob = 0.20               # fraction starting resting on the paddle face
    rest_spawn_xy = 0.04                 # m
    reset_joint_easy = 0.01              # rad around ready
    reset_joint_hard = 0.03              # rad around ready

    # Sim2Real perception: closed-loop GPU BallEKF (2 frames / 20 ms ~ 100 Hz) + anisotropic stereo ray noise.
    use_ekf_obs = True
    cam_pos_nominal = (0.862, -0.217, 0.456)  # calibrated D435i position in base frame (m)
    cam_pos_jitter = 0.10                     # per-episode camera position jitter (m)
    ekf_meas_sigma = 0.004                    # m isotropic stereo noise (4 mm)
    ekf_ray_sigma_easy = 0.008                # m along camera viewing ray
    ekf_ray_sigma_hard = 0.020                # m along camera viewing ray (20 mm D435i depth sigma)
    ekf_q_acc = 4.0                           # m/s^2 (matches real BallEKF)
    ekf_impact_vel_std = 0.8                  # m/s (matches real BallEKF)
    ekf_restitution = 0.83                    # nominal EKF restitution (matches real deploy)
    ekf_gravity = 9.59                        # nominal EKF effective gravity (matches real deploy)
    ball_pos_noise = 0.002                    # extra position noise std (m)
    ball_vel_noise = 0.03                     # extra velocity noise std (m/s)
    ball_pos_bias_std = 0.006                 # m constant per-episode camera calibration bias
    obs_delay_max = 3                         # policy steps (0..60 ms visual latency)
    obs_dropout_easy = 0.15                   # per-episode dropout ceiling at curriculum start
    obs_dropout_hard = 0.45                   # per-episode dropout ceiling at full difficulty
    burst_drop_prob = 0.02                    # per-step chance of a 3..6 frame occlusion burst

    # Sim2Real actuator, latency & hidden zero-bias randomization.
    joint_pos_noise = 0.003                   # rad std
    joint_vel_noise = 0.12                    # rad/s std
    # Per-joint hidden zero/leveling bias std (rad): larger on pitch/roll-sensitive J4, J6, J7 (~1.4 deg).
    target_bias_std_vec = (0.010, 0.010, 0.010, 0.024, 0.010, 0.024, 0.024)
    target_bias_std = 0.010                   # scalar fallback (used by LiteReturnCfg)
    hidden_bias = True                        # motor sees +bias, policy reads q - bias
    cmd_delay_easy = 1.5                      # policy steps (0..30 ms) at curriculum start
    cmd_delay_max = 4                         # policy steps (0..80 ms continuous) at full difficulty

    # Physics randomization (MJWarp per-world arrays).
    ball_damp_easy = (65.0, 115.0)            # eff_e ~ [0.80, 0.86]
    ball_damp_hard = (40.0, 175.0)            # eff_e ~ [0.72, 0.89]
    ball_friction_range = (0.20, 0.50)
    ball_mass_scale = (0.90, 1.10)
    paddle_mass_scale = (0.85, 1.15)
    kp_scale_delta = 0.20                     # +-20% per joint per episode
    kd_scale_delta = 0.20                     # +-20% per joint per episode
    dof_damping_scale = (0.40, 2.00)          # around nominal 1.0
    dof_armature_scale = (0.50, 2.00)         # around nominal 0.01
    dof_friction_max = (0.45, 0.45, 0.45, 0.45, 0.15, 0.15, 0.15)  # Nm Coulomb frictionloss
    ball_push_interval_s = (1.5, 3.5)         # random in-flight velocity kicks (spin/airflow)
    ball_push_vxy = 0.10                      # m/s
    ball_push_vz = 0.04                       # m/s

    out_of_reach_m = 0.25                     # matches real deploy OUT_OF_REACH_M
    below_paddle_m = 0.10

    scene = InteractiveSceneCfg(num_envs=1024, env_spacing=0.0)
    sim = SimulationCfg(
        dt=PHYSICS_DT, render_interval=STEPS,
        physics=NewtonCfg(num_substeps=1, solver_cfg=MJWarpSolverCfg(
            njmax=96, nconmax=24, iterations=12, ls_iterations=40, integrator="implicitfast", cone="elliptic",
            use_mujoco_contacts=True,
        )),
    )


@configclass
class LiteReturnCfg(LiteBounceCfg):
    episode_length_s = 1.4
    rally = True
    curriculum = False
    use_ekf_obs = False
    observation_space = 28
    state_space = 49
    # Keep original return task randomization for backward compatibility with existing checkpoints.
    ball_pos_noise = BALL.BALL_POS_NOISE
    ball_vel_noise = BALL.BALL_VEL_NOISE
    ball_pos_bias_std = 0.0
    joint_pos_noise = 0.0
    joint_vel_noise = 0.0
    target_bias_std = 0.002
    target_bias_std_vec = (0.002,) * 7
    hidden_bias = False
    obs_delay_max = 1
    cmd_delay_max = 0
    obs_dropout_easy = 0.0
    obs_dropout_hard = 0.0
    burst_drop_prob = 0.0
    rest_spawn_prob = 0.0
    low_spawn_prob = 0.0
    scene = InteractiveSceneCfg(num_envs=64, env_spacing=0.0)


@configclass
class LiteBouncePPO(BouncePPORunnerCfg):
    experiment_name = "litearm_newton_bounce"
    max_iterations = 8500
    save_interval = 250
    num_steps_per_env = 24
    if RslRlMLPModelCfg is not None:
        # obs_normalization=True resolves the ~30x scale gap between joint angles and velocities;
        # tools/export_actor.py algebraically fuses (mean, std) into the first Linear layer so the
        # exported ONNX/.npz still accepts raw 27-dim observations with zero deploy overhead.
        actor = RslRlMLPModelCfg(
            hidden_dims=[256, 128, 64],
            activation="elu",
            obs_normalization=True,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.7, std_range=(0.02, 0.8)),
        )
        critic = RslRlMLPModelCfg(
            hidden_dims=[512, 256, 128],
            activation="elu",
            obs_normalization=True,
        )

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = 0.992
        self.algorithm.entropy_coef = 0.001
        self.algorithm.learning_rate = 1.0e-3
        self.algorithm.desired_kl = 0.01


@configclass
class LiteReturnPPO(ReturnPPORunnerCfg):
    experiment_name = "litearm_newton_return"


@wp.kernel
def _advance_target(ctrl: wp.array(dtype=float), increment: wp.array(dtype=float),
                    velocity: wp.array(dtype=float), peak: wp.array(dtype=float)):
    i = wp.tid()
    # Seven arm velocities precede the six free-ball velocities in each world.
    speed = wp.abs(velocity[(i // 7) * 13 + i % 7])
    peak[i] = wp.max(peak[i], speed)
    ctrl[i] += increment[i]


def _quat_xyzw_to_z_axis(q: torch.Tensor) -> torch.Tensor:
    """Rotate local +Z by Newton (x, y, z, w) quaternion -> unit face normal."""
    qx, qy, qz, qw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    nx = 2.0 * (qx * qz + qw * qy)
    ny = 2.0 * (qy * qz - qw * qx)
    nz = 1.0 - 2.0 * (qx * qx + qy * qy)
    return torch.stack((nx, ny, nz), dim=-1)


def _quat_xyzw_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3-vectors v by Newton (x, y, z, w) quaternion q."""
    qvec = q[:, :3]
    qw = q[:, 3:4]
    t = 2.0 * torch.cross(qvec, v, dim=-1)
    return v + qw * t + torch.cross(qvec, t, dim=-1)


class LiteArmEnv(DirectRLEnv):
    """Independent Newton worlds share local coordinates and the same fixed-base MJCF."""

    def _setup_scene(self):
        scene = build_spec()
        reference = scene.compile()
        self.pose = arm.LiteArmPose(reference.jnt_range[:7])
        ready = self.pose.ready
        self.normal = np.array([0., 0., 1.])
        if self.cfg.rally:
            self.normal = np.array([0.5, 0., np.sqrt(0.75)])
            face_rot = frame_from_normal(self.normal, np.array([1., 0., 0.]))
            tcp_rot = face_rot @ arm.TCP_TO_FACE_ROT.T
            ready, residual = self.pose.ik.solve(
                ready, arm.READY_CENTER - tcp_rot @ arm.TCP_TO_FACE, tcp_rot, iters=45
            )
            if np.linalg.norm(residual) > 1e-6:
                raise ValueError("Unreachable return pose")
        self.ready = torch.as_tensor(ready, device=self.device, dtype=torch.float32)
        self.center = torch.as_tensor(arm.READY_CENTER, device=self.device, dtype=torch.float32)
        span_np = np.full(7, 0.10) if self.cfg.rally else np.broadcast_to(np.asarray(arm.BOUNCE_SPAN, dtype=float), (7,)).copy()
        self.span_np = span_np
        self.span = torch.as_tensor(span_np, device=self.device, dtype=torch.float32)
        if np.any(ready - span_np < self.pose.window[:, 0]) or np.any(ready + span_np > self.pose.window[:, 1]):
            raise ValueError("LiteArm action window exceeds joint limits")

        # MJCF strings have no base directory. Keep the supplied link inertias and native position servos.
        scene.meshdir = str(arm.ASSET_DIR / "urdf")
        show_visuals = (self.render_mode == "human") or bool(self.cfg.sim.visualizer_cfgs)
        prototype = self.sim.physics_manager.create_builder()
        prototype.add_mjcf(scene.to_xml(), parse_meshes=self.cfg.arm_meshes, mesh_maxhullvert=48,
                           parse_visuals=show_visuals, parse_sites=False, ctrl_direct=True)
        if show_visuals:
            for i, label in enumerate(prototype.shape_label):
                if label.rsplit("/", 1)[-1] in ("face", "handle", "ball", "table"):
                    prototype.shape_flags[i] |= newton.ShapeFlags.VISIBLE
        joints = tuple(label.split("/")[-1] for label in prototype.joint_label[1:8])
        bodies = [label.split("/")[-1] for label in prototype.body_label]
        if joints != arm.JOINT_NAMES or bodies[-1] != "ball" or len(prototype.joint_q) != 14:
            raise ValueError("Unexpected LiteArm MJCF coordinate layout")
        self.paddle_id = bodies.index(spec.PADDLE_LINK)
        prototype.joint_q[:7] = ready.tolist()
        inertia = 2 / 3 * BALL.BALL_MASS * BALL.BALL_RADIUS**2
        prototype.body_inertia[-1] = wp.mat33(np.eye(3) * inertia)
        prototype.joint_damping[7:10] = [BALL.BALL_LINEAR_DAMPING * BALL.BALL_MASS] * 3
        builder = self.sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=self.sim.cfg.physics))
        for _ in range(self.num_envs):
            builder.add_world(prototype)

    def __init__(self, cfg, **kwargs):
        if not 0 < cfg.target_rate <= arm.MAX_SPEED:
            raise ValueError("Target rate must be positive and within the LiteArm simulation limit")
        super().__init__(cfg, **kwargs)
        n = self.num_envs
        self.pm = self.sim.physics_manager
        model = self.pm.get_model()
        if model.world_count != n or model.articulation_count != 2 * n:
            raise ValueError("Expected one LiteArm and one free ball per world")
        self.articulations = wp.from_torch(torch.arange(2 * n, device=self.device, dtype=torch.int32).view(n, 2))
        state = self.pm.get_state_0()
        self.q = wp.to_torch(state.joint_q).view(n, 14)
        self.v = wp.to_torch(state.joint_qd).view(n, 13)
        self.face = wp.to_torch(state.body_q).view(n, -1, 7)[:, self.paddle_id]
        self.prev_face_pos = self.center.unsqueeze(0).expand(n, 3).clone()
        self.face_vel = torch.zeros(n, 3, device=self.device)
        self.ctrl = wp.to_torch(self.pm.get_control().mujoco.ctrl).view(n, 7)
        self.increment = torch.zeros_like(self.ctrl)
        self.delta_wp = wp.from_torch(self.increment.flatten())
        self.peak_velocity = torch.zeros_like(self.ctrl)
        self.peak_wp = wp.from_torch(self.peak_velocity.flatten())

        # MJWarp per-world physics tensors for Sim2Real domain randomization.
        solver = self.pm._solver
        self.mjw_model = solver.mjw_model
        self.mjw_data = solver.mjw_data
        mjm = solver.mj_model
        self.ball_geom_id = next(i for i in range(mjm.ngeom) if mjm.geom(i).name.endswith("ball_16") or "/ball/" in mjm.geom(i).name)
        self.ball_body_id = mjm.nbody - 1
        self.paddle_body_id = next(i for i in range(mjm.nbody) if mjm.body(i).name.endswith(f"_{spec.PADDLE_LINK}"))
        self.mjw_solref = wp.to_torch(self.mjw_model.geom_solref)           # (N, ngeom, 2)
        self.mjw_geom_fric = wp.to_torch(self.mjw_model.geom_friction)      # (N, ngeom, 3)
        self.mjw_gainprm = wp.to_torch(self.mjw_model.actuator_gainprm)     # (N, 7, 10)
        self.mjw_biasprm = wp.to_torch(self.mjw_model.actuator_biasprm)     # (N, 7, 10)
        self.mjw_dof_damp = wp.to_torch(self.mjw_model.dof_damping)         # (N, 13)
        self.mjw_dof_arm = wp.to_torch(self.mjw_model.dof_armature)         # (N, 13)
        self.mjw_dof_fric = wp.to_torch(self.mjw_model.dof_frictionloss)    # (N, 13)
        self.mjw_body_mass = wp.to_torch(self.mjw_model.body_mass)          # (N, nbody)
        self.mjw_body_inertia = wp.to_torch(self.mjw_model.body_inertia)    # (N, nbody, 3)

        self.nom_kp = torch.tensor(arm.REAL_KP, device=self.device, dtype=torch.float32)
        self.nom_kd = torch.tensor(arm.REAL_KD, device=self.device, dtype=torch.float32)
        self.nom_dof_damp = self.mjw_dof_damp[0, :7].clone()
        self.nom_dof_arm = self.mjw_dof_arm[0, :7].clone()
        self.nom_fric_max = torch.tensor(cfg.dof_friction_max, device=self.device, dtype=torch.float32)
        self.bias_std_vec = torch.tensor(cfg.target_bias_std_vec, device=self.device, dtype=torch.float32)

        # Startup per-world inertial & armature randomization (single set_const keeps all invariants exact).
        if cfg.randomize and not cfg.rally:
            ball_ms = torch.empty(n, device=self.device).uniform_(*cfg.ball_mass_scale)
            self.mjw_body_mass[:, self.ball_body_id] *= ball_ms
            self.mjw_body_inertia[:, self.ball_body_id] *= ball_ms[:, None]
            pad_ms = torch.empty(n, device=self.device).uniform_(*cfg.paddle_mass_scale)
            self.mjw_body_mass[:, self.paddle_body_id] *= pad_ms
            self.mjw_body_inertia[:, self.paddle_body_id] *= pad_ms[:, None]
            arm_scale = torch.empty(n, 7, device=self.device).uniform_(*cfg.dof_armature_scale)
            self.mjw_dof_arm[:, :7] = self.nom_dof_arm * arm_scale
            mjw.set_const(self.mjw_model, self.mjw_data)

        # Command & delay buffers.
        self.max_cmd_delay = int(max(cfg.cmd_delay_max, 0))
        self.cmd_hist = self.ready.view(1, 1, 7).expand(n, self.max_cmd_delay + 2, 7).clone()
        self.cmd_delay_steps = torch.zeros(n, device=self.device, dtype=torch.float32)
        self.ep_target_rate = torch.full((n, 1), float(cfg.target_rate), device=self.device)
        self.ep_ball_damp = torch.full((n,), float(BALL_DAMPING), device=self.device)
        self.ep_kp_scale = torch.ones(n, 7, device=self.device)

        self.target = torch.zeros_like(self.ctrl)
        self.last_cmd = torch.zeros_like(self.ctrl)
        self.filtered = torch.zeros_like(self.ctrl)
        self.raw_actions = torch.zeros_like(self.ctrl)
        self.actions = torch.zeros_like(self.ctrl)
        self.prev_actions = torch.zeros_like(self.ctrl)
        self.bias = torch.zeros_like(self.ctrl)
        self.ball_bias = torch.zeros(n, 3, device=self.device)
        self.cam_pos = torch.tensor(cfg.cam_pos_nominal, device=self.device, dtype=torch.float32).unsqueeze(0).expand(n, 3).clone()

        # Observation delay & GPU BallEKF state.
        self.obs_delay = torch.zeros(n, device=self.device, dtype=torch.long)
        self.delay = torch.zeros(n, 1, device=self.device, dtype=torch.bool)
        self.cmd_delay = torch.zeros(n, 1, device=self.device, dtype=torch.bool)
        self.dropout_prob = torch.zeros(n, 1, device=self.device)
        self.burst_left = torch.zeros(n, device=self.device, dtype=torch.long)
        self.last_dropped = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.prev_ball = torch.zeros(n, 6, device=self.device)
        hist_len = max(int(cfg.obs_delay_max), 1) + 2
        self.ball_hist = torch.zeros(n, hist_len, 6, device=self.device)
        self.pad_hist = torch.zeros(n, hist_len, 9, device=self.device)
        self.last_measured = torch.zeros(n, 6, device=self.device)
        self.ekf_x = torch.zeros(n, 6, device=self.device)
        # 3x3 covariance blocks for exact anisotropic stereo ray update: Ppp, Ppv, Pvv
        self.ekf_Ppp = torch.zeros(n, 3, 3, device=self.device)
        self.ekf_Ppv = torch.zeros(n, 3, 3, device=self.device)
        self.ekf_Pvv = torch.zeros(n, 3, 3, device=self.device)
        self.eye3 = torch.eye(3, device=self.device).unsqueeze(0)
        self.ekf_g = torch.tensor([0.0, 0.0, -float(cfg.ekf_gravity)], device=self.device)
        self.noise_std = self.center.new_tensor([cfg.ball_pos_noise] * 3 + [cfg.ball_vel_noise] * 3)

        # Episode event & curriculum trackers.
        self.total_env_steps = 0
        self.push_timer = torch.zeros(n, device=self.device, dtype=torch.long)
        self.in_zone = torch.ones(n, device=self.device, dtype=torch.bool)
        self.play = torch.ones_like(self.in_zone)
        self.hit = torch.zeros_like(self.in_zone)
        self.valid_hit = torch.zeros_like(self.in_zone)
        self.rising = torch.zeros_like(self.in_zone)
        self.apex_event = torch.zeros_like(self.in_zone)
        self.apex_height = torch.zeros(n, device=self.device)
        self.struck = torch.zeros_like(self.hit)
        self.returned = torch.zeros_like(self.hit)
        self.lost = torch.zeros_like(self.hit)
        self.aim = torch.zeros_like(self.q[:, :3])
        self.goal = torch.tensor(spec.RETURN.TARGET, device=self.device, dtype=torch.float32)
        self.alpha = spec.RETURN.EMA_ALPHA if cfg.rally else BALL.EMA_ALPHA
        self.env_idx = torch.arange(n, device=self.device)

        # Capture all 40 servo updates and solver calls in Isaac Lab's graph.
        self.pm.activate_newton_actuator_path()
        self.pm.register_post_actuator_callback(self._interpolate)
        self.pm.set_decimation(cfg.decimation)
        self._physics_handles_decimation = self.pm.handles_decimation()

    def _curriculum_progress(self) -> float:
        if not self.cfg.randomize:
            return 0.0
        if not self.cfg.curriculum or self.cfg.curriculum_ramp_steps <= 0:
            return 1.0
        x = (self.total_env_steps - self.cfg.curriculum_warmup_steps) / float(self.cfg.curriculum_ramp_steps)
        return float(min(1.0, max(0.0, x)))

    def _interpolate(self):
        wp.launch(_advance_target, dim=self.ctrl.numel(),
                  inputs=[self.pm.get_control().mujoco.ctrl, self.delta_wp, self.pm.get_state_0().joint_qd,
                          self.peak_wp], device=self.device)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        ids = env_ids
        count = len(ids)
        c = self._curriculum_progress()
        scale = float(self.cfg.randomize)

        # Initial joint pose (with randomized offset around ready for bounce).
        if not self.cfg.rally and self.cfg.randomize:
            j_range = self.cfg.reset_joint_easy + c * (self.cfg.reset_joint_hard - self.cfg.reset_joint_easy)
            j_off = (torch.rand(count, 7, device=self.device) * 2.0 - 1.0) * j_range
            q_init = (self.ready + j_off).clamp(self.ready - self.span * 0.85, self.ready + self.span * 0.85)
        else:
            q_init = self.ready.unsqueeze(0).expand(count, 7)

        self.q[ids, :7] = q_init
        self.q[ids, 10:13] = 0
        self.q[ids, 13] = 1
        self.v[ids] = 0
        self.ctrl[ids] = q_init
        self.target[ids] = q_init
        self.last_cmd[ids] = q_init
        self.filtered[ids] = q_init
        self.cmd_hist[ids] = q_init[:, None, :]
        self.increment[ids] = 0
        self.raw_actions[ids] = 0
        self.actions[ids] = 0
        self.prev_actions[ids] = 0
        self.struck[ids] = False
        self.rising[ids] = False
        self.apex_event[ids] = False
        self.lost[ids] = False
        self.last_dropped[ids] = False
        self.burst_left[ids] = 0

        sample = (torch.rand(count, 6, device=self.device) * 2 - 1) * scale

        # Hidden joint zero/leveling bias & camera calibration bias.
        if self.cfg.rally:
            self.bias[ids] = torch.randn(count, 7, device=self.device) * (self.cfg.target_bias_std * scale)
        else:
            bias_scale = (0.4 + 0.6 * c) * scale
            self.bias[ids] = torch.randn(count, 7, device=self.device) * (self.bias_std_vec * bias_scale)
        self.ball_bias[ids] = torch.randn(count, 3, device=self.device) * (self.cfg.ball_pos_bias_std * (0.5 + 0.5 * c) * scale)
        nom_cam = self.center.new_tensor(self.cfg.cam_pos_nominal)
        self.cam_pos[ids] = nom_cam + (torch.rand(count, 3, device=self.device) * 2 - 1) * (self.cfg.cam_pos_jitter * scale)

        # Observation delay, command delay, dropout & slew-rate randomization.
        if self.cfg.randomize and self.cfg.obs_delay_max > 0:
            max_od = self.cfg.obs_delay_max if (self.cfg.rally or c >= 0.35) else min(2, self.cfg.obs_delay_max)
            self.obs_delay[ids] = torch.randint(0, max_od + 1, (count,), device=self.device)
        else:
            self.obs_delay[ids] = 0
        self.delay[ids, 0] = self.obs_delay[ids] > 0

        if self.cfg.randomize and self.max_cmd_delay > 0:
            cd_hi = self.cfg.cmd_delay_easy + c * (float(self.max_cmd_delay) - self.cfg.cmd_delay_easy)
            self.cmd_delay_steps[ids] = torch.rand(count, device=self.device) * cd_hi
        else:
            self.cmd_delay_steps[ids] = 0.0
        self.cmd_delay[ids, 0] = self.cmd_delay_steps[ids] >= 0.5

        drop_hi = self.cfg.obs_dropout_easy + c * (self.cfg.obs_dropout_hard - self.cfg.obs_dropout_easy)
        self.dropout_prob[ids, 0] = torch.rand(count, device=self.device) * (drop_hi * scale)

        if not self.cfg.rally and self.cfg.randomize:
            rate_lo = self.cfg.target_rate - (0.3 + 0.7 * c) * (self.cfg.target_rate - self.cfg.target_rate_min)
            self.ep_target_rate[ids, 0] = torch.empty(count, device=self.device).uniform_(rate_lo, self.cfg.target_rate)
        else:
            self.ep_target_rate[ids, 0] = self.cfg.target_rate

        # Per-episode MJWarp physics randomization (restitution, friction, PD gains, joint damping/friction).
        if not self.cfg.rally and self.cfg.randomize:
            d_lo = self.cfg.ball_damp_easy[0] + c * (self.cfg.ball_damp_hard[0] - self.cfg.ball_damp_easy[0])
            d_hi = self.cfg.ball_damp_easy[1] + c * (self.cfg.ball_damp_hard[1] - self.cfg.ball_damp_easy[1])
            damp = torch.empty(count, device=self.device).uniform_(d_lo, d_hi)
            self.ep_ball_damp[ids] = damp
            self.mjw_solref[ids, self.ball_geom_id, 0] = -float(BALL_STIFFNESS)
            self.mjw_solref[ids, self.ball_geom_id, 1] = -damp
            self.mjw_geom_fric[ids, self.ball_geom_id, 0] = torch.empty(count, device=self.device).uniform_(*self.cfg.ball_friction_range)

            g_delta = (0.4 + 0.6 * c) * self.cfg.kp_scale_delta
            kp_s = torch.empty(count, 7, device=self.device).uniform_(1.0 - g_delta, 1.0 + g_delta)
            kd_s = torch.empty(count, 7, device=self.device).uniform_(1.0 - g_delta, 1.0 + g_delta)
            self.ep_kp_scale[ids] = kp_s
            kp_val = self.nom_kp * kp_s
            kd_val = self.nom_kd * kd_s
            self.mjw_gainprm[ids, :, 0] = kp_val
            self.mjw_biasprm[ids, :, 1] = -kp_val
            self.mjw_biasprm[ids, :, 2] = -kd_val

            dd_lo = 1.0 - (0.4 + 0.6 * c) * (1.0 - self.cfg.dof_damping_scale[0])
            dd_hi = 1.0 + (0.4 + 0.6 * c) * (self.cfg.dof_damping_scale[1] - 1.0)
            self.mjw_dof_damp[ids, :7] = self.nom_dof_damp * torch.empty(count, 7, device=self.device).uniform_(dd_lo, dd_hi)
            self.mjw_dof_fric[ids, :7] = torch.rand(count, 7, device=self.device) * (self.nom_fric_max * (0.3 + 0.7 * c))

            # In-flight velocity push countdown timer (in policy steps).
            lo_s, hi_s = self.cfg.ball_push_interval_s
            self.push_timer[ids] = torch.randint(int(lo_s / spec.CONTROL_DT), int(hi_s / spec.CONTROL_DT) + 1,
                                                 (count,), device=self.device)

        # Update arm FK first so rest-start balls sit accurately on the offset/tilted paddle surface.
        self.pm.invalidate_fk(env_ids=wp.from_torch(ids.contiguous()), articulation_ids=self.articulations)

        if self.cfg.rally:
            self._serve(ids, sample)
        else:
            u = torch.rand(count, device=self.device)
            rest = (u < self.cfg.rest_spawn_prob * scale)
            low = (~rest) & (u < (self.cfg.rest_spawn_prob + self.cfg.low_spawn_prob) * scale)

            xy_rad = self.cfg.spawn_xy_easy + c * (self.cfg.spawn_xy_hard - self.cfg.spawn_xy_easy)
            vxy_rad = self.cfg.spawn_vxy_easy + c * (self.cfg.spawn_vxy_hard - self.cfg.spawn_vxy_easy)

            # High & low drop positions around READY_CENTER.
            self.q[ids, 7:10] = self.center
            xy_drop = sample[:, :2] * xy_rad
            z_high = torch.empty(count, device=self.device).uniform_(*self.cfg.spawn_z_range)
            z_low = torch.empty(count, device=self.device).uniform_(0.03, 0.06)
            z_drop = torch.where(low, z_low, z_high)
            if not self.cfg.randomize:
                z_drop.fill_(BALL.SPAWN_HEIGHT)
            self.q[ids, 7:9] += xy_drop
            self.q[ids, 9] += BALL.BALL_RADIUS + z_drop

            vxy_scale = torch.where(low, 0.5 * vxy_rad, vxy_rad)[:, None]
            self.v[ids, 7:9] = sample[:, 3:5] * vxy_scale
            vz_high = torch.empty(count, device=self.device).uniform_(*self.cfg.spawn_vz_range) * scale
            self.v[ids, 9] = torch.where(low, torch.zeros_like(vz_high), vz_high)

            # Rest-start: place directly on the actual paddle face frame with zero velocity.
            if bool(rest.any()):
                r_ids = ids[rest]
                rc = len(r_ids)
                r_xy = (torch.rand(rc, 2, device=self.device) * 2.0 - 1.0) * self.cfg.rest_spawn_xy
                r_z = BALL.BALL_RADIUS + 0.0008 + torch.rand(rc, device=self.device) * 0.004
                local_pt = torch.cat((r_xy, r_z[:, None]), dim=-1)
                face_pos = self.face[r_ids, :3]
                face_quat = self.face[r_ids, 3:7]
                self.q[r_ids, 7:10] = face_pos + _quat_xyzw_rotate(face_quat, local_pt)
                self.v[r_ids, 7:10] = 0.0

        self.prev_ball[ids, :3] = self.q[ids, 7:10]
        self.prev_ball[ids, 3:] = self.v[ids, 7:10]
        self.ball_hist[ids] = self.prev_ball[ids, None, :]
        self.last_measured[ids] = self.prev_ball[ids]
        self.last_measured[ids, :3] += self.ball_bias[ids]

        # Initialize paddle history & GPU BallEKF state for reset envs.
        face_p = self.face[ids, :3]
        face_n = _quat_xyzw_to_z_axis(self.face[ids, 3:7])
        self.prev_face_pos[ids] = face_p
        self.face_vel[ids] = 0.0
        pad_state = torch.cat((face_p, face_n, torch.zeros_like(face_p)), dim=-1)
        self.pad_hist[ids] = pad_state[:, None, :]

        self.ekf_x[ids] = self.prev_ball[ids]
        if self.cfg.randomize and self.cfg.use_ekf_obs:
            # Young track initial velocity uncertainty (matches real drop trigger).
            self.ekf_x[ids, 3:] += 0.25 * torch.randn(count, 3, device=self.device)
        r_var = self.cfg.ekf_meas_sigma ** 2
        self.ekf_Ppp[ids] = self.eye3 * r_var
        self.ekf_Ppv[ids] = 0.0
        self.ekf_Pvv[ids] = self.eye3 * (0.35 ** 2)

        self.pm.invalidate_fk(env_ids=wp.from_torch(ids.contiguous()), articulation_ids=self.articulations)

    def _serve(self, ids, sample):
        # Invert the P2 linear-drag trajectory for a lob through the tilted ready face.
        normal = self.center.new_tensor(self.normal)
        aim = self.center + BALL.BALL_RADIUS * normal
        self.aim[ids] = aim
        self.in_zone[ids] = sample[:, 4] > -0.6
        self.aim[ids, 1] += torch.where(self.in_zone[ids], 0.095 * sample[:, 1],
                                        torch.where(sample[:, 1] > 0, 0.22, -0.22))
        self.aim[ids, 2] += 0.025 * sample[:, 2]
        self.q[ids, 7] = self.goal[0] + sample[:, 0] * 0.08
        self.q[ids, 8] = self.goal[1]
        self.q[ids, 9] = 0.48
        duration = 0.62 + 0.04 * sample[:, 3]
        drag = BALL.BALL_LINEAR_DAMPING
        travel = -torch.expm1(-drag * duration) / drag
        velocity = (self.aim[ids] - self.q[ids, 7:10]) / travel[:, None]
        velocity[:, 2] += (9.81 / drag) * (duration / travel - 1)
        self.v[ids, 7:10] = velocity

    def _pre_physics_step(self, actions):
        self.total_env_steps += 1
        self.peak_velocity.zero_()
        self.prev_actions.copy_(self.actions)
        self.raw_actions.copy_(actions)
        self.actions.copy_(actions.clamp(-1, 1))
        if self.cfg.rally:
            self.actions.masked_fill_(~self.play[:, None], 0)
            self.applied_amplitude = self.actions.abs().amax(dim=1)

        # Random in-flight horizontal velocity perturbation (spin / airflow) for bounce (sync-free).
        if not self.cfg.rally and self.cfg.randomize:
            c = self._curriculum_progress()
            self.push_timer -= 1
            due = self.push_timer <= 0
            ball_z_rel = self.q[:, 9] - self.face[:, 2] - BALL.BALL_RADIUS
            kick = (due & (ball_z_rel > 0.04)).float()[:, None]
            dv_xy = (torch.rand(self.num_envs, 2, device=self.device) * 2 - 1) * (self.cfg.ball_push_vxy * c)
            dv_z = (torch.rand(self.num_envs, 1, device=self.device) * 2 - 1) * (self.cfg.ball_push_vz * c)
            self.v[:, 7:9] += kick * dv_xy
            self.v[:, 9:10] += kick * dv_z
            lo_s, hi_s = self.cfg.ball_push_interval_s
            new_timer = torch.randint(int(lo_s / spec.CONTROL_DT), int(hi_s / spec.CONTROL_DT) + 1,
                                      (self.num_envs,), device=self.device)
            self.push_timer = torch.where(due, new_timer, self.push_timer)

        self.prev_ball[:, :3] = self.q[:, 7:10]
        self.prev_ball[:, 3:] = self.v[:, 7:10]
        self.prev_face_pos.copy_(self.face[:, :3])

        # Shift ball & paddle histories (slot 1 gets pre-step state; slot 0 updated in _get_observations).
        self.ball_hist[:, 1:] = self.ball_hist[:, :-1].clone()
        self.ball_hist[:, 1] = self.prev_ball
        self.pad_hist[:, 1:] = self.pad_hist[:, :-1].clone()

        # EMA -> hidden bias -> per-episode slew-rate limit -> continuous multi-step command delay.
        self.filtered.lerp_(self.ready + self.span * self.actions, self.alpha)
        desired = (self.filtered + self.bias).clamp(self.ready - self.span, self.ready + self.span)
        rate = spec.CONTROL_DT * self.ep_target_rate
        new_cmd = self.last_cmd + (desired - self.last_cmd).clamp(-rate, rate)
        self.last_cmd.copy_(new_cmd)

        self.cmd_hist[:, 1:] = self.cmd_hist[:, :-1].clone()
        self.cmd_hist[:, 0] = new_cmd
        if self.max_cmd_delay > 0 and self.cfg.randomize:
            d_lo = self.cmd_delay_steps.floor().long().clamp(0, self.max_cmd_delay)
            d_hi = (d_lo + 1).clamp(0, self.max_cmd_delay + 1)
            frac = (self.cmd_delay_steps - d_lo.float())[:, None]
            cmd_lo = self.cmd_hist[self.env_idx, d_lo]
            cmd_hi = self.cmd_hist[self.env_idx, d_hi]
            self.target.copy_(cmd_lo + frac * (cmd_hi - cmd_lo))
        else:
            self.target.copy_(new_cmd)

        self.increment.copy_((self.target - self.ctrl) / STEPS)

    def _apply_action(self):
        # The post-actuator callback consumes increment during every solver step.
        pass

    def _ekf_predict(self, p: torch.Tensor, v: torch.Tensor,
                     Ppp: torch.Tensor | None, Ppv: torch.Tensor | None, Pvv: torch.Tensor | None,
                     dt: torch.Tensor, pad: torch.Tensor, update_cov: bool, n_sub: int):
        """Vectorized sync-free BallEKF propagation with gravity and nominal paddle reflection."""
        if n_sub <= 0:
            return p, v, Ppp, Ppv, Pvv
        h = (dt / n_sub).unsqueeze(-1)
        c_pos, c_n, c_vp = pad[:, :3], pad[:, 3:6], pad[:, 6:9]
        e_nom = float(self.cfg.ekf_restitution)
        radius = BALL.BALL_RADIUS
        imp_var = float(self.cfg.ekf_impact_vel_std ** 2)

        for _ in range(n_sub):
            v = v + self.ekf_g * h
            p = p + v * h
            rel = p - c_pos
            d = (rel * c_n).sum(-1) - radius
            lat_vec = rel - (rel * c_n).sum(-1, keepdim=True) * c_n
            lat = lat_vec.norm(dim=-1)
            vn = ((v - c_vp) * c_n).sum(-1)
            hit = (d < 0.0) & (d >= -2.0 * radius) & (vn < 0.0) & (lat < arm.FACE_RADIUS + radius) & (dt > 0.0)
            hm = hit.unsqueeze(-1)
            v_ref = v - ((1.0 + e_nom) * vn).unsqueeze(-1) * c_n
            p_ref = p - d.unsqueeze(-1) * c_n
            v = torch.where(hm, v_ref, v)
            p = torch.where(hm, p_ref, p)
            if update_cov:
                hf = hit[:, None, None].float()
                Pvv = Pvv + hf * (imp_var * self.eye3)
                Ppp = Ppp + hf * ((0.003 ** 2) * self.eye3)

        if update_cov:
            q2 = float(self.cfg.ekf_q_acc ** 2)
            d1 = dt[:, None, None]
            d2 = d1 * d1
            d3 = d2 * d1
            d4 = d2 * d2
            # F = [[I, dt*I], [0, I]], Q = q2 * [[d4/4 I, d3/2 I], [d3/2 I, d2 I]]
            new_Ppp = Ppp + d1 * (Ppv + Ppv.transpose(-1, -2)) + d2 * Pvv + (0.25 * q2) * d4 * self.eye3
            new_Ppv = Ppv + d1 * Pvv + (0.5 * q2) * d3 * self.eye3
            new_Pvv = Pvv + q2 * d2 * self.eye3
            Ppp, Ppv, Pvv = new_Ppp, new_Ppv, new_Pvv
        return p, v, Ppp, Ppv, Pvv

    def _ekf_update(self, z: torch.Tensor, ray: torch.Tensor, keep: torch.Tensor,
                    meas_var: float, ray_var: float):
        """Exact 3x3 anisotropic stereo measurement update (meas_var * I + ray_var * ray @ ray^T)."""
        R = meas_var * self.eye3 + ray_var * (ray.unsqueeze(-1) @ ray.unsqueeze(-2))
        S = self.ekf_Ppp + R
        y = z - self.ekf_x[:, :3]
        # Solve S @ K_p^T = Ppp^T (= Ppp) and S @ K_v^T = Ppv^T
        Kp_T = torch.linalg.solve(S, self.ekf_Ppp)
        Kv_T = torch.linalg.solve(S, self.ekf_Ppv.transpose(-1, -2))
        Kp = Kp_T.transpose(-1, -2)
        Kv = Kv_T.transpose(-1, -2)

        km = keep.float()[:, None]
        km3 = keep[:, None, None]
        dp = torch.bmm(Kp, y.unsqueeze(-1)).squeeze(-1)
        dv = torch.bmm(Kv, y.unsqueeze(-1)).squeeze(-1)
        self.ekf_x = torch.cat((self.ekf_x[:, :3] + km * dp, self.ekf_x[:, 3:] + km * dv), dim=-1)

        I_minus_Kp = self.eye3 - Kp
        new_Ppp = torch.bmm(I_minus_Kp, self.ekf_Ppp)
        new_Ppp = 0.5 * (new_Ppp + new_Ppp.transpose(-1, -2))
        new_Ppv = torch.bmm(I_minus_Kp, self.ekf_Ppv)
        new_Pvv = self.ekf_Pvv - torch.bmm(Kv, self.ekf_Ppv)
        new_Pvv = 0.5 * (new_Pvv + new_Pvv.transpose(-1, -2))

        self.ekf_Ppp = torch.where(km3, new_Ppp, self.ekf_Ppp)
        self.ekf_Ppv = torch.where(km3, new_Ppv, self.ekf_Ppv)
        self.ekf_Pvv = torch.where(km3, new_Pvv, self.ekf_Pvv)

    def _get_observations(self):
        ball = torch.cat((self.q[:, 7:10], self.v[:, 7:10]), dim=1)
        self.ball_hist[:, 0] = ball

        face_p = self.face[:, :3]
        face_n = _quat_xyzw_to_z_axis(self.face[:, 3:7])
        self.face_vel.copy_((face_p - self.prev_face_pos) / spec.CONTROL_DT)
        self.pad_hist[:, 0] = torch.cat((face_p, face_n, self.face_vel), dim=-1)

        if self.cfg.randomize and self.cfg.use_ekf_obs and not self.cfg.rally:
            c = self._curriculum_progress()
            ray_sigma = self.cfg.ekf_ray_sigma_easy + c * (self.cfg.ekf_ray_sigma_hard - self.cfg.ekf_ray_sigma_easy)
            meas_sigma = float(self.cfg.ekf_meas_sigma)
            meas_var = meas_sigma ** 2
            ray_var = ray_sigma ** 2
            D = spec.CONTROL_DT
            lat = self.obs_delay
            pad_then = self.pad_hist[self.env_idx, lat]
            h_cur = self.ball_hist[self.env_idx, lat]
            h_prev = self.ball_hist[self.env_idx, (lat + 1).clamp(max=self.ball_hist.shape[1] - 1)]
            p1_true = 0.5 * (h_cur[:, :3] + h_prev[:, :3])
            p2_true = h_cur[:, :3]

            # Occasional occlusion burst (3..6 camera frames = 30..60 ms blind spot), sync-free.
            if self.cfg.burst_drop_prob > 0.0:
                start_burst = (self.burst_left <= 0) & (torch.rand(self.num_envs, device=self.device) < self.cfg.burst_drop_prob * c) & (self.episode_length_buf > 2)
                rand_burst = torch.randint(3, 7, (self.num_envs,), device=self.device)
                self.burst_left = torch.where(start_burst, rand_burst, self.burst_left)

            def _sample_meas(p_true: torch.Tensor):
                ray = p_true - self.cam_pos
                ray = ray / ray.norm(dim=-1, keepdim=True).clamp(min=0.05)
                iso = torch.randn_like(p_true) * meas_sigma
                along = (torch.randn(self.num_envs, 1, device=self.device) * ray_sigma) * ray
                return p_true + self.ball_bias + iso + along, ray

            dt_half = torch.full((self.num_envs,), 0.5 * D, device=self.device)
            # Frame 1 (mid-step, 10 ms = 2 substeps of 5 ms)
            z1, ray1 = _sample_meas(p1_true)
            in_burst1 = self.burst_left > 0
            self.burst_left = (self.burst_left - 1).clamp(min=0)
            keep1 = (~in_burst1) & ((torch.rand(self.num_envs, device=self.device) >= self.dropout_prob[:, 0]) | (self.episode_length_buf == 0))
            p, v, Ppp, Ppv, Pvv = self._ekf_predict(self.ekf_x[:, :3], self.ekf_x[:, 3:],
                                                    self.ekf_Ppp, self.ekf_Ppv, self.ekf_Pvv, dt_half, pad_then, True, n_sub=2)
            self.ekf_x = torch.cat((p, v), dim=-1)
            self.ekf_Ppp, self.ekf_Ppv, self.ekf_Pvv = Ppp, Ppv, Pvv
            self._ekf_update(z1, ray1, keep1, meas_var, ray_var)

            # Frame 2 (end of delayed step)
            z2, ray2 = _sample_meas(p2_true)
            in_burst2 = self.burst_left > 0
            self.burst_left = (self.burst_left - 1).clamp(min=0)
            keep2 = (~in_burst2) & ((torch.rand(self.num_envs, device=self.device) >= self.dropout_prob[:, 0]) | (self.episode_length_buf == 0))
            p, v, Ppp, Ppv, Pvv = self._ekf_predict(self.ekf_x[:, :3], self.ekf_x[:, 3:],
                                                    self.ekf_Ppp, self.ekf_Ppv, self.ekf_Pvv, dt_half, pad_then, True, n_sub=2)
            self.ekf_x = torch.cat((p, v), dim=-1)
            self.ekf_Ppp, self.ekf_Ppv, self.ekf_Pvv = Ppp, Ppv, Pvv
            self._ekf_update(z2, ray2, keep2, meas_var, ray_var)
            self.last_dropped.copy_(~(keep1 | keep2))

            # Query: latency-compensate forward from delayed filter time to "now" on current paddle face.
            q_sub = max(1, int(self.cfg.obs_delay_max * D / 0.005 + 0.999)) if self.cfg.obs_delay_max > 0 else 0
            p_now, v_now, _, _, _ = self._ekf_predict(self.ekf_x[:, :3].clone(), self.ekf_x[:, 3:].clone(),
                                                      None, None, None, lat.float() * D, self.pad_hist[:, 0], False, n_sub=q_sub)
            measured = torch.cat((p_now, v_now), dim=-1)
            measured = measured + torch.randn_like(measured) * self.noise_std
        else:
            delayed = self.ball_hist[self.env_idx, self.obs_delay]
            measured = delayed.clone()
            if self.cfg.randomize:
                measured[:, :3] += self.ball_bias
                measured = measured + torch.randn_like(ball) * self.noise_std
                if self.cfg.obs_dropout_hard > 0:
                    drop = ((torch.rand(self.num_envs, 1, device=self.device) < self.dropout_prob)
                            & (self.episode_length_buf[:, None] > 0))
                    measured = torch.where(drop, self.last_measured, measured)
                    self.last_dropped.copy_(drop[:, 0])
                else:
                    self.last_dropped.zero_()
            else:
                self.last_dropped.zero_()
        self.last_measured.copy_(measured)

        if self.cfg.rally:
            # Linear drag scales both horizontal velocity components equally. Project the
            # first noisy observation onto the strike plane, then latch until the next serve.
            strike_x = self.center[0] + BALL.BALL_RADIUS * self.normal[0]
            lateral = measured[:, 1] + (measured[:, 0] - strike_x) * measured[:, 4] / (-measured[:, 3]).clamp_min(0.1)
            accept = (measured[:, 3] < -0.1) & (lateral.abs() < 0.15)
            self.play.copy_(torch.where(self.episode_length_buf == 0, accept, self.play))

        q_obs = self.q[:, :7] - self.ready
        if self.cfg.hidden_bias:
            q_obs = q_obs - self.bias
        dq_obs = self.v[:, :7]
        if self.cfg.randomize:
            if self.cfg.joint_pos_noise > 0:
                q_obs = q_obs + torch.randn_like(q_obs) * self.cfg.joint_pos_noise
            if self.cfg.joint_vel_noise > 0:
                dq_obs = dq_obs + torch.randn_like(dq_obs) * self.cfg.joint_vel_noise

        policy = torch.cat((q_obs, dq_obs, measured[:, :3] - self.center, measured[:, 3:], self.actions), dim=1)
        if self.cfg.rally:
            policy = torch.cat((policy, self.struck[:, None].float()), dim=1)
            critic = torch.cat((policy, ball, self.bias, self.aim, self.v[:, 10:13],
                                self.in_zone[:, None].float(), self.delay.float()), dim=1)
        else:
            # Rich privileged critic observation (75 dims): exact arm/ball/paddle kinematics + episode DR params.
            critic = torch.cat((
                policy,                                                     # 27
                self.q[:, :7] - self.ready,                                 # 7 (true joint pos)
                self.v[:, :7],                                              # 7 (true joint vel)
                self.q[:, 7:10] - self.center,                              # 3 (true ball pos rel center)
                self.v[:, 7:10],                                            # 3 (true ball vel)
                self.v[:, 10:13],                                           # 3 (true ball spin)
                face_p - self.center,                                       # 3 (true paddle pos rel center)
                face_n,                                                     # 3 (true paddle normal)
                self.face_vel,                                              # 3 (true paddle linear vel)
                self.bias,                                                  # 7 (hidden joint zero bias)
                self.ball_bias,                                             # 3 (camera calibration bias)
                self.obs_delay[:, None].float(),                            # 1
                self.cmd_delay_steps[:, None],                              # 1
                self.dropout_prob,                                          # 1
                (self.ep_ball_damp[:, None] - BALL_DAMPING) / 100.0,        # 1
                self.ep_kp_scale.mean(dim=1, keepdim=True),                 # 1
                self.ep_target_rate,                                        # 1
            ), dim=1)
        return {"policy": policy, "critic": critic}

    def _get_dones(self):
        self.tick_peak = torch.maximum(self.peak_velocity, self.v[:, :7].abs()).amax(dim=1)
        pos = self.q[:, 7:10]
        velocity = self.v[:, 7:10]
        distance = (pos - self.face[:, :3]).norm(dim=-1)
        # A contact may start and finish between policy ticks. Reject reversals far from the tool.
        self.hit = (velocity[:, 2] - self.prev_ball[:, 5] > 0.8) & (distance < 0.12)
        self.valid_hit = self.hit & (velocity[:, 2] >= BALL.HIT_MIN_UP_SPEED)
        self.struck |= self.hit
        self.apex = pos[:, 2] - self.center[2] - BALL.BALL_RADIUS + velocity[:, 2].clamp(min=0).square() / 19.62

        # True observed apex event (vz flips from >0 to <=0 after a valid upward hit).
        self.apex_event = self.rising & (self.prev_ball[:, 5] > 0.0) & (velocity[:, 2] <= 0.0)
        self.apex_height = pos[:, 2] - self.center[2] - BALL.BALL_RADIUS
        self.rising = (self.rising | self.valid_hit) & ~self.apex_event

        if self.cfg.rally:
            lost = (pos[:, 2] < self.center[2] - 0.12) | (pos[:, 2] > 1.6)
            crossed = (self.prev_ball[:, 0] < self.goal[0]) & (pos[:, 0] >= self.goal[0]) & self.struck
            self.error = (pos[:, 1:] - self.goal[1:]).norm(dim=1)
            self.returned = crossed & (self.error < spec.RETURN.TARGET_STD)
            lost |= crossed | (pos[:, 0] < 0.18)
        else:
            lost = ((pos[:, 2] < self.center[2] - self.cfg.below_paddle_m)
                    | (pos[:, 2] > 1.6)
                    | ((pos[:, :2] - self.center[:2]).norm(dim=1) > self.cfg.out_of_reach_m))
        self.lost.copy_(lost)
        return lost, self.episode_length_buf >= self.max_episode_length

    def _get_rewards(self):
        if self.cfg.rally:
            effort = self.actions.square().mean(dim=1)
            aim_error = (self.aim - self.face[:, :3]).norm(dim=1)
            track = torch.exp(-(aim_error / 0.06).square())
            score = 0.015 * track + self.hit.float() + 4 * self.returned.float()
            return torch.where(self.in_zone, score - 0.008 * effort, -0.05 * effort - self.hit.float())

        # Bounce reward decomposition: centered, upright, unsaturated, 20 cm apex at READY_CENTER.
        alive_r = 0.020 * (~self.lost).float()
        hit_r = 0.50 * self.valid_hit.float()

        apex_q = torch.exp(-((self.apex_height - BALL.TARGET_APEX) / BALL.TARGET_APEX_STD).square())
        d_ball_home_sq = (self.q[:, 7:9] - self.center[:2]).square().sum(dim=1)
        apex_center = 0.70 + 0.30 * torch.exp(-d_ball_home_sq / (0.06 ** 2))
        apex_r = 1.50 * (self.apex_event & ~self.lost).float() * apex_q * apex_center

        ball_z_rel = self.q[:, 9] - self.face[:, 2] - BALL.BALL_RADIUS
        airborne = (ball_z_rel > 0.015).float()
        d_ball_pad_sq = (self.q[:, 7:9] - self.face[:, :2]).square().sum(dim=1)
        over_pad_r = 0.016 * airborne * torch.exp(-d_ball_pad_sq / (0.05 ** 2))
        over_home_r = 0.012 * airborne * torch.exp(-d_ball_home_sq / (0.06 ** 2))

        paddle_drift_xy = (self.face[:, :2] - self.center[:2]).norm(dim=1)
        paddle_drift_z = (self.face[:, 2] - self.center[2]).abs()
        drift_r = -0.040 * paddle_drift_xy - 0.020 * paddle_drift_z

        face_n = _quat_xyzw_to_z_axis(self.face[:, 3:7])
        tilt_val = (1.0 - face_n[:, 2]).clamp(min=0.0)
        tilt_r = -0.450 * tilt_val

        pose_l1 = (self.q[:, :7] - self.ready).abs().sum(dim=1)
        pose_r = -0.015 * pose_l1

        # Penalize UNCLAMPED raw_actions so PPO cannot exploit clipping + entropy bonus to peg joints at +-1.
        sat_r = -0.150 * torch.relu(self.raw_actions.abs() - 0.85).square().mean(dim=1)
        effort_r = -0.006 * self.raw_actions.square().mean(dim=1)
        action_rate_r = -0.020 * (self.actions - self.prev_actions).square().mean(dim=1)
        joint_vel_r = -5.0e-5 * self.v[:, :7].square().sum(dim=1)

        ball_speed = self.v[:, 7:10].norm(dim=1)
        resting = ((ball_z_rel < 0.015) & (ball_speed < 0.25)).float()
        resting_r = -0.040 * resting
        dropped_r = -2.50 * self.lost.float()

        total = (alive_r + hit_r + apex_r + over_pad_r + over_home_r
                 + drift_r + tilt_r + pose_r + sat_r + action_rate_r + joint_vel_r + effort_r
                 + resting_r + dropped_r)

        # Log detailed diagnostics as 0-D tensors (zero CPU-GPU sync overhead).
        self.extras["log"] = {
            "metrics/curriculum": self._curriculum_progress(),
            "metrics/paddle_drift_cm": paddle_drift_xy.mean() * 100.0,
            "metrics/paddle_tilt_deg": torch.rad2deg(torch.acos(face_n[:, 2].clamp(-1.0, 1.0))).mean(),
            "metrics/action_sat_frac": (self.actions.abs() >= 0.95).float().mean(),
            "metrics/raw_action_max": self.raw_actions.abs().amax(dim=1).mean(),
            "metrics/valid_hit_rate": self.valid_hit.float().mean(),
            "metrics/apex_event_rate": self.apex_event.float().mean(),
            "metrics/pose_l1_rad": pose_l1.mean(),
            "rew/apex": apex_r.mean(),
            "rew/hit": hit_r.mean(),
            "rew/over_pad": over_pad_r.mean(),
            "rew/over_home": over_home_r.mean(),
            "rew/drift": drift_r.mean(),
            "rew/tilt": tilt_r.mean(),
            "rew/pose": pose_r.mean(),
            "rew/sat": sat_r.mean(),
        }
        return total
