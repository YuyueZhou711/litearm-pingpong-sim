"""Headless LiteArm SE tasks for Isaac Lab 3.0, using its native Newton builder."""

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
from ..ball_mjcf import PHYSICS_DT
from ..carry import frame_from_normal
from ..litearm_mjcf import build_spec
from .bounce.agents.rsl_rl_ppo_cfg import BouncePPORunnerCfg
from .table_tennis.agents.rsl_rl_ppo_cfg import ReturnPPORunnerCfg

BALL = spec.BOUNCE
STEPS = round(spec.CONTROL_DT / PHYSICS_DT)


@configclass
class LiteBounceCfg(DirectRLEnvCfg):
    seed = 42
    decimation = STEPS
    episode_length_s = 8.0
    action_space = 7
    observation_space = 27
    state_space = 45
    rally = False
    randomize = True
    target_rate = arm.MAX_SPEED
    arm_meshes = True
    # Sim2Real domain randomization for bounce (active when randomize=True).
    ball_pos_noise = 0.003      # m std (camera tracker)
    ball_vel_noise = 0.06       # m/s std (EKF velocity noise)
    ball_pos_bias_std = 0.004   # m constant per-episode camera calibration bias
    joint_pos_noise = 0.003     # rad std
    joint_vel_noise = 0.10      # rad/s std
    target_bias_std = 0.008     # rad constant per-episode hidden zero/leveling/gravcomp residual
    hidden_bias = True          # motor sees +bias, policy reads q - bias (unknown true level)
    obs_delay_max = 2           # policy steps (0..40 ms visual latency)
    cmd_delay_max = 1           # policy steps (0..20 ms serial/motor command latency)
    obs_dropout_max = 0.25      # per-episode measurement dropout prob (hold last)
    rest_spawn_prob = 0.20      # fraction of episodes starting with ball resting/near-rest on paddle
    scene = InteractiveSceneCfg(num_envs=64, env_spacing=0.0)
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
    observation_space = 28
    state_space = 49
    # Keep original return task randomization for backward compatibility with existing checkpoints.
    ball_pos_noise = BALL.BALL_POS_NOISE
    ball_vel_noise = BALL.BALL_VEL_NOISE
    ball_pos_bias_std = 0.0
    joint_pos_noise = 0.0
    joint_vel_noise = 0.0
    target_bias_std = 0.002
    hidden_bias = False
    obs_delay_max = 1
    cmd_delay_max = 0
    obs_dropout_max = 0.0
    rest_spawn_prob = 0.0


@configclass
class LiteBouncePPO(BouncePPORunnerCfg):
    experiment_name = "litearm_newton_bounce"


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
        self.span = 0.10 if self.cfg.rally else arm.BOUNCE_SPAN
        if np.any(ready - self.span < self.pose.window[:, 0]) or np.any(ready + self.span > self.pose.window[:, 1]):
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
        self.ctrl = wp.to_torch(self.pm.get_control().mujoco.ctrl).view(n, 7)
        self.increment = torch.zeros_like(self.ctrl)
        self.delta_wp = wp.from_torch(self.increment.flatten())
        self.peak_velocity = torch.zeros_like(self.ctrl)
        self.peak_wp = wp.from_torch(self.peak_velocity.flatten())
        self.target = torch.zeros_like(self.ctrl)
        self.last_cmd = torch.zeros_like(self.ctrl)
        self.filtered = torch.zeros_like(self.ctrl)
        self.actions = torch.zeros_like(self.ctrl)
        self.prev_actions = torch.zeros_like(self.ctrl)
        self.bias = torch.zeros_like(self.ctrl)
        self.ball_bias = torch.zeros(n, 3, device=self.device)
        self.obs_delay = torch.zeros(n, device=self.device, dtype=torch.long)
        self.delay = torch.zeros(n, 1, device=self.device, dtype=torch.bool)
        self.cmd_delay = torch.zeros(n, 1, device=self.device, dtype=torch.bool)
        self.dropout_prob = torch.zeros(n, 1, device=self.device)
        self.last_dropped = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.prev_ball = torch.zeros(n, 6, device=self.device)
        self.ball_hist = torch.zeros(n, max(cfg.obs_delay_max, 1) + 1, 6, device=self.device)
        self.last_measured = torch.zeros(n, 6, device=self.device)
        self.noise_std = self.center.new_tensor([cfg.ball_pos_noise] * 3 + [cfg.ball_vel_noise] * 3)
        self.in_zone = torch.ones(n, device=self.device, dtype=torch.bool)
        self.play = torch.ones_like(self.in_zone)
        self.hit = torch.zeros_like(self.in_zone)
        self.struck = torch.zeros_like(self.hit)
        self.returned = torch.zeros_like(self.hit)
        self.lost = torch.zeros_like(self.hit)
        self.aim = torch.zeros_like(self.q[:, :3])
        self.goal = torch.tensor(spec.RETURN.TARGET, device=self.device, dtype=torch.float32)
        self.alpha = spec.RETURN.EMA_ALPHA if cfg.rally else BALL.EMA_ALPHA
        # Capture all 40 servo updates and solver calls in Isaac Lab's graph.
        self.pm.activate_newton_actuator_path()
        self.pm.register_post_actuator_callback(self._interpolate)
        self.pm.set_decimation(cfg.decimation)
        self._physics_handles_decimation = self.pm.handles_decimation()

    def _interpolate(self):
        wp.launch(_advance_target, dim=self.ctrl.numel(),
                  inputs=[self.pm.get_control().mujoco.ctrl, self.delta_wp, self.pm.get_state_0().joint_qd,
                          self.peak_wp], device=self.device)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        ids = env_ids
        count = len(ids)
        self.q[ids, :7] = self.ready
        self.q[ids, 10:13] = 0
        self.q[ids, 13] = 1
        self.v[ids] = 0
        self.ctrl[ids] = self.ready
        self.target[ids] = self.ready
        self.last_cmd[ids] = self.ready
        self.filtered[ids] = self.ready
        self.increment[ids] = 0
        self.actions[ids] = 0
        self.prev_actions[ids] = 0
        self.struck[ids] = False
        self.lost[ids] = False
        self.last_dropped[ids] = False
        scale = float(self.cfg.randomize)
        sample = (torch.rand(count, 6, device=self.device) * 2 - 1) * scale
        self.bias[ids] = torch.randn(count, 7, device=self.device) * (self.cfg.target_bias_std * scale)
        self.ball_bias[ids] = torch.randn(count, 3, device=self.device) * (self.cfg.ball_pos_bias_std * scale)
        if self.cfg.randomize and self.cfg.obs_delay_max > 0:
            self.obs_delay[ids] = torch.randint(0, self.cfg.obs_delay_max + 1, (count,), device=self.device)
        else:
            self.obs_delay[ids] = 0
        self.delay[ids, 0] = self.obs_delay[ids] > 0
        if self.cfg.randomize and self.cfg.cmd_delay_max > 0:
            self.cmd_delay[ids, 0] = torch.randint(0, self.cfg.cmd_delay_max + 1, (count,), device=self.device) > 0
        else:
            self.cmd_delay[ids, 0] = False
        self.dropout_prob[ids, 0] = torch.rand(count, device=self.device) * (self.cfg.obs_dropout_max * scale)
        if self.cfg.rally:
            self._serve(ids, sample)
        else:
            self.q[ids, 7:10] = self.center
            rest = torch.rand(count, device=self.device) < (self.cfg.rest_spawn_prob * scale)
            xy_scale = torch.where(rest, 0.025, 0.035)[:, None]
            self.q[ids, 7:9] += sample[:, :2] * xy_scale
            z_drop = BALL.SPAWN_HEIGHT + (0.025 + sample[:, 2] * 0.175) * scale
            z_rest = 0.0005 + torch.rand(count, device=self.device) * 0.025
            self.q[ids, 9] += BALL.BALL_RADIUS + torch.where(rest, z_rest, z_drop)
            self.v[ids, 7:9] = torch.where(rest[:, None], 0.0, sample[:, 3:5] * 0.08)
            self.v[ids, 9] = torch.where(rest, 0.0, (-0.10 + sample[:, 5] * 0.20) * scale)
        self.prev_ball[ids, :3] = self.q[ids, 7:10]
        self.prev_ball[ids, 3:] = self.v[ids, 7:10]
        self.ball_hist[ids] = self.prev_ball[ids, None, :]
        self.last_measured[ids] = self.prev_ball[ids]
        self.last_measured[ids, :3] += self.ball_bias[ids]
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
        self.peak_velocity.zero_()
        self.prev_actions.copy_(self.actions)
        self.actions.copy_(actions.clamp(-1, 1))
        if self.cfg.rally:
            self.actions.masked_fill_(~self.play[:, None], 0)
            self.applied_amplitude = self.actions.abs().amax(dim=1)
        self.prev_ball[:, :3] = self.q[:, 7:10]
        self.prev_ball[:, 3:] = self.v[:, 7:10]
        if self.ball_hist.shape[1] > 1:
            self.ball_hist[:, 1:] = self.ball_hist[:, :-1].clone()
            self.ball_hist[:, 1] = self.prev_ball
        self.filtered.lerp_(self.ready + self.span * self.actions, self.alpha)
        desired = (self.filtered + self.bias).clamp(self.ready - self.span, self.ready + self.span)
        rate = spec.CONTROL_DT * self.cfg.target_rate
        new_cmd = self.last_cmd + (desired - self.last_cmd).clamp(-rate, rate)
        self.target.copy_(torch.where(self.cmd_delay, self.last_cmd, new_cmd))
        self.last_cmd.copy_(new_cmd)
        self.increment.copy_((self.target - self.ctrl) / STEPS)

    def _apply_action(self):
        # The post-actuator callback consumes increment during every solver step.
        pass

    def _get_observations(self):
        ball = torch.cat((self.q[:, 7:10], self.v[:, 7:10]), dim=1)
        self.ball_hist[:, 0] = ball
        env_idx = torch.arange(self.num_envs, device=self.device)
        delayed = self.ball_hist[env_idx, self.obs_delay]
        measured = delayed.clone()
        if self.cfg.randomize:
            measured[:, :3] += self.ball_bias
            measured = measured + torch.randn_like(ball) * self.noise_std
            if self.cfg.obs_dropout_max > 0:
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
            critic = torch.cat((policy, ball, self.bias, self.ball_bias,
                                self.obs_delay[:, None].float(), self.cmd_delay.float()), dim=1)
        return {"policy": policy, "critic": critic}

    def _get_dones(self):
        self.tick_peak = torch.maximum(self.peak_velocity, self.v[:, :7].abs()).amax(dim=1)
        pos = self.q[:, 7:10]
        velocity = self.v[:, 7:10]
        distance = (pos - self.face[:, :3]).norm(dim=-1)
        # A contact may start and finish between policy ticks. Reject reversals far from the tool.
        # Keep step events readable through same-step autoreset. Only struck is episode state.
        self.hit = (velocity[:, 2] - self.prev_ball[:, 5] > 0.8) & (distance < 0.12)
        self.valid_hit = self.hit & (velocity[:, 2] >= BALL.HIT_MIN_UP_SPEED)
        self.struck |= self.hit
        self.apex = pos[:, 2] - self.center[2] - BALL.BALL_RADIUS + velocity[:, 2].clamp(min=0).square() / 19.62
        lost = (pos[:, 2] < self.center[2] - 0.12) | (pos[:, 2] > 1.6)
        if self.cfg.rally:
            crossed = (self.prev_ball[:, 0] < self.goal[0]) & (pos[:, 0] >= self.goal[0]) & self.struck
            self.error = (pos[:, 1:] - self.goal[1:]).norm(dim=1)
            self.returned = crossed & (self.error < spec.RETURN.TARGET_STD)
            lost |= crossed | (pos[:, 0] < 0.18)
        else:
            lost |= (pos[:, :2] - self.center[:2]).norm(dim=1) > 0.20
        self.lost.copy_(lost)
        return lost, self.episode_length_buf >= self.max_episode_length

    def _get_rewards(self):
        effort = self.actions.square().mean(dim=1)
        if self.cfg.rally:
            aim_error = (self.aim - self.face[:, :3]).norm(dim=1)
            track = torch.exp(-(aim_error / 0.06).square())
            score = 0.015 * track + self.hit.float() + 4 * self.returned.float()
            return torch.where(self.in_zone, score - 0.008 * effort, -0.05 * effort - self.hit.float())
        action_rate = (self.actions - self.prev_actions).square().mean(dim=1)
        xy = self.q[:, 7:9] - self.face[:, :2]
        centered = torch.exp(-xy.square().sum(dim=1) / 0.0036)
        quality = torch.exp(-((self.apex - BALL.TARGET_APEX) / BALL.TARGET_APEX_STD).square())
        ball_z_rel = self.q[:, 9] - self.face[:, 2] - BALL.BALL_RADIUS
        ball_speed = self.v[:, 7:10].norm(dim=1)
        resting = ((ball_z_rel < 0.015) & (ball_speed < 0.20)).float()
        return (0.02 * centered
                + self.valid_hit.float() * (0.5 + 1.5 * quality)
                - 0.006 * effort
                - 0.015 * action_rate
                - 0.04 * resting
                - 1.0 * self.lost.float())
