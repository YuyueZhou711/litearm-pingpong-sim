"""Ball / paddle MDP terms for the bounce task.

All positions are expressed relative to the robot base (root) frame, never in Isaac Lab's world frame
(which contains a different env origin for every parallel environment).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from ..compat import t, write_joint_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg, RewardTermCfg

ROBOT = SceneEntityCfg("robot")
BALL = SceneEntityCfg("ball")


# geometry helpers
# world -> base frame (every parallel env has its own origin): subtract the base position,
# rotate by the inverse base orientation
def ball_pos_b(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg = ROBOT, ball_cfg: SceneEntityCfg = BALL):
    robot, ball = env.scene[robot_cfg.name], env.scene[ball_cfg.name]
    return quat_apply_inverse(t(robot.data.root_quat_w), t(ball.data.root_pos_w) - t(robot.data.root_pos_w))


def ball_vel_b(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg = ROBOT, ball_cfg: SceneEntityCfg = BALL):
    robot, ball = env.scene[robot_cfg.name], env.scene[ball_cfg.name]
    return quat_apply_inverse(t(robot.data.root_quat_w), t(ball.data.root_lin_vel_w))


def paddle_pos_b(env: ManagerBasedRLEnv, paddle_cfg: SceneEntityCfg):
    robot = env.scene[paddle_cfg.name]
    p = t(robot.data.body_pos_w)[:, paddle_cfg.body_ids[0]]
    return quat_apply_inverse(t(robot.data.root_quat_w), p - t(robot.data.root_pos_w))


# face normal = paddle link +z axis in the base frame, (0, 0, 1) when level
def paddle_normal_b(env: ManagerBasedRLEnv, paddle_cfg: SceneEntityCfg):
    robot = env.scene[paddle_cfg.name]
    q = t(robot.data.body_quat_w)[:, paddle_cfg.body_ids[0]]
    z = torch.zeros_like(t(robot.data.root_pos_w))
    z[:, 2] = 1.0
    return quat_apply_inverse(t(robot.data.root_quat_w), quat_apply(q, z))


# (horizontal distance of the ball from the face center, height of the ball center above it); subtract the ball
# radius for the bottom height. Uses base z, so it assumes a near-level face.
def _ball_rel_paddle(env, paddle_cfg, ball_cfg):
    """(horizontal distance, height of the ball bottom above the paddle face) in the base frame."""
    rel = ball_pos_b(env, SceneEntityCfg(paddle_cfg.name), ball_cfg) - paddle_pos_b(env, paddle_cfg)
    return torch.norm(rel[:, :2], dim=-1), rel[:, 2]


# observations
class BallStateObservation(ManagerTermBase):
    """Ball position + velocity in the base frame, as a (simulated) tracker would deliver it.

    params: delay_range (policy steps, inclusive), pos_noise_std (m), vel_noise_std (m/s), dropout_prob,
            pos_bias_std (m): a constant offset per episode = camera calibration error. The DeepMind table tennis
            study found a 4 cm bias far more harmful than doubling zero-mean noise.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        lo, hi = cfg.params.get("delay_range", (0, 0))
        self._max_delay = int(hi)
        self._hist = torch.zeros(self.num_envs, self._max_delay + 1, 6, device=self.device)
        self._delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._held = torch.zeros(self.num_envs, 6, device=self.device)
        self._bias = torch.zeros(self.num_envs, 3, device=self.device)
        self._idx = torch.arange(self.num_envs, device=self.device)

    def _true(self, env):
        return torch.cat([ball_pos_b(env), ball_vel_b(env)], dim=-1)

    def reset(self, env_ids=None):
        if env_ids is None or isinstance(env_ids, slice):  # Isaac Lab 3.0 passes slice(None) for "all"
            env_ids = self._idx if env_ids is None else self._idx[env_ids]
        true = self._true(self._env)[env_ids]
        self._hist[env_ids] = true.unsqueeze(1)
        self._held[env_ids] = true
        lo, hi = self.cfg.params.get("delay_range", (0, 0))
        self._delay[env_ids] = torch.randint(int(lo), int(hi) + 1, (len(env_ids),), device=self.device)
        self._bias[env_ids] = self.cfg.params.get("pos_bias_std", 0.0) * torch.randn(len(env_ids), 3, device=self.device)

    # once per policy step: push the true state into the history, take the one `delay` steps back, add the
    # per-episode position bias + noise, hold the last output on a dropped frame
    def __call__(self, env, delay_range=(0, 0), pos_noise_std=0.0, vel_noise_std=0.0, dropout_prob=0.0,
                 pos_bias_std=0.0):
        self._hist = torch.roll(self._hist, 1, dims=1)
        self._hist[:, 0] = self._true(env)
        meas = self._hist[self._idx, self._delay].clone()
        meas[:, :3] += self._bias + pos_noise_std * torch.randn_like(meas[:, :3])
        meas[:, 3:] += vel_noise_std * torch.randn_like(meas[:, 3:])
        if dropout_prob > 0.0:
            keep = torch.rand(self.num_envs, device=self.device) >= dropout_prob
            self._held[keep] = meas[keep]
            return self._held.clone()
        self._held[:] = meas
        return meas


class PredictedBallObservation(ManagerTermBase):
    """Ball position + velocity (base frame) the way the real pipeline delivers them.

    Real robot: the newest camera measurement is a few frames old (latency) or missing (dropouts); real/deploy_bounce.py
    predicts it forward to "now" with BallEKF: gravity flight, and an impact on the paddle (from the joints' FK) with
    a nominal restitution. In free flight that is exact; right after a bounce it is a guess until fresh measurements
    arrive.

    Here: every policy step a new measurement arrives with probability 1 - dropout (dropout per episode in
    [0, dropout_max]); the measurement is the true state `latency` steps old (per episode, latency_range). The
    observation is that state predicted forward over its age (gravity, sub-steps of <= 5 ms) with a reflection on the
    current paddle face (e_nom, relative to the paddle's current velocity), plus noise and a constant per-episode
    position bias.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._max_age = int(cfg.params.get("max_age", 8))
        self._hist = torch.zeros(self.num_envs, self._max_age + 1, 6, device=self.device)
        self._lat = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._since = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # steps since the last frame
        self._drop = torch.zeros(self.num_envs, device=self.device)
        self._bias = torch.zeros(self.num_envs, 3, device=self.device)
        self._idx = torch.arange(self.num_envs, device=self.device)
        self._paddle = cfg.params["paddle_cfg"]

    def _true(self, env):
        return torch.cat([ball_pos_b(env), ball_vel_b(env)], dim=-1)

    def reset(self, env_ids=None):
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = self._idx if env_ids is None else self._idx[env_ids]
        self._hist[env_ids] = self._true(self._env)[env_ids].unsqueeze(1)
        lo, hi = self.cfg.params.get("latency_range", (0, 0))
        self._lat[env_ids] = torch.randint(int(lo), int(hi) + 1, (len(env_ids),), device=self.device)
        self._since[env_ids] = 0
        self._drop[env_ids] = self.cfg.params.get("dropout_max", 0.0) * torch.rand(len(env_ids), device=self.device)
        self._bias[env_ids] = self.cfg.params.get("pos_bias_std", 0.0) * torch.randn(len(env_ids), 3, device=self.device)

    def __call__(self, env, paddle_cfg, latency_range=(0, 0), dropout_max=0.0, e_nom=0.82, radius=0.02,
                 pos_noise_std=0.0, vel_noise_std=0.0, pos_bias_std=0.0, max_age=8):
        self._hist = torch.roll(self._hist, 1, dims=1)
        self._hist[:, 0] = self._true(env)
        # got: a new measurement arrived this step; age = latency + consecutive lost frames (steps)
        got = torch.rand(self.num_envs, device=self.device) >= self._drop
        self._since = torch.where(got, torch.zeros_like(self._since), torch.clamp(self._since + 1, max=self._max_age))
        age = torch.clamp(self._lat + self._since, max=self._max_age)
        meas = self._hist[self._idx, age].clone()
        p, v = meas[:, :3], meas[:, 3:]
        # paddle now (base frame): face center, normal, velocity
        robot = env.scene[paddle_cfg.name]
        c = paddle_pos_b(env, paddle_cfg)
        n = paddle_normal_b(env, paddle_cfg)
        vel_w = robot.data.body_link_lin_vel_w if hasattr(robot.data, "body_link_lin_vel_w") else robot.data.body_lin_vel_w
        vw = t(vel_w)[:, paddle_cfg.body_ids[0]]
        vp = quat_apply_inverse(t(robot.data.root_quat_w), vw)
        g = torch.tensor([0.0, 0.0, -9.81], device=self.device)
        # predict from the measurement time to now: sub-steps <= 5 ms with gravity; entering the current face reflects
        # with e_nom on the normal relative velocity (what the real BallEKF does)
        T = age.float() * env.step_dt  # seconds to predict forward
        n_sub = int(max(1, (float(T.max()) / 0.005) + 0.999)) if bool((T > 0).any()) else 0
        if n_sub > 0:
            h = (T / n_sub).unsqueeze(-1)
            for _ in range(n_sub):
                v = v + g * h
                p = p + v * h
                # reflection on the current face (what BallEKF's impact model does with the nominal restitution)
                d = ((p - c) * n).sum(-1) - radius
                vr = v - vp
                vn = (vr * n).sum(-1)
                hit = (d < 0) & (vn < 0)
                if bool(hit.any()):
                    v = torch.where(hit.unsqueeze(-1), v - ((1.0 + e_nom) * vn).unsqueeze(-1) * n, v)
                    p = torch.where(hit.unsqueeze(-1), p - d.unsqueeze(-1) * n, p)
        p = p + self._bias + pos_noise_std * torch.randn_like(p)
        v = v + vel_noise_std * torch.randn_like(v)
        return torch.cat([p, v], dim=-1)


class KalmanBallObservation(ManagerTermBase):
    """Ball state (base frame) from a small Kalman filter fed like the real one.

    The real BallEKF only gets noisy positions; after a bounce its velocity needs several frames to settle (MuJoCo,
    deploy code: velocity error p90 0.42 m/s 40-60 ms after an impact at 90 fps, 1.26 m/s at 45 fps). Per env: two
    camera frames per policy step (~100 fps), each lost with the episode's dropout probability, measure the true
    position `latency` steps ago + noise. A constant-acceleration filter per axis (gravity known, random acceleration
    q_acc) fuses them at their (delayed) times; flight is predicted with gravity and a reflection on the paddle face
    (its pose at that time) with the nominal restitution, widening the velocity covariance by impact_vel_std (as
    BallEKF does). The observation is the filter state predicted forward over the latency to now (gravity + reflection
    on the current face), plus a small extra noise and a constant per-episode position bias.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        lo, hi = cfg.params.get("latency_range", (0, 0))
        self._L = int(hi) + 2
        N, dev = self.num_envs, self.device
        self._hist = torch.zeros(N, self._L, 6, device=dev)  # true ball (p, v), newest first
        self._phist = torch.zeros(N, self._L, 9, device=dev)  # paddle (c, n, v), newest first
        self._lat = torch.zeros(N, dtype=torch.long, device=dev)
        self._drop = torch.zeros(N, device=dev)
        self._bias = torch.zeros(N, 3, device=dev)
        self._x = torch.zeros(N, 6, device=dev)
        self._P = torch.zeros(N, 3, device=dev)  # per-axis covariance [P11, P12, P22] (same for x, y, z)
        self._idx = torch.arange(N, device=dev)
        self._g = torch.tensor([0.0, 0.0, -9.81], device=dev)

    def _true(self, env):
        return torch.cat([ball_pos_b(env), ball_vel_b(env)], dim=-1)

    def _paddle(self, env):
        pc = self.cfg.params["paddle_cfg"]
        robot = env.scene[pc.name]
        c = paddle_pos_b(env, pc)
        n = paddle_normal_b(env, pc)
        vel_w = robot.data.body_link_lin_vel_w if hasattr(robot.data, "body_link_lin_vel_w") else robot.data.body_lin_vel_w
        vp = quat_apply_inverse(t(robot.data.root_quat_w), t(vel_w)[:, pc.body_ids[0]])
        return torch.cat([c, n, vp], dim=-1)

    def reset(self, env_ids=None):
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = self._idx if env_ids is None else self._idx[env_ids]
        tr = self._true(self._env)[env_ids]
        self._hist[env_ids] = tr.unsqueeze(1)
        self._phist[env_ids] = self._paddle(self._env)[env_ids].unsqueeze(1)
        self._x[env_ids] = tr
        self._x[env_ids, 3:] += 0.3 * torch.randn(len(env_ids), 3, device=self.device)  # a young track (real: just seen)
        R = self.cfg.params.get("meas_std", 0.005) ** 2
        self._P[env_ids] = torch.tensor([R, 0.0, 0.3 ** 2], device=self.device)
        lo, hi = self.cfg.params.get("latency_range", (0, 0))
        self._lat[env_ids] = torch.randint(int(lo), int(hi) + 1, (len(env_ids),), device=self.device)
        self._drop[env_ids] = self.cfg.params.get("dropout_max", 0.0) * torch.rand(len(env_ids), device=self.device)
        self._bias[env_ids] = self.cfg.params.get("pos_bias_std", 0.0) * torch.randn(len(env_ids), 3, device=self.device)

    # Kalman predict: advance by dt in sub-steps <= 5 ms with gravity, reflect on the face. cov=True also advances the
    # covariance (per axis [P11, P12, P22], same for x, y, z): constant acceleration + process noise q; an impact adds
    # imp_var to the velocity variance so the post-impact measurements are trusted faster.
    def _flight(self, p, v, P, dt, pad, e_nom, radius, q, imp_var, cov: bool):
        """Predict (p, v[, P]) by dt (tensor (N,) or float) with gravity and a reflection on the face `pad`."""
        dt = torch.as_tensor(dt, device=self.device, dtype=p.dtype).expand(p.shape[0])
        T = float(dt.max())
        if T <= 0:
            return p, v, P
        n_sub = max(1, int(T / 0.005 + 0.999))
        h = (dt / n_sub).unsqueeze(-1)
        c, nn, vp = pad[:, :3], pad[:, 3:6], pad[:, 6:9]
        for _ in range(n_sub):
            v = v + self._g * h
            p = p + v * h
            d = ((p - c) * nn).sum(-1) - radius
            vn = ((v - vp) * nn).sum(-1)
            hit = (d < 0) & (vn < 0)
            if bool(hit.any()):
                v = torch.where(hit.unsqueeze(-1), v - ((1.0 + e_nom) * vn).unsqueeze(-1) * nn, v)
                p = torch.where(hit.unsqueeze(-1), p - d.unsqueeze(-1) * nn, p)
                if cov:
                    P = P.clone()
                    P[:, 2] = torch.where(hit, P[:, 2] + imp_var, P[:, 2])
        if cov:
            d1 = dt
            P11, P12, P22 = P[:, 0], P[:, 1], P[:, 2]
            P = torch.stack([P11 + 2 * d1 * P12 + d1 * d1 * P22 + q * d1 ** 4 / 4,
                             P12 + d1 * P22 + q * d1 ** 3 / 2,
                             P22 + q * d1 * d1], -1)
        return p, v, P

    # Kalman update with the position measurement z. K1 / K2 are the position / velocity gains: velocity is not
    # measured, it comes from K2 times the position residual. Envs with keep=False (frame lost) are not updated.
    def _update(self, z, keep, R):
        P11, P12, P22 = self._P[:, 0], self._P[:, 1], self._P[:, 2]
        S = P11 + R
        K1, K2 = P11 / S, P12 / S
        y = z - self._x[:, :3]
        k = keep.float().unsqueeze(-1)
        self._x = torch.cat([self._x[:, :3] + k * K1.unsqueeze(-1) * y, self._x[:, 3:] + k * K2.unsqueeze(-1) * y], -1)
        newP = torch.stack([(1 - K1) * P11, (1 - K1) * P12, P22 - K2 * P12], -1)
        self._P = torch.where(keep.unsqueeze(-1), newP, self._P)

    def __call__(self, env, paddle_cfg, latency_range=(0, 0), dropout_max=0.0, e_nom=0.82, radius=0.02,
                 meas_std=0.005, q_acc=4.0, impact_vel_std=0.8, pos_noise_std=0.0, vel_noise_std=0.0,
                 pos_bias_std=0.0):
        self._hist = torch.roll(self._hist, 1, dims=1)
        self._phist = torch.roll(self._phist, 1, dims=1)
        self._hist[:, 0] = self._true(env)
        self._phist[:, 0] = self._paddle(env)
        # two camera frames per policy step (~100 fps): the measurement is the true position `latency` steps ago +
        # meas_std noise, each frame lost with the episode's dropout rate. The filter lags `latency` steps behind now.
        D = env.step_dt
        q, imp_var, R = q_acc ** 2, impact_vel_std ** 2, meas_std ** 2
        lat = self._lat
        pad_then = self._phist[self._idx, lat]  # the face at the (delayed) filter time
        # filter time = now - latency; two frames this step: at -D/2 and 0 (relative to the filter time)
        h_old, h_new = self._hist[self._idx, lat], self._hist[self._idx, torch.clamp(lat + 1, max=self._L - 1)]
        z1 = 0.5 * (h_old[:, :3] + h_new[:, :3]) + meas_std * torch.randn_like(h_old[:, :3])
        z2 = h_old[:, :3] + meas_std * torch.randn_like(h_old[:, :3])
        # per frame: predict half a step (_flight), then update (_update)
        p, v, P = self._flight(self._x[:, :3], self._x[:, 3:], self._P, 0.5 * D, pad_then, e_nom, radius, q, imp_var, True)
        self._x, self._P = torch.cat([p, v], -1), P
        self._update(z1, torch.rand(self.num_envs, device=self.device) >= self._drop, R)
        p, v, P = self._flight(self._x[:, :3], self._x[:, 3:], self._P, 0.5 * D, pad_then, e_nom, radius, q, imp_var, True)
        self._x, self._P = torch.cat([p, v], -1), P
        self._update(z2, torch.rand(self.num_envs, device=self.device) >= self._drop, R)
        # what the policy sees: the filter state predicted over the latency to now, on the current face
        p, v, _ = self._flight(self._x[:, :3].clone(), self._x[:, 3:].clone(), None, lat.float() * D,
                               self._phist[:, 0], e_nom, radius, q, imp_var, False)
        p = p + self._bias + pos_noise_std * torch.randn_like(p)
        v = v + vel_noise_std * torch.randn_like(v)
        return torch.cat([p, v], dim=-1)


# events
_FK_CACHE: dict = {}


def _paddle_fk(urdf: str, tip: str):
    if (urdf, tip) not in _FK_CACHE:
        from ..urdf_fk import UrdfChain

        _FK_CACHE[(urdf, tip)] = UrdfChain(urdf, tip_link=tip)
    return _FK_CACHE[(urdf, tip)]


def reset_ball_mixture(env, env_ids, home, radius: float, high_range, low_range, low_prob: float, xy_range: float,
                       vel_xy: float, vel_z, ball_cfg: SceneEntityCfg = BALL, rest_prob: float = 0.0,
                       rest_xy: float = 0.04, rest_joint_range: float = 0.03, urdf: str = "", tip: str = "",
                       joint_names: tuple = ()):
    """Bounce start: with probability low_prob the ball is put (almost) onto the paddle (a drop of low_range m: the
    policy must launch it), otherwise it is dropped / tossed from high_range m above the face (by hand).
    home: paddle face center at the home pose (base frame = env frame, the robot base sits at the env origin)."""
    ball = env.scene[ball_cfg.name]
    if isinstance(env_ids, slice) or env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n, dev = len(env_ids), env.device
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev)  # noqa: E731
    # start kinds: low = small drop onto the paddle (3-6 cm); rest = lying still on the face; otherwise a hand drop
    # (10-45 cm above the face, +-5 cm horizontal, small initial velocity). Drawn per env per episode.
    low = torch.rand(n, device=dev) < low_prob
    h = torch.where(low, u(*low_range), u(*high_range))
    pos = torch.stack([home[0] + u(-xy_range, xy_range), home[1] + u(-xy_range, xy_range), home[2] + radius + h], -1)
    pos = pos + env.scene.env_origins[env_ids]
    vel = torch.zeros(n, 6, device=dev)
    vel[:, 0], vel[:, 1] = u(-vel_xy, vel_xy), u(-vel_xy, vel_xy)
    vel[:, 2] = torch.where(low, torch.zeros(n, device=dev), u(*vel_z))
    if rest_prob > 0.0:
        # ball lying still on the face (zero velocity, random spot): the policy has to launch it itself. The arm gets
        # its own random joint offsets and the ball is put exactly onto the face of that pose (numpy FK of the same
        # URDF), 0.8 mm above it.
        rest = (torch.rand(n, device=dev) < rest_prob) & ~low
        if bool(rest.any()):
            robot = env.scene["robot"]
            ids = env_ids[rest]
            jidx = robot.find_joints(list(joint_names), preserve_order=True)[0]
            q_all = t(robot.data.default_joint_pos)[ids].clone()
            off = (torch.rand(len(ids), len(jidx), device=dev) * 2 - 1) * rest_joint_range
            q_all[:, jidx] += off
            write_joint_state(robot, q_all, torch.zeros_like(q_all), env_ids=ids)
            chain = _paddle_fk(urdf, tip)
            qa = q_all[:, jidx].cpu().numpy()
            xy = ((torch.rand(len(ids), 2) * 2 - 1) * rest_xy).numpy()
            pts = []
            for k in range(len(ids)):
                T = chain.fk(qa[k])
                pts.append(T[:3, 3] + T[:3, :3] @ [xy[k, 0], xy[k, 1], radius + 0.0008])
            pos[rest] = torch.tensor(pts, dtype=pos.dtype, device=dev) + env.scene.env_origins[ids]
            vel[rest] = 0.0
    if hasattr(ball.data, "default_root_pose"):  # Isaac Lab 3.0
        quat = ball.data.default_root_pose.torch[env_ids][:, 3:7]
        ball.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], -1), env_ids=env_ids)
        ball.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
    else:
        quat = ball.data.default_root_state[env_ids, 3:7]
        ball.write_root_pose_to_sim(torch.cat([pos, quat], -1), env_ids=env_ids)
        ball.write_root_velocity_to_sim(vel, env_ids=env_ids)


# rewards
def ball_over_paddle(env, std: float, radius: float, paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    """1 when the FLYING ball is right above the paddle center, decays with horizontal distance.
    Only counted while the ball is in the air, otherwise "hold the ball still on the paddle" would pay as well."""
    d_xy, h = _ball_rel_paddle(env, paddle_cfg, ball_cfg)
    airborne = ((h - radius) > 0.01).float()
    return airborne * torch.exp(-((d_xy / std) ** 2))


def ball_resting(env, radius: float, paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    """1 while the ball lies (almost) still on the paddle: penalized so the policy keeps it bouncing."""
    _, h = _ball_rel_paddle(env, paddle_cfg, ball_cfg)
    vz = ball_vel_b(env, SceneEntityCfg(paddle_cfg.name), ball_cfg)[:, 2]
    return (((h - radius) < 0.01) & (vz.abs() < 0.3)).float()


# not used by any task (bounce uses BallApexEvent below)
def ball_apex_height(env, target: float, std: float, radius: float, paddle_cfg: SceneEntityCfg,
                     ball_cfg: SceneEntityCfg = BALL):
    """Rewards the ball for peaking at `target` m above the paddle (only counted near the apex)."""
    _, h = _ball_rel_paddle(env, paddle_cfg, ball_cfg)
    vz = ball_vel_b(env, SceneEntityCfg(paddle_cfg.name), ball_cfg)[:, 2]
    near_apex = (vz.abs() < 0.4).float()
    return near_apex * torch.exp(-(((h - radius) - target) / std) ** 2)


class PaddleHit(ManagerTermBase):
    """+1 on the step where the ball's vertical velocity flips from down to up while touching the paddle.

    min_up_speed: only hits that send the ball up at least this fast count (v = sqrt(2 g h): 1.4 m/s ~ 10 cm).
    An ungated "+1 per hit" is exploited by dribbling the ball 2 cm high at 8 Hz.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev_vz = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._prev_vz[env_ids] = 0.0

    def __call__(self, env, paddle_cfg: SceneEntityCfg, radius: float, paddle_radius: float,
                 min_up_speed: float = 0.1, ball_cfg: SceneEntityCfg = BALL):
        d_xy, h = _ball_rel_paddle(env, paddle_cfg, ball_cfg)
        vz = ball_vel_b(env, SceneEntityCfg(paddle_cfg.name), ball_cfg)[:, 2]
        # valid hit: ball was falling (vz < -0.1), now moves up at >= min_up_speed, ball center closer than
        # radius + 3 cm to the face center, horizontally on the face. _prev_vz keeps the last step.
        hit = (self._prev_vz < -0.1) & (vz > min_up_speed) & (h < radius + 0.03) & (d_xy < paddle_radius)
        self._prev_vz[:] = vz
        return hit.float()


class BallApexEvent(ManagerTermBase):
    """Scores every bounce once, at its apex: exp(-((apex - target) / std)^2), apex measured above the paddle face.

    Pays per bounce and only for the wanted height, so neither low dribbling nor holding the ball pays.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev_vz = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._prev_vz[env_ids] = 0.0

    def __call__(self, env, target: float, std: float, radius: float, paddle_cfg: SceneEntityCfg,
                 ball_cfg: SceneEntityCfg = BALL):
        _, h = _ball_rel_paddle(env, paddle_cfg, ball_cfg)
        vz = ball_vel_b(env, SceneEntityCfg(paddle_cfg.name), ball_cfg)[:, 2]
        # apex: vz > 0 on the last step, <= 0 now. Scored once per bounce on the ball bottom height vs target.
        apex = (self._prev_vz > 0.0) & (vz <= 0.0)
        self._prev_vz[:] = vz
        return apex.float() * torch.exp(-(((h - radius) - target) / std) ** 2)


def _ball_vel_rel_paddle(env, paddle_cfg, ball_cfg):
    """Ball velocity relative to the paddle's center, world frame (m/s)."""
    robot, ball = env.scene[paddle_cfg.name], env.scene[ball_cfg.name]
    return t(ball.data.root_lin_vel_w) - t(robot.data.body_lin_vel_w)[:, paddle_cfg.body_ids[0]]


def ball_centered(env, std: float, paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    """1 when the ball (flying or resting) is above the face center, decays with horizontal distance."""
    d_xy, _ = _ball_rel_paddle(env, paddle_cfg, ball_cfg)
    return torch.exp(-((d_xy / std) ** 2))


def ball_rest_centered(env, std: float, radius: float, rest_height: float, rest_speed: float,
                       paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    """The goal state of the catch task: ball resting on the face (low, slow relative to the paddle), near the center."""
    d_xy, h = _ball_rel_paddle(env, paddle_cfg, ball_cfg)
    v = torch.norm(_ball_vel_rel_paddle(env, paddle_cfg, ball_cfg), dim=-1)
    resting = ((h - radius) < rest_height) & (v < rest_speed)
    return resting.float() * torch.exp(-((d_xy / std) ** 2))


def ball_height_above_face(env, radius: float, max_height: float, paddle_cfg: SceneEntityCfg,
                           ball_cfg: SceneEntityCfg = BALL):
    """Height (m) of the ball bottom above the face, clipped: penalized so bounces die out (no active bouncing)."""
    _, h = _ball_rel_paddle(env, paddle_cfg, ball_cfg)
    return torch.clamp(h - radius, 0.0, max_height)


def ball_speed_rel_paddle(env, paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    """|ball velocity - paddle velocity| (m/s): bouncing and rolling both count."""
    return torch.norm(_ball_vel_rel_paddle(env, paddle_cfg, ball_cfg), dim=-1)


def paddle_tilt(env, paddle_cfg: SceneEntityCfg):
    """0 when the face is level, grows as the paddle tilts."""
    return 1.0 - paddle_normal_b(env, paddle_cfg)[:, 2]


def paddle_drift(env, home: tuple[float, float, float], paddle_cfg: SceneEntityCfg):
    """Distance (m) of the paddle center from its home position: keeps the rally in the middle of the workspace."""
    return torch.norm(paddle_pos_b(env, paddle_cfg) - torch.tensor(home, device=env.device), dim=-1)


# terminations
# True ends the episode: ball center below the paddle center by margin (missed), or less than 6 cm above the table
def ball_dropped(env, margin: float, paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    """The ball center went below the paddle face (missed) or close to the table."""
    _, h = _ball_rel_paddle(env, paddle_cfg, ball_cfg)
    z = ball_pos_b(env, SceneEntityCfg(paddle_cfg.name), ball_cfg)[:, 2]
    return (h < -margin) | (z < 0.06)


# ball farther than max_dist horizontally from the paddle home center
def ball_out_of_reach(env, max_dist: float, home: tuple[float, float, float], ball_cfg: SceneEntityCfg = BALL):
    p = ball_pos_b(env, ROBOT, ball_cfg)
    return torch.norm(p[:, :2] - torch.tensor(home[:2], device=env.device), dim=-1) > max_dist
