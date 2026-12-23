"""Table-tennis return terms (spec.RETURN, docs/demo3_table_tennis.md): the player pushes the ball gently from 1.5-2 m
straight in front, the robot blocks it back with the forward-facing paddle.

  BallAeroAction         no policy action: every physics step the air forces on the ball (drag, Magnus, buoyancy)
  reset_incoming_ball    the player's shot (a lob of random flight time, or a push): from the player's hand, aimed with
                         drag, spin and gravity at a point around the ready face; spin and air parameters per episode
  ReturnBallObservation  the ball as the side D435i delivers it: seen only in front of the robot (x < VIS_X_MAX),
                         delayed, noisier along y (its depth axis), missing frames, through a small Kalman filter;
                         + a "seen" flag (before that the policy gets a fixed placeholder)
  TableTennisJudge       termination term that also keeps score: hit (ball came at the face and left it), returned
                         (after the hit the ball is 12 cm off the face -> predicted where it crosses the player's plane,
                         scored against the target), missed (ball behind the paddle or on the table without a hit)
  rewards                tt_hit / tt_return / tt_miss read the judge; tt_track (paddle onto the ball's line) and tt_face
                         (face turned so that a reflection goes to the target) guide the policy before the hit
All positions / velocities in the robot base frame (= env frame: the robot sits at the env origin, not rotated).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils import configclass

from ..compat import QUAT_XYZW, body_masses, set_body_force_world, t, write_root_state
from .ball import BALL, ball_pos_b, ball_vel_b, paddle_normal_b, paddle_pos_b

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _state(env):
    """Per-env state shared by the terms of this module (made on first use)."""
    st = getattr(env, "_tt", None)
    if st is None:
        N, dev = env.num_envs, env.device
        z = lambda *s: torch.zeros(N, *s, device=dev)  # noqa: E731
        st = {"drag": z() + 0.13, "magnus": z() + 0.005, "g": z() + 9.6, "aim": z(3), "score": z(), "prev_vn": z(),
              "hit": z().bool(), "returned": z().bool(), "missed": z().bool(),
              "hit_now": z().bool(), "ret_now": z().bool(), "miss_now": z().bool(), "hit_vn": z(), "hit_x": z(), "prev_pv": z(3), "end_at": z().long() - 1,
              # running totals for logging / checks (never reset; the flags above are cleared when an env resets)
              "n_hit": z(1).sum(), "n_ret": z(1).sum(), "n_miss": z(1).sum(), "sum_score": z(1).sum(), "n_good": z(1).sum(),
              # play this ball? (its path crosses the hit zone), the return target (where the player is), shot kind
              "in_zone": z().bool() | True, "target": z(3), "target_set": False, "kind": z().long()}
        env._tt = st
    return st


def _accel(v, w, k, km, g):
    """Ball acceleration in flight: gravity (effective g), drag -k|v|v, Magnus km (w x v). Shapes (n, 3), (n,)."""
    a = -k[:, None] * v.norm(dim=-1, keepdim=True) * v + km[:, None] * torch.cross(w, v, dim=-1)
    a[:, 2] -= g
    return a


def _fly_to_x(p, v, w, k, km, g, x_stop, direction: float, dt=0.01, t_max=1.2, z_floor=-1.0):
    """Integrate (fixed number of steps, no GPU sync) until the ball crosses the plane x = x_stop moving in
    `direction` (-1: toward the robot, +1: away). Returns (crossing point, crossing time, crossed) -- linearly
    interpolated inside the step. Balls that reach z_floor first are 'not crossed'."""
    n = p.shape[0]
    p, v = p.clone(), v.clone()
    pc, tc = p.clone(), torch.zeros(n, device=p.device)
    done = torch.zeros(n, dtype=torch.bool, device=p.device)
    crossed = torch.zeros_like(done)
    for i in range(int(round(t_max / dt))):
        a = _accel(v, w, k, km, g)
        v1 = v + a * dt
        p1 = p + 0.5 * (v + v1) * dt
        s0, s1 = direction * (p[:, 0] - x_stop), direction * (p1[:, 0] - x_stop)
        cross = (~done) & (s0 < 0) & (s1 >= 0)
        f = (-s0 / (s1 - s0).clamp(min=1e-9)).clamp(0, 1)[:, None]
        pc = torch.where(cross[:, None], p + f * (p1 - p), pc)
        tc = torch.where(cross, i * dt + f[:, 0] * dt, tc)
        crossed = crossed | cross
        done = done | cross | (p1[:, 2] < z_floor)
        p, v = torch.where(done[:, None], p, p1), torch.where(done[:, None], v, v1)
    return pc, tc, crossed


# air forces: a zero-dimensional action term (apply_actions runs every physics step)
class BallAeroAction(ActionTerm):
    cfg: BallAeroActionCfg

    def __init__(self, cfg: BallAeroActionCfg, env):
        super().__init__(cfg, env)
        self._raw = torch.zeros(self.num_envs, 0, device=self.device)
        self._m = None

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor):
        pass

    def apply_actions(self):
        if self._m is None:  # after the startup mass randomization
            self._m = body_masses(self._asset)[:, :1].to(self.device)
        st = _state(self._env)
        v, w = t(self._asset.data.root_lin_vel_w), t(self._asset.data.root_ang_vel_w)
        a = _accel(v, w, st["drag"], st["magnus"], st["g"])
        a[:, 2] += 9.81  # PhysX applies 9.81 itself: here only the difference (buoyancy / added mass) + drag + Magnus
        set_body_force_world(self._asset, (self._m * a).unsqueeze(1))


@configclass
class BallAeroActionCfg(ActionTermCfg):
    class_type: type = BallAeroAction
    asset_name: str = "ball"


# the player's shot
def _make_shots(n, dev, ready_face, spawn_x, spawn_y, spawn_dz, aim_dy, aim_dz, spin_max, drag_k, magnus_k,
                gravity_eff, speed=None, flight_t=None):
    """n random player shots (base frame): start point, start velocity aimed by shooting (drag, Magnus, gravity),
    spin, air parameters, aim point."""
    U = lambda r: r[0] + (r[1] - r[0]) * torch.rand(n, device=dev)  # noqa: E731
    rf = torch.tensor(ready_face, device=dev, dtype=torch.float32)
    p0 = torch.stack([U(spawn_x), U(spawn_y), rf[2] + U(spawn_dz)], -1)
    aim = torch.stack([rf[0].expand(n), rf[1] + U(aim_dy), rf[2] + U(aim_dz)], -1)
    k, km, g = U(drag_k), U(magnus_k), U(gravity_eff)
    w = torch.stack([U((-0.3, 0.3)), U((-1.0, 1.0)), U((-0.5, 0.5))], -1) * spin_max  # mostly top / back spin
    d = aim - p0
    T = U(flight_t) if flight_t is not None else d.norm(dim=-1) / U(speed)
    v = d / T[:, None]
    v[:, 2] += 0.5 * g * T
    for _ in range(4):  # shooting: correct the miss in y / z
        pc, tc, ok = _fly_to_x(p0, v, w, k, km, g, float(rf[0]), direction=-1.0, dt=0.004, t_max=1.2)
        err = torch.where(ok[:, None], pc - aim, torch.zeros_like(pc))
        v[:, 1:] -= err[:, 1:] / tc.clamp(min=0.1)[:, None]
    return {"p0": p0, "v": v, "w": w, "k": k, "km": km, "g": g, "aim": aim}


def reset_incoming_ball(env, env_ids, ready_face, spawn_x, spawn_y, spawn_dz, aim_dy, aim_dz, spin_max,
                        drag_k, magnus_k, gravity_eff, speed=None, flight_t=None, pool_size: int = 32768,
                        ball_cfg: SceneEntityCfg = BALL):
    """The player's shot: a lob of `flight_t` s (sets its height), or a push at `speed`. Shots come from a pool made
    once (shooting is slow), each with its own spin and air parameters."""
    st = _state(env)
    ball = env.scene[ball_cfg.name]
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    n, dev = len(env_ids), env.device
    if "pool" not in st:
        st["pool"] = _make_shots(pool_size, dev, ready_face, spawn_x, spawn_y, spawn_dz, aim_dy, aim_dz, spin_max,
                                 drag_k, magnus_k, gravity_eff, speed, flight_t)
    P = st["pool"]
    i = torch.randint(0, P["p0"].shape[0], (n,), device=dev)
    st["drag"][env_ids], st["magnus"][env_ids], st["g"][env_ids], st["aim"][env_ids] = P["k"][i], P["km"][i], P["g"][i], P["aim"][i]
    for key in ("hit", "returned", "missed", "hit_now", "ret_now", "miss_now"):
        st[key][env_ids] = False
    st["score"][env_ids] = 0.0
    st["prev_vn"][env_ids] = 0.0
    st["prev_pv"][env_ids] = 0.0
    st["end_at"][env_ids] = -1
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0] if QUAT_XYZW else [1.0, 0.0, 0.0, 0.0], device=dev).expand(n, 4)
    state = torch.cat([P["p0"][i] + env.scene.env_origins[env_ids], quat, P["v"][i], P["w"][i]], -1)
    write_root_state(ball, state, env_ids=env_ids)


def in_sector(p, zone):
    """p (..., 3) inside a cylindrical sector {"r": (lo, hi), "phi_deg": max |azimuth| from +x, "z": (lo, hi)}."""
    r = torch.hypot(p[..., 0], p[..., 1])
    phi = torch.rad2deg(torch.atan2(p[..., 1], p[..., 0])).abs()
    return ((r >= zone["r"][0]) & (r <= zone["r"][1]) & (phi <= zone["phi_deg"])
            & (p[..., 2] >= zone["z"][0]) & (p[..., 2] <= zone["z"][1]))


def sector_out_dist(p, zone):
    """How far (m) p is outside the sector (0 inside): radial, height and arc-length excess combined."""
    r = torch.hypot(p[..., 0], p[..., 1])
    phi = torch.atan2(p[..., 1], p[..., 0]).abs()
    dr = torch.maximum(zone["r"][0] - r, r - zone["r"][1]).clamp(min=0.0)
    dz = torch.maximum(zone["z"][0] - p[..., 2], p[..., 2] - zone["z"][1]).clamp(min=0.0)
    da = r * (phi - torch.deg2rad(torch.tensor(float(zone["phi_deg"])))).clamp(min=0.0)
    return torch.sqrt(dr * dr + dz * dz + da * da)


def _path_crosses(p0, v, w, k, km, g, zone, offset=(0.0, 0.0, 0.0), dt=0.002, t_max=1.6):
    """Does the free-flight path (drag, Magnus) pass through the zone before it hits the table? The zone is where the
    PADDLE CENTRE can be: the ball centre is tested at p - offset (offset = ball radius along the ready normal)."""
    off = torch.tensor(offset, device=p0.device, dtype=p0.dtype)
    p, v = p0.clone(), v.clone()
    hit = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
    alive = torch.ones_like(hit)
    for _ in range(int(round(t_max / dt))):
        a = _accel(v, w, k, km, g)
        v1 = v + a * dt
        p = p + 0.5 * (v + v1) * dt
        v = v1
        alive = alive & (p[:, 2] > 0.02) & (p[:, 0] > -0.2)
        hit = hit | (alive & in_sector(p - off, zone))
    return hit


def _make_shots_zone(n, dev, ready_face, hit_zone, mix, frontal_dy, out_near, out_far, spawn_x, spawn_y, spawn_dz,
                     flight_t, spin_max, drag_k, magnus_k, gravity_eff, target_z, ball_offset=(0.0, 0.0, 0.0)):
    """Shots: an aim point by kind (0 frontal, 1 anywhere in the hit zone, 2 just outside, 3 clearly out), a lob of
    random flight time from the player's hand through it (shooting with drag / spin / g), the label "play it" from the
    true path, and the return target = the player's position."""
    U = lambda r, m=n: r[0] + (r[1] - r[0]) * torch.rand(m, device=dev)  # noqa: E731
    kind = torch.multinomial(torch.tensor(mix, device=dev, dtype=torch.float32), n, replacement=True)
    rz, pm, zz = hit_zone["r"], float(hit_zone["phi_deg"]), hit_zone["z"]
    r = U(rz)
    phi = torch.deg2rad(U((-pm, pm)))
    aim = torch.stack([r * torch.cos(phi), r * torch.sin(phi), U(zz)], -1)
    # frontal: y near the ready face's, x from the zone's radius range at that y
    yf = ready_face[1] + U((-frontal_dy, frontal_dy))
    xf = torch.sqrt((r * r - yf * yf).clamp(min=0.0))
    aim = torch.where((kind == 0)[:, None], torch.stack([xf, yf, aim[:, 2]], -1), aim)
    # outside: push r, phi or z beyond a random side by d
    d = torch.where(kind == 2, U(out_near), U(out_far))
    side = torch.randint(0, 6, (n,), device=dev)
    r_o = torch.where(side == 0, rz[0] - d, torch.where(side == 1, rz[1] + d, r))
    r_o = r_o.clamp(min=0.05)
    sgn = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    phi_o = torch.where((side == 2) | (side == 3), sgn * (torch.deg2rad(torch.tensor(pm, device=dev)) + d / r_o), phi)
    z_o = torch.where(side == 4, zz[0] - d, torch.where(side == 5, zz[1] + d, aim[:, 2])).clamp(min=0.04)
    aim_o = torch.stack([r_o * torch.cos(phi_o), r_o * torch.sin(phi_o), z_o], -1)
    aim = torch.where((kind >= 2)[:, None], aim_o, aim)
    aim = aim + torch.tensor(ball_offset, device=dev, dtype=torch.float32)  # the zone is for the paddle centre
    rf = torch.tensor(ready_face, device=dev, dtype=torch.float32)
    p0 = torch.stack([U(spawn_x), U(spawn_y), rf[2] + U(spawn_dz)], -1)
    k, km, g = U(drag_k), U(magnus_k), U(gravity_eff)
    w = torch.stack([U((-0.4, 0.4)), U((-1.0, 1.0)), U((-0.6, 0.6))], -1) * spin_max * torch.rand(n, 1, device=dev)
    T = U(flight_t)
    v = (aim - p0) / T[:, None]
    v[:, 2] += 0.5 * g * T
    for _ in range(4):  # shooting: correct the miss in y / z at the aim point's x
        pc, tc, ok = _fly_to_x(p0, v, w, k, km, g, aim[:, 0], direction=-1.0, dt=0.004, t_max=1.6)
        err = torch.where(ok[:, None], pc - aim, torch.zeros_like(pc))
        v[:, 1:] -= err[:, 1:] / tc.clamp(min=0.1)[:, None]
    play = _path_crosses(p0, v, w, k, km, g, hit_zone, ball_offset)
    target = torch.stack([p0[:, 0], p0[:, 1], torch.full_like(p0[:, 0], target_z)], -1)
    return {"p0": p0, "v": v, "w": w, "k": k, "km": km, "g": g, "aim": aim, "play": play, "kind": kind,
            "target": target}


def reset_incoming_ball_zone(env, env_ids, ready_face, hit_zone, mix, frontal_dy, out_near, out_far, spawn_x, spawn_y,
                             spawn_dz, flight_t, spin_max, drag_k, magnus_k, gravity_eff, target_z,
                             ball_offset=(0.0, 0.0, 0.0), pool_size: int = 65536, ball_cfg: SceneEntityCfg = BALL):
    """Reset: a shot from the pool (made once) with its label (play it or stay calm) and its return target."""
    st = _state(env)
    ball = env.scene[ball_cfg.name]
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    n, dev = len(env_ids), env.device
    if "pool" not in st:
        st["pool"] = _make_shots_zone(pool_size, dev, ready_face, hit_zone, mix, frontal_dy, out_near, out_far, spawn_x,
                                      spawn_y, spawn_dz, flight_t, spin_max, drag_k, magnus_k, gravity_eff, target_z,
                                      ball_offset)
        P = st["pool"]
        for kk, name in enumerate(("frontal", "zone", "near out", "far out")):
            m = P["kind"] == kk
            print(f"[shots] {name:9s} {m.float().mean().item():.0%} of the pool, played (path crosses the hit zone) "
                  f"{P['play'][m].float().mean().item():.0%}")
        st["target_set"] = True
    P = st["pool"]
    i = torch.randint(0, P["p0"].shape[0], (n,), device=dev)
    st["drag"][env_ids], st["magnus"][env_ids], st["g"][env_ids], st["aim"][env_ids] = P["k"][i], P["km"][i], P["g"][i], P["aim"][i]
    st["in_zone"][env_ids], st["target"][env_ids], st["kind"][env_ids] = P["play"][i], P["target"][i], P["kind"][i]
    for key in ("hit", "returned", "missed", "hit_now", "ret_now", "miss_now"):
        st[key][env_ids] = False
    st["score"][env_ids] = 0.0
    st["prev_vn"][env_ids] = 0.0
    st["prev_pv"][env_ids] = 0.0
    st["end_at"][env_ids] = -1
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0] if QUAT_XYZW else [1.0, 0.0, 0.0, 0.0], device=dev).expand(n, 4)
    state = torch.cat([P["p0"][i] + env.scene.env_origins[env_ids], quat, P["v"][i], P["w"][i]], -1)
    write_root_state(ball, state, env_ids=env_ids)


# observation: the ball through the side D435i
class ReturnBallObservation(ManagerTermBase):
    """(p, v, seen) of the ball, base frame, 7 dims. Two camera frames per policy step (~100 fps) of the TRUE position
    `latency` steps ago, kept only if the ball is in the camera's view (x < vis_x, vis_z[0] < z < vis_z[1]) and the frame
    is not dropped; per-axis noise (y = the D435i's depth axis) and a constant per-episode bias. A per-axis constant-
    velocity Kalman filter with gravity (velocity prior: toward the robot at 3.5 m/s, wide) fuses them; the output is
    predicted over the latency to now. Until 2 frames were seen: placeholder (x = 1.0 m at the ready face's y / z,
    v = 0) and seen = 0. The real deploy must build the same 7 numbers."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        lo, hi = cfg.params.get("latency_range", (0, 0))
        self._L = int(hi) + 2
        N, dev = self.num_envs, self.device
        self._hist = torch.zeros(N, self._L, 3, device=dev)
        self._lat = torch.zeros(N, dtype=torch.long, device=dev)
        self._drop = torch.zeros(N, device=dev)
        self._visx = torch.ones(N, device=dev)
        self._R = torch.ones(N, 3, device=dev) * 1e-4
        self._bias = torch.zeros(N, 3, device=dev)
        self._x = torch.zeros(N, 6, device=dev)
        self._P11, self._P12, self._P22 = (torch.zeros(N, 3, device=dev) for _ in range(3))
        self._n = torch.zeros(N, dtype=torch.long, device=dev)
        self._idx = torch.arange(N, device=dev)
        # the real camera's view (logs/calib/cams_to_base.json): the ball must be inside BOTH infrared images,
        # `margin` px from the edges (random per episode: a slightly turned camera, a ball cut at the edge)
        cam = cfg.params.get("cam")
        self._cam = None
        if cam:
            self._cam = {k: torch.tensor(cam[k], device=dev, dtype=torch.float32) for k in ("R", "t")}
            self._cam.update({k: float(cam[k]) for k in ("fx", "fy", "cx", "cy", "B", "W", "H")})
        self._margin = torch.zeros(N, device=dev)
        self._wide = torch.zeros(N, dtype=torch.bool, device=dev)  # a wider generic view (camera moved back)
        self._wide_x = torch.ones(N, device=dev)
        self._wide_z = torch.ones(N, device=dev)
        self._rej = torch.zeros(N, dtype=torch.long, device=dev)  # consecutive gated-out frames

    def reset(self, env_ids=None):
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = self._idx if env_ids is None else self._idx[env_ids]
        p = self.cfg.params
        n, dev = len(env_ids), self.device
        U = lambda r: r[0] + (r[1] - r[0]) * torch.rand(n, device=dev)  # noqa: E731
        self._hist[env_ids] = ball_pos_b(self._env)[env_ids].unsqueeze(1)
        lo, hi = p.get("latency_range", (0, 0))
        self._lat[env_ids] = torch.randint(int(lo), int(hi) + 1, (n,), device=dev)
        self._drop[env_ids] = p.get("dropout_max", 0.0) * torch.rand(n, device=dev)
        self._visx[env_ids] = U(p.get("vis_x", (1.0, 1.0)))
        self._margin[env_ids] = U(p.get("margin_px", (10.0, 40.0)))
        std = torch.tensor(p.get("meas_std", (0.003, 0.003, 0.003)), device=dev)
        self._R[env_ids] = (std * U(p.get("noise_scale", (0.7, 1.5)))[:, None]) ** 2
        self._wide[env_ids] = torch.rand(n, device=dev) < p.get("view_wide_prob", 0.0)
        self._wide_x[env_ids] = U(p.get("view_wide_x", (1.0, 1.0)))
        self._wide_z[env_ids] = U(p.get("view_wide_z", (1.0, 1.0)))
        self._rej[env_ids] = 0
        self._bias[env_ids] = torch.tensor(p.get("bias_std", (0.0, 0.0, 0.0)), device=dev) * torch.randn(n, 3, device=dev)
        self._n[env_ids] = 0

    def _predict(self, x, P11, P12, P22, dt, q, g):
        p, v = x[:, :3].clone(), x[:, 3:].clone()
        p = p + v * dt
        p[:, 2] -= 0.5 * g * dt * dt
        v[:, 2] -= g * dt
        P11n = P11 + 2 * dt * P12 + dt * dt * P22 + q * dt ** 4 / 4
        P12n = P12 + dt * P22 + q * dt ** 3 / 2
        P22n = P22 + q * dt * dt
        return torch.cat([p, v], -1), P11n, P12n, P22n

    def _update(self, z, keep):
        """Masked (no GPU -> CPU sync): new tracks take the measurement + the velocity prior, live ones a KF update.
        Gate (as the deploy): a frame farther than `gate` from the prediction is dropped; 3 dropped in a row = the
        track was wrong (started on an outlier): start a new one."""
        prm = self.cfg.params
        gate = prm.get("gate", 0.0)
        if gate > 0:
            far = (self._n > 0) & ((z - self._x[:, :3]).norm(dim=-1) > gate)
            self._rej = torch.where(keep & far, self._rej + 1, torch.where(keep, torch.zeros_like(self._rej), self._rej))
            keep = keep & ~far
            restart = self._rej >= 3
            self._n = torch.where(restart, torch.zeros_like(self._n), self._n)
            self._rej = torch.where(restart, torch.zeros_like(self._rej), self._rej)
        new = (keep & (self._n == 0))[:, None]
        upd = (keep & (self._n > 0))[:, None]
        v0 = torch.tensor(prm.get("v_prior", (-3.5, 0.0, 0.0)), device=self.device).expand_as(z)
        pv0 = (torch.tensor(prm.get("v_prior_std", (1.5, 1.0, 1.0)), device=self.device) ** 2).expand_as(z)
        S = self._P11 + self._R
        K1, K2 = self._P11 / S, self._P12 / S
        y = z - self._x[:, :3]
        p_upd, v_upd = self._x[:, :3] + K1 * y, self._x[:, 3:] + K2 * y
        P11n, P12n, P22n = (1 - K1) * self._P11, (1 - K1) * self._P12, self._P22 - K2 * self._P12
        self._x = torch.cat([torch.where(new, z, torch.where(upd, p_upd, self._x[:, :3])),
                             torch.where(new, v0, torch.where(upd, v_upd, self._x[:, 3:]))], -1)
        self._P11 = torch.where(new, self._R, torch.where(upd, P11n, self._P11))
        self._P12 = torch.where(new, torch.zeros_like(self._P12), torch.where(upd, P12n, self._P12))
        self._P22 = torch.where(new, pv0, torch.where(upd, P22n, self._P22))
        self._n = self._n + keep.long()

    def __call__(self, env, latency_range=(0, 0), dropout_max=0.0, vis_x=(1.0, 1.0), vis_z=(0.0, 2.0),
                 meas_std=(0.003, 0.003, 0.003), bias_std=(0.0, 0.0, 0.0), q_acc=4.0, g=9.6, ready_face=(0.45, 0.0, 0.42),
                 v_prior=(-3.5, 0.0, 0.0), v_prior_std=(1.5, 1.0, 1.0), cam=None, margin_px=(10.0, 40.0),
                 noise_scale=(0.7, 1.5), view_wide_prob=0.0, view_wide_x=(1.0, 1.0), view_wide_z=(1.0, 1.0),
                 outlier_prob=0.0, outlier_mag=(0.1, 0.25), gate=0.0):
        self._hist = torch.roll(self._hist, 1, dims=1)
        self._hist[:, 0] = ball_pos_b(env)
        D, q = env.step_dt, q_acc ** 2
        lat = self._lat
        h_old = self._hist[self._idx, lat]
        h_mid = 0.5 * (h_old + self._hist[self._idx, torch.clamp(lat + 1, max=self._L - 1)])
        for h in (h_mid, h_old):  # two frames per step, at -D/2 and 0 (filter time = now - latency)
            x, P11, P12, P22 = self._predict(self._x, self._P11, self._P12, self._P22, 0.5 * D, q, g)
            live = self._n > 0
            self._x = torch.where(live[:, None], x, self._x)
            self._P11, self._P12, self._P22 = (torch.where(live[:, None], a, b) for a, b in
                                               ((P11, self._P11), (P12, self._P12), (P22, self._P22)))
            vis = (h[:, 0] < self._visx) & (h[:, 2] > vis_z[0]) & (h[:, 2] < vis_z[1])
            if self._cam is not None:
                c = self._cam
                pc = h @ c["R"].T + c["t"]
                Z = pc[:, 2].clamp(min=1e-3)
                u, vv = c["fx"] * pc[:, 0] / Z + c["cx"], c["fy"] * pc[:, 1] / Z + c["cy"]
                uR, m = u - c["fx"] * c["B"] / Z, self._margin
                vis = (pc[:, 2] > 0.15) & (u > m) & (u < c["W"] - m) & (uR > m) & (uR < c["W"] - m) & (vv > m) & (vv < c["H"] - m)
            vis_wide = (h[:, 0] < self._wide_x) & (h[:, 2] < self._wide_z) & (h[:, 2] > 0.05)
            vis = torch.where(self._wide, vis_wide, vis)
            keep = vis & (torch.rand(self.num_envs, device=self.device) >= self._drop)
            z = h + self._bias + self._R.sqrt() * torch.randn_like(h)
            out = torch.rand(self.num_envs, device=self.device) < outlier_prob  # a wrong blob / stereo mismatch
            d = torch.randn_like(h)
            d = d / d.norm(dim=-1, keepdim=True) * (outlier_mag[0] + (outlier_mag[1] - outlier_mag[0])
                                                    * torch.rand(self.num_envs, 1, device=self.device))
            z = torch.where(out[:, None], z + d, z)
            self._update(z, keep)
        # what the policy sees: the estimate predicted over the latency to now
        T = (lat.float() * D)[:, None]
        p = self._x[:, :3] + self._x[:, 3:] * T
        v = self._x[:, 3:].clone()
        p[:, 2:3] -= 0.5 * g * T * T
        v[:, 2:3] -= g * T
        seen = self._n >= 2
        ph = torch.tensor([1.0, ready_face[1], ready_face[2]], device=self.device).expand_as(p)
        p = torch.where(seen[:, None], p, ph)
        v = torch.where(seen[:, None], v, torch.zeros_like(v))
        return torch.cat([p, v, seen.float()[:, None]], -1)


# judge (termination term; also the state the rewards read)
def _return_score(p, v, w, k, km, g, target, std):
    """Where the returned ball crosses the player's plane x = target x (if it gets there above the table). target: a
    3-tuple or (n, 3) per ball (where the player is)."""
    tg = target if torch.is_tensor(target) else torch.tensor(target, device=p.device).expand(p.shape[0], 3)
    pc, _, ok = _fly_to_x(p, v, w, k, km, g, tg[:, 0], direction=+1.0, dt=0.02, t_max=1.2, z_floor=0.0)
    d2 = ((pc[:, 1] - tg[:, 1]) ** 2 + (pc[:, 2] - tg[:, 2]) ** 2)
    return torch.where(ok, torch.exp(-d2 / (2 * std * std)), torch.zeros_like(d2))


class TableTennisJudge(ManagerTermBase):
    """post_s: the episode does not end at the miss / return but post_s later, so the policy also learns what to do
    after the ball is gone (come back calmly); on the real arm it kept acting after a miss and twisted."""

    def __call__(self, env, paddle_cfg: SceneEntityCfg, radius: float, paddle_radius: float, target, target_std: float,
                 leave_dist: float = 0.12, miss_margin: float = 0.10, post_s: float = 0.0, ball_cfg: SceneEntityCfg = BALL):
        st = _state(env)
        p, v = ball_pos_b(env), ball_vel_b(env)
        c, nrm = paddle_pos_b(env, paddle_cfg), paddle_normal_b(env, paddle_cfg)
        rel = p - c
        dn = (rel * nrm).sum(-1)
        lat = (rel - dn[:, None] * nrm).norm(dim=-1)
        vn = (v * nrm).sum(-1)
        near = (dn < radius + 0.05) & (dn > -0.03) & (lat < paddle_radius + 0.015)
        hit_now = (~st["hit"]) & (~st["missed"]) & near & (st["prev_vn"] < -0.2) & (vn > 0.2)
        st["hit_now"] = hit_now
        # the stroke at the hit: paddle speed along its normal, and where (x) the paddle met the ball
        robot = env.scene[paddle_cfg.name]
        vel_w = robot.data.body_link_lin_vel_w if hasattr(robot.data, "body_link_lin_vel_w") else robot.data.body_lin_vel_w
        from isaaclab.utils.math import quat_apply_inverse

        vp = quat_apply_inverse(t(robot.data.root_quat_w), t(vel_w)[:, paddle_cfg.body_ids[0]])
        st["hit_vn"] = torch.where(hit_now, (vp * nrm).sum(-1), st["hit_vn"])
        st["hit_x"] = torch.where(hit_now, c[:, 0], st["hit_x"])
        st["hit"] = st["hit"] | hit_now
        st["prev_vn"] = vn
        ret_now = st["hit"] & (~st["returned"]) & (dn > radius + leave_dist) & (vn > 0.0)
        st["ret_now"] = ret_now
        if bool(ret_now.any()):
            w = t(env.scene[ball_cfg.name].data.root_ang_vel_w)
            st["score"] = torch.where(ret_now, torch.zeros_like(st["score"]), st["score"])
            tg = st["target"][ret_now] if st["target_set"] else target
            st["score"][ret_now] = _return_score(p[ret_now], v[ret_now], w[ret_now], st["drag"][ret_now],
                                                 st["magnus"][ret_now], st["g"][ret_now], tg, target_std)
        st["returned"] = st["returned"] | ret_now
        miss = (~st["hit"]) & ((p[:, 0] < c[:, 0] - miss_margin) | (p[:, 2] < 0.03))
        st["miss_now"] = miss & ~st["missed"]
        st["missed"] = st["missed"] | miss
        event = ret_now | st["miss_now"]
        steps = env.episode_length_buf
        st["end_at"] = torch.where(event & (st["end_at"] < 0), steps + int(round(post_s / env.step_dt)), st["end_at"])
        st["n_hit"] = st["n_hit"] + hit_now.sum()  # running totals stay on the GPU (no sync)
        st["n_ret"] = st["n_ret"] + ret_now.sum()
        st["n_miss"] = st["n_miss"] + st["miss_now"].sum()
        st["sum_score"] = st["sum_score"] + (st["score"] * ret_now.float()).sum()
        st["n_good"] = st["n_good"] + ((st["score"] > 0.5) & ret_now).sum()
        return (st["end_at"] >= 0) & (steps >= st["end_at"])


# rewards
def tt_hit(env):
    st = _state(env)
    return (st["hit_now"] & st["in_zone"]).float()  # only balls through the hit zone count


def tt_return(env):
    st = _state(env)
    return st["score"] * (st["ret_now"] & st["in_zone"]).float()


def tt_miss(env):
    st = _state(env)
    return (st["miss_now"] & st["in_zone"]).float()


def tt_stroke(env, v_max: float):
    """At the hit: the paddle's speed along its face normal (forward-up), 0..1 at v_max."""
    st = _state(env)
    return (st["hit_now"] & st["in_zone"]).float() * (st["hit_vn"].clamp(0.0, v_max) / v_max)


def tt_reach_out(env, ready_x: float, slack: float, span: float = 0.2):
    """At the hit: how far in front of the ready face (beyond `slack`) the ball was met, 0..1 over `span` m."""
    st = _state(env)
    return st["hit_now"].float() * ((st["hit_x"] - (ready_x + slack)).clamp(0.0, span) / span)


def tt_recover(env, home):
    """After the miss / return (the post-event part of the episode): L1 distance of the joints from the ready pose."""
    st = _state(env)
    q = t(env.scene["robot"].data.joint_pos)[:, :6]
    d = (q - torch.tensor(home, device=env.device, dtype=q.dtype)).abs().sum(-1)
    return (st["end_at"] >= 0).float() * d


def joint_window_margin(env, limits, frac: float):
    """Joints in the outer `frac` of their window (the corner pose), relative."""
    q = t(env.scene["robot"].data.joint_pos)[:, :6]
    L = torch.tensor(limits, device=env.device, dtype=q.dtype)
    m = frac * (L[:, 1] - L[:, 0])
    return (((L[:, 0] + m - q).clamp(min=0.0) + (q - (L[:, 1] - m)).clamp(min=0.0)) / m).sum(-1)


def raw_action_excess(env):
    """The policy's raw actions beyond +-1 (they are clipped there anyway): no bang-bang, smaller extrapolation."""
    a = env.action_manager.action
    return ((a.abs() - 1.0).clamp(min=0.0) ** 2).sum(-1)


def tt_paddle_acc(env, paddle_cfg: SceneEntityCfg, a_free: float):
    """The paddle's acceleration above a_free (m/s^2), squared and relative: its inertia is the load on the printed
    TCP bases (a real stroke broke one)."""
    st = _state(env)
    robot = env.scene[paddle_cfg.name]
    vel_w = robot.data.body_link_lin_vel_w if hasattr(robot.data, "body_link_lin_vel_w") else robot.data.body_lin_vel_w
    from isaaclab.utils.math import quat_apply_inverse

    v = quat_apply_inverse(t(robot.data.root_quat_w), t(vel_w)[:, paddle_cfg.body_ids[0]])
    a = (v - st["prev_pv"]).norm(dim=-1) / env.step_dt
    st["prev_pv"] = v
    return ((a - a_free).clamp(min=0.0) / a_free) ** 2


def joint_vel_soft(env, limit: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Joint speeds above `limit` (rad/s), squared."""
    dq = t(env.scene[asset_cfg.name].data.joint_vel)[:, :6]
    return ((dq.abs() - limit).clamp(min=0.0) ** 2).sum(-1)


def tt_lateral(env, paddle_cfg: SceneEntityCfg, ready_y: float, slack: float, span: float = 0.10):
    """Frontal returns: the paddle sideways from the ready face beyond `slack` (m), relative to `span`."""
    c = paddle_pos_b(env, paddle_cfg)
    return ((c[:, 1] - ready_y).abs() - slack).clamp(min=0.0) / span


def _intercept(env, paddle_cfg, horizon: float = 1.0, dt: float = 0.01):
    """Closest approach of the (true, drag-free) incoming ball path to the paddle centre: the point, the ball velocity
    there, the time to it, and whether the ball is still coming (not hit, getting closer)."""
    st = _state(env)
    p, v = ball_pos_b(env), ball_vel_b(env)
    c = paddle_pos_b(env, paddle_cfg)
    ts = torch.arange(0.0, horizon, dt, device=env.device)  # (K,)
    g = st["g"][:, None]
    path = p[:, None, :] + v[:, None, :] * ts[None, :, None]
    path[:, :, 2] -= 0.5 * g * ts[None, :] ** 2
    d = (path - c[:, None, :]).norm(dim=-1)  # (N, K)
    k = d.argmin(dim=-1)
    T = ts[k]
    pi = path[torch.arange(p.shape[0], device=env.device), k]
    vi = v.clone()
    vi[:, 2] -= st["g"] * T
    coming = (~st["hit"]) & (((c - p) * v).sum(-1) > 0.0) & (v.norm(dim=-1) > 0.3)
    return pi, vi, T, coming


def tt_track(env, paddle_cfg: SceneEntityCfg, std: float):
    """Paddle centre onto the incoming ball's path (its closest approach), while the ball comes."""
    pi, _, _, coming = _intercept(env, paddle_cfg)
    c = paddle_pos_b(env, paddle_cfg)
    d2 = ((c - pi) ** 2).sum(-1)
    return (coming & _state(env)["in_zone"]).float() * torch.exp(-d2 / (2 * std * std))


def tt_face(env, paddle_cfg: SceneEntityCfg, target, horizon: float = 0.35, sharp: float = 0.02):
    """Face normal toward the mirror direction that sends the incoming ball to the target (static-paddle reflection,
    aimed higher by the gravity drop on the way), in the last `horizon` s before the ball arrives."""
    st = _state(env)
    pi, vi, T, coming = _intercept(env, paddle_cfg)
    coming = coming & st["in_zone"]
    tg = st["target"] if st["target_set"] else torch.tensor(target, device=env.device).expand_as(pi)
    d = tg - pi
    speed_out = 0.8 * vi.norm(dim=-1).clamp(min=1.0)
    Tout = d.norm(dim=-1) / speed_out
    d = d.clone()
    d[:, 2] += 0.5 * st["g"] * Tout * Tout
    u_out = d / d.norm(dim=-1, keepdim=True)
    u_in = vi / vi.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    n_star = u_out - u_in
    n_star = n_star / n_star.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    n = paddle_normal_b(env, paddle_cfg)
    align = (n * n_star).sum(-1)
    return (coming & (T < horizon)).float() * torch.exp(-(1.0 - align) / sharp)


def joint_pose_l1(env, home, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    q = t(env.scene[asset_cfg.name].data.joint_pos)[:, :6]
    return (q - torch.tensor(home, device=env.device, dtype=q.dtype)).abs().sum(-1)


def hidden_bias(env, action_name: str = "arm_action"):
    """Privileged (critic only): the hidden joint zero errors of this episode."""
    return env.action_manager.get_term(action_name)._bias


def tt_calm(env, home):
    """A ball NOT through the hit zone: L1 distance of the joints from the ready pose (stay / come back)."""
    st = _state(env)
    q = t(env.scene["robot"].data.joint_pos)[:, :6]
    d = (q - torch.tensor(home, device=env.device, dtype=q.dtype)).abs().sum(-1)
    return (~st["in_zone"]).float() * d


def tt_zone_out(env, paddle_cfg: SceneEntityCfg, zone, scale: float = 0.03):
    """The paddle centre outside the motion zone, relative to `scale` m."""
    return sector_out_dist(paddle_pos_b(env, paddle_cfg), zone) / scale


def tt_wall(env, action_name: str = "arm_action"):
    """The policy pushed a target through the motion-zone wall this step (it was dropped)."""
    return env.action_manager.get_term(action_name).wall_hit.float()


def zone_violation(env, paddle_cfg: SceneEntityCfg, zone, stop: float):
    """Termination: the paddle centre more than `stop` m outside the motion zone (the deploy aborts there)."""
    return sector_out_dist(paddle_pos_b(env, paddle_cfg), zone) > stop


def tt_tilt(env, paddle_cfg: SceneEntityCfg, normal, free_deg: float, span_deg: float = 10.0):
    """The face turned more than free_deg from the ready normal (frontal returns, no twisted wrist)."""
    n = paddle_normal_b(env, paddle_cfg)
    n0 = torch.tensor(normal, device=env.device, dtype=n.dtype)
    ang = torch.rad2deg(torch.acos((n * n0).sum(-1).clamp(-1.0, 1.0)))
    return (ang - free_deg).clamp(min=0.0) / span_deg


def tt_flags_v4(env):
    """Privileged (critic only): tt_flags + play this ball?, the return target (x, y)."""
    st = _state(env)
    return torch.cat([tt_flags(env), st["in_zone"].float()[:, None], st["target"][:, :2]], -1)


def tt_flags(env):
    """Privileged (critic only): hit already, spin (rad/s / 100), air parameters."""
    st = _state(env)
    w = t(env.scene["ball"].data.root_ang_vel_w) / 100.0
    return torch.cat([st["hit"].float()[:, None], w, st["drag"][:, None], 100 * st["magnus"][:, None]], -1)
