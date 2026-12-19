"""Carrying a ball on the paddle along a path ("waiter" / non-prehensile transport).

Physics: in the paddle frame the ball feels the effective gravity g_eff = g - a (a = acceleration of the paddle
center). It stays put when the face normal is parallel to -g_eff:

    n_ff = (a + g e_z) / |a + g e_z|        (tilt INTO the acceleration, like a waiter's tray)

The path is time-scaled so that the needed tilt stays small (|a_horizontal| <= a_max, a_z >= -a_down) and changes
smoothly (|jerk| <= j_max: the tilt rate ~ jerk / g must be within what the wrist can follow). On top of the
feed-forward tilt, the ball-on-plate controller (rebot_lab.balance) adds a small feedback tilt.

Pure numpy (runs in the system python next to the motor SDK).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .urdf_fk import UrdfChain

G = 9.81


# trajectory
def _minjerk(s):
    """Rest-to-rest minimum-jerk time scaling u(s), s in [0,1], and its 1st..3rd derivatives w.r.t. s."""
    s = np.clip(s, 0.0, 1.0)
    u = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    du = 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4
    ddu = 60 * s - 180 * s ** 2 + 120 * s ** 3
    dddu = 60 - 360 * s + 360 * s ** 2
    return u, du, ddu, dddu


@dataclass
class Segment:
    path: Callable[[np.ndarray], np.ndarray]  # u (n,) -> (n, 3) displacement, path(0) = 0
    T: float = 1.0
    start: np.ndarray | None = None  # absolute offset of path(0)

    def pva(self, t: np.ndarray, du_=1e-4):
        """Position, velocity, acceleration, jerk at times t in [0, T] (central differences in u)."""
        s = np.clip(np.asarray(t, float) / self.T, 0, 1)
        u, du, ddu, dddu = _minjerk(s)
        p = self.path(u)
        p1 = (self.path(np.clip(u + du_, 0, 1)) - self.path(np.clip(u - du_, 0, 1))) / (2 * du_)
        p2 = (self.path(np.clip(u + du_, 0, 1)) - 2 * p + self.path(np.clip(u - du_, 0, 1))) / du_ ** 2
        ds = 1.0 / self.T
        v = p1 * (du * ds)[:, None]
        a = p2 * ((du * ds) ** 2)[:, None] + p1 * (ddu * ds * ds)[:, None]
        j = p1 * (dddu * ds ** 3)[:, None] + 3 * p2 * (du * ddu * ds ** 3)[:, None]
        return p + self.start, v, a, j


class Trajectory:
    """Sequence of rest-to-rest segments, each time-scaled to respect acceleration and jerk limits."""

    def __init__(self, paths: list[Callable], a_max: float = 0.8, j_max: float = 5.0, a_down: float = 3.0):
        self.segments: list[Segment] = []
        start = np.zeros(3)
        for f in paths:
            seg = Segment(f, 1.0, start.copy())
            seg.T = self._fit_T(seg, a_max, j_max, a_down)
            self.segments.append(seg)
            start = start + f(np.array([1.0]))[0]
        self.t_seg = np.cumsum([0.0] + [s.T for s in self.segments])
        self.duration = float(self.t_seg[-1])

    @staticmethod
    def _fit_T(seg: Segment, a_max, j_max, a_down) -> float:
        tt = np.linspace(0, 1, 401)

        def ok(T):
            seg.T = T
            _, _, a, j = seg.pva(tt * T)
            ah = np.linalg.norm(a[:, :2], axis=1)
            return ah.max() <= a_max and np.linalg.norm(a, axis=1).max() <= 1.5 * a_max \
                and a[:, 2].min() >= -a_down and np.linalg.norm(j, axis=1).max() <= j_max

        lo, hi = 0.05, 0.5
        while not ok(hi):
            hi *= 2
            if hi > 120:
                raise ValueError("path too long / limits too small")
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if ok(mid) else (mid, hi)
        return hi

    def sample(self, t: float):
        """(p, v, a) of the paddle center displacement at time t (clamped to [0, duration])."""
        t = float(np.clip(t, 0.0, self.duration))
        k = int(np.clip(np.searchsorted(self.t_seg, t, side="right") - 1, 0, len(self.segments) - 1))
        p, v, a, _ = self.segments[k].pva(np.array([t - self.t_seg[k]]))
        return p[0], v[0], a[0]


def path_library(name: str, size: float = 0.08) -> list[Callable]:
    """Named test paths (displacements of the paddle center in the robot base frame, m)."""
    line = lambda d: (lambda u: np.outer(u, d))  # noqa: E731
    if name == "line":
        return [line(np.array([size, 0, 0])), line(np.array([-size, 0, 0]))]
    if name == "side":
        return [line(np.array([0, size, 0])), line(np.array([0, -size, 0]))]
    if name == "updown":
        return [line(np.array([0, 0, 0.75 * size])), line(np.array([0, 0, -0.75 * size]))]
    if name == "square":
        d = size
        return [line(np.array(v)) for v in ([d, 0, 0], [0, d, 0], [-d, 0, 0], [0, -d, 0])]
    if name == "circle":  # starts and ends at the start point, horizontal
        r = 0.6 * size
        return [lambda u: np.c_[r * (np.cos(2 * np.pi * u) - 1), r * np.sin(2 * np.pi * u), 0 * u]]
    if name == "figure8":  # lemniscate: +-1.25 size forward / back, +-0.75 size left / right, lifted by 0.5 size
        A, B, C = 1.25 * size, 1.5 * size, 0.5 * size
        return [lambda u: np.c_[A * np.sin(2 * np.pi * u), 0.5 * B * np.sin(4 * np.pi * u),
                                C * 0.5 * (1 - np.cos(2 * np.pi * u))]]
    if name == "helix3d":  # a circle that also goes up and back down
        r, h = 0.6 * size, 0.5 * size
        return [lambda u: np.c_[r * (np.cos(2 * np.pi * u) - 1), r * np.sin(2 * np.pi * u), h * np.sin(np.pi * u)]]
    raise ValueError(name)


def normal_ff(a: np.ndarray) -> np.ndarray:
    """Face normal that keeps a ball still on a paddle accelerating with a (base frame, z up)."""
    n = np.asarray(a, float) + np.array([0.0, 0.0, G])
    return n / np.linalg.norm(n)


# kinematics
def _rotvec(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def frame_from_normal(n: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
    """Rotation with z = n and x as close as possible to x_ref (no yaw change)."""
    z = n / np.linalg.norm(n)
    x = x_ref - (x_ref @ z) * z
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a to unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


class PaddleIK:
    """Damped least-squares IK of the paddle frame (position + orientation), numeric Jacobian (6 FK, ~0.6 ms)."""

    def __init__(self, chain: UrdfChain, limits: np.ndarray, w_pos: float = 1.0, w_rot: float = 0.15,
                 damping: float = 1e-3):
        self.chain, self.lim = chain, np.asarray(limits, float)
        self.W = np.diag([w_pos] * 3 + [w_rot] * 3)  # 1 rad of orientation error ~ 0.15 m of position error
        self.damping = damping

    def fk(self, q):
        T = self.chain.fk(q)
        return T[:3, 3].copy(), T[:3, :3].copy()

    def _err(self, q, p_des, R_des):
        p, R = self.fk(q)
        return np.r_[p_des - p, _rotvec(R_des @ R.T)]

    def solve(self, q0, p_des, R_des, iters: int = 3, eps: float = 1e-5):
        q = np.asarray(q0, float).copy()
        for _ in range(iters):
            e = self._err(q, p_des, R_des)
            J = np.zeros((6, len(q)))
            p0, R0 = self.fk(q)
            for i in range(len(q)):
                dq = q.copy()
                dq[i] += eps
                p1, R1 = self.fk(dq)
                J[:3, i] = (p1 - p0) / eps
                J[3:, i] = _rotvec(R1 @ R0.T) / eps
            JW = self.W @ J
            q = q + np.linalg.solve(JW.T @ JW + self.damping * np.eye(len(q)), JW.T @ (self.W @ e))
            q = np.clip(q, self.lim[:, 0], self.lim[:, 1])
        return q, self._err(q, p_des, R_des)
