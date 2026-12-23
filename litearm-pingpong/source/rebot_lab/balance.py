"""Ball-on-plate balancing on the paddle: keep a ball that was put ANYWHERE on the face at the face center.

Plant (small tilts): the face normal n has a horizontal part delta = (n_x, n_y) in a gravity-aligned frame; a ball
rolling without slipping accelerates DOWNHILL, i.e. along +delta:

    e_ddot = c * g * delta,    c = 1 / (1 + I / (m r^2)) = 3/5 for a thin shell (ping-pong / printed ball)

e = horizontal offset of the ball from the face center. A PD(+I) law on e (with a Kalman filter that knows the
commanded tilt, so the velocity is clean and the camera latency is predicted away) gives the desired delta; the arm
realises it with two wrist joints (at the catch pose joint4 tilts about the base y axis, joint6 about the base x
axis). The 2x2 map d delta / d(q4, q6) is MEASURED with the camera (calibrate()), so the camera-to-robot rotation
does not have to be known, and the paddle is leveled with the camera's gravity (IMU) frame.

Everything here is numpy only: it runs in the system python next to the motor SDK, and in the MuJoCo test.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

G = 9.81
SHELL_ROLL = 0.6  # 3/5: thin spherical shell rolling without slipping


@dataclass
class BalanceGains:
    kp: float = 6.0  # 1/s^2: desired ball acceleration per m of offset
    kd: float = 4.0  # 1/s
    ki: float = 3.0  # 1/s^3 (only inside i_zone)
    i_zone: float = 0.08  # m (a level error of b deg holds the ball at ~ 1 cm per deg until the integral took it out)
    # integral clamp (m*s): ki * i_max = 0.5 m/s^2 of ball acceleration = a 5 deg tilt. The camera's "level" comes
    # from its IMU; an uncalibrated D435i accelerometer can be off by 1-2 deg, which the integral has to take out.
    i_max: float = 0.17  # -> 0.5 m/s^2 = 5 deg
    max_tilt: float = 0.14  # rad (8 deg) around level: up to 5 deg level correction + control
    roll: float = SHELL_ROLL
    act_delay: float = 0.04  # s: command -> paddle actually tilted (control period + CAN + motor)
    # smoothness of the tilt command: joint4 tilts the face about an axis ~0.34 m away, so a fast tilt also moves the
    # face center up / down (0.34 m per rad): 5 deg in 50 ms = several g of vertical acceleration -> the ball hops.
    # amax 5 rad/s^2 keeps that below ~0.17 g, vmax 0.5 rad/s (29 deg/s) is still far above the loop bandwidth.
    tilt_vmax: float = 0.5  # rad/s
    tilt_amax: float = 5.0  # rad/s^2


class TiltShaper:
    """Smooth tilt command: a critically damped 2nd-order follower (a = w^2 err - 2 w v), with the rate and the
    acceleration bounded only as a safety net. (A time-optimal limiter -- full acceleration until the target is
    reached -- turned a noisy target into bang-bang +-amax switching: the paddle buzzed and the ball hopped.)"""

    def __init__(self, vmax: float, amax: float, w: float = 20.0):
        self.vmax, self.amax, self.w = vmax, amax, w
        self.d, self.v, self.t = np.zeros(2), np.zeros(2), None

    def step(self, target: np.ndarray, t: float) -> np.ndarray:
        dt = 0.02 if self.t is None else float(np.clip(t - self.t, 0.0, 0.05))
        self.t = t
        if dt <= 0.0:
            return self.d.copy()
        n = max(1, int(np.ceil(dt / 0.005)))  # sub-steps: stable integration of the 15 rad/s follower
        h = dt / n
        err_t = np.asarray(target, float)
        for _ in range(n):
            acc = self.w * self.w * (err_t - self.d) - 2.0 * self.w * self.v
            acc = np.clip(acc, -self.amax, self.amax)
            self.v = np.clip(self.v + acc * h, -self.vmax, self.vmax)
            self.d = self.d + self.v * h
        return self.d.copy()


class PlaneKF:
    """Per-axis [position, velocity] Kalman filter of the ball's horizontal offset with a KNOWN acceleration input
    (c g delta of the tilt that was commanded act_delay earlier). Measurements are fused at their exposure times."""

    def __init__(self, sigma_meas: float = 0.0015, q_acc: float = 0.6):
        self.R = sigma_meas ** 2
        self.q = q_acc ** 2
        self.x: np.ndarray | None = None  # (2 axes, [pos, vel])
        self.P: np.ndarray | None = None  # 2x2, same for both axes
        self.t: float | None = None

    def reset(self, t: float, e: np.ndarray) -> None:
        self.x = np.c_[np.asarray(e, float), np.zeros(2)]
        self.P = np.diag([self.R, 0.3 ** 2])
        self.t = t

    @staticmethod
    def _pred(x, P, dt, acc, q):
        x = x.copy()
        x[:, 0] += x[:, 1] * dt + 0.5 * acc * dt * dt
        x[:, 1] += acc * dt
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        return x, F @ P @ F.T + Q

    def predict(self, t: float, acc_fn, step: float = 0.01):
        """State at time t (does not change the filter) using the input acc_fn(time) -> (2,)."""
        x, P, tt = self.x, self.P, self.t
        while t - tt > 1e-9:
            dt = min(step, t - tt)
            x, P = self._pred(x, P, dt, acc_fn(tt + 0.5 * dt), self.q)
            tt += dt
        return x, P

    def update(self, t: float, e, acc_fn) -> None:
        if self.x is None:
            self.reset(t, e)
            return
        if t > self.t:
            self.x, self.P = self.predict(t, acc_fn)
            self.t = t
        S = self.P[0, 0] + self.R
        K = self.P[:, 0] / S
        y = np.asarray(e, float) - self.x[:, 0]
        self.x = self.x + np.outer(y, K)
        self.P = self.P - np.outer(K, self.P[0, :])


class BallPlateController:
    def __init__(self, gains: BalanceGains | None = None, sigma_meas: float = 0.0015, q_acc: float = 0.6):
        self.g = gains or BalanceGains()
        self.q_acc = q_acc
        self.kf = PlaneKF(sigma_meas=sigma_meas, q_acc=q_acc)
        self.hist: deque[tuple[float, np.ndarray]] = deque(maxlen=400)  # (time, commanded delta)
        self.integ = np.zeros(2)
        self.t_last: float | None = None
        self.target = np.zeros(2)  # desired offset (m), 0 = face center
        self.shaper = TiltShaper(self.g.tilt_vmax, self.g.tilt_amax)  # kept across balls: the paddle tilt is continuous

    def reset(self, keep_integral: bool = True) -> None:
        """New ball. The integral is KEPT by default: at steady state it equals the difference between the camera's
        IMU 'level' and the true level (plus paddle flatness), a property of the setup, not of the ball."""
        self.kf = PlaneKF(sigma_meas=np.sqrt(self.kf.R), q_acc=self.q_acc)
        if not keep_integral:
            self.integ[:] = 0.0
        self.t_last = None

    def level_bias_deg(self) -> np.ndarray:
        """The learned tilt correction (deg) that the integral currently applies."""
        return np.degrees(-self.g.ki * self.integ / (self.g.roll * G))

    def applied_delta(self, t: float) -> np.ndarray:
        """Tilt (horizontal normal part, relative to level) that is physically there at time t."""
        tq = t - self.g.act_delay
        d = np.zeros(2)
        for tc, dc in self.hist:
            if tc <= tq:
                d = dc
            else:
                break
        return d

    def _acc(self, t: float) -> np.ndarray:
        return self.g.roll * G * self.applied_delta(t)

    def measure(self, t: float, e) -> None:
        self.kf.update(t, e, self._acc)

    def command(self, t_now: float, delta_meas: np.ndarray | None = None) -> np.ndarray:
        """Desired tilt delta (2,) relative to level, for 'now' (latency-compensated)."""
        if self.kf.x is None:
            return self.idle(t_now)
        x, _ = self.kf.predict(max(t_now, self.kf.t), self._acc)
        e, v = x[:, 0] - self.target, x[:, 1]
        dt = 0.0 if self.t_last is None else min(0.05, t_now - self.t_last)
        self.t_last = t_now
        if np.linalg.norm(e) < self.g.i_zone:
            self.integ = np.clip(self.integ + e * dt, -self.g.i_max, self.g.i_max)
        acc_des = -(self.g.kp * e + self.g.kd * v + self.g.ki * self.integ)
        delta = acc_des / (self.g.roll * G)
        n = np.linalg.norm(delta)
        if n > self.g.max_tilt:
            delta *= self.g.max_tilt / n
        delta = self.shaper.step(delta, t_now)  # what is really commanded (and what the filter's input model uses)
        self.hist.append((t_now, delta.copy()))
        return delta

    def level_tilt(self) -> np.ndarray:
        """The tilt the integral holds = the learned difference between 'level' by the camera IMU and true level."""
        d = -self.g.ki * self.integ / (self.g.roll * G)
        n = np.linalg.norm(d)
        return d if n <= self.g.max_tilt else d * self.g.max_tilt / n

    def idle(self, t_now: float) -> np.ndarray:
        """No ball (lost / not yet there): go smoothly to TRUE level (incl. the learned correction), not in one step."""
        self.t_last = t_now
        delta = self.shaper.step(self.level_tilt(), t_now)
        self.hist.append((t_now, delta.copy()))
        return delta

    @property
    def state(self):
        return None if self.kf.x is None else (self.kf.x[:, 0].copy(), self.kf.x[:, 1].copy())


def ball_offset(ball_p, pad_c, pad_n) -> np.ndarray:
    """Horizontal (x, y) part of the ball's in-plane offset from the face center (gravity-aligned frame)."""
    d = np.asarray(ball_p, float) - np.asarray(pad_c, float)
    n = np.asarray(pad_n, float)
    d = d - (d @ n) * n
    return d[:2]


def tilt_map(delta0, delta4, delta6, step: float) -> np.ndarray:
    """2x2 map J: d delta = J @ (dq4, dq6), from three averaged normal measurements (level, q4+step, q6+step)."""
    return np.c_[(np.asarray(delta4) - delta0) / step, (np.asarray(delta6) - delta0) / step]


def check_tilt_map(J: np.ndarray) -> str | None:
    """Plausibility of a measured tilt map (each wrist joint tilts the face ~1 rad/rad, about ~perpendicular axes)."""
    n4, n6 = np.linalg.norm(J[:, 0]), np.linalg.norm(J[:, 1])
    if not (0.6 < n4 < 1.4 and 0.6 < n6 < 1.4):
        return f"column norms {n4:.2f}, {n6:.2f} (expected ~1)"
    ang = np.degrees(np.arccos(np.clip(J[:, 0] @ J[:, 1] / (n4 * n6), -1, 1)))
    if not (60.0 < ang < 120.0):
        return f"joint4 / joint6 tilt directions {ang:.0f} deg apart (expected ~90)"
    return None
