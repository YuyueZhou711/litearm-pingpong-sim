"""The table-tennis return task's ball filter for the real robot / MuJoCo (numpy), the SAME as the training's
mdp.ReturnBallObservation (source/rebot_lab/mdp/table_tennis.py), so the policy gets the 7 numbers it was trained on:

    kf = ReturnBallKF(meas_std=spec.RETURN.OBS_MEAS_STD, v_prior=spec.RETURN.OBS_V_PRIOR, ...)
    kf.measure(t, p_base)          # every camera frame with a ball (exposure time, base-frame point)
    obs7 = kf.observe(t_now)       # (p, v, seen): predicted to now; placeholder + seen = 0 before 2 frames
    kf.reset()                     # new ball

Per axis a constant-velocity filter with gravity on z and white random acceleration q_acc; the first frame of a track
sets the position and takes the velocity prior (a lob coming down toward the robot). Out-of-order frames (older than
the filter time) are ignored.
"""

from __future__ import annotations

import numpy as np


class ReturnBallKF:
    def __init__(self, meas_std=(0.002, 0.012, 0.002), q_acc=4.0, g=9.6, v_prior=(-2.0, 0.0, -2.5),
                 v_prior_std=(1.0, 0.8, 1.5), ready_face=(0.45, 0.10, 0.35), gate=0.10):
        self.R = np.asarray(meas_std, float) ** 2
        self.q = q_acc ** 2
        self.g = g
        self.v_prior, self.v_prior_std = np.asarray(v_prior, float), np.asarray(v_prior_std, float)
        self.placeholder = np.array([1.0, ready_face[1], ready_face[2]])
        self.gate = gate  # m: frames this far from the prediction are dropped; 3 in a row = start a new track
        self.reset()

    def reset(self):
        self.x = np.zeros(6)
        self.P11, self.P12, self.P22 = np.zeros(3), np.zeros(3), np.zeros(3)
        self.n = 0
        self.t = None
        self.rejected = 0

    def _predict(self, dt: float):
        if dt <= 0:
            return
        p, v = self.x[:3], self.x[3:]
        p = p + v * dt
        p[2] -= 0.5 * self.g * dt * dt
        v = v.copy()
        v[2] -= self.g * dt
        self.x = np.r_[p, v]
        q = self.q
        P11 = self.P11 + 2 * dt * self.P12 + dt * dt * self.P22 + q * dt ** 4 / 4
        P12 = self.P12 + dt * self.P22 + q * dt ** 3 / 2
        P22 = self.P22 + q * dt * dt
        self.P11, self.P12, self.P22 = P11, P12, P22

    def measure(self, t: float, z) -> bool:
        z = np.asarray(z, float)
        if self.n == 0:
            self.x = np.r_[z, self.v_prior]
            self.P11, self.P12, self.P22 = self.R.copy(), np.zeros(3), self.v_prior_std ** 2
            self.n, self.t = 1, t
            return True
        if t <= self.t:  # out of order: ignore
            return False
        if self.gate > 0:
            p_pred, _ = self.state_at(t)
            if np.linalg.norm(z - p_pred) > self.gate:
                self.rejected += 1
                if self.rejected >= 3:  # the track was wrong (started on an outlier): start again from this frame
                    self.reset()
                    return self.measure(t, z)
                return False
        self.rejected = 0
        self._predict(t - self.t)
        self.t = t
        S = self.P11 + self.R
        K1, K2 = self.P11 / S, self.P12 / S
        y = z - self.x[:3]
        self.x = np.r_[self.x[:3] + K1 * y, self.x[3:] + K2 * y]
        self.P11, self.P12, self.P22 = (1 - K1) * self.P11, (1 - K1) * self.P12, self.P22 - K2 * self.P12
        self.n += 1
        return True

    @property
    def seen(self) -> bool:
        return self.n >= 2

    def state_at(self, t_now: float):
        """(p, v) predicted to t_now (no covariance change)."""
        T = max(0.0, t_now - self.t)
        p = self.x[:3] + self.x[3:] * T
        v = self.x[3:].copy()
        p[2] -= 0.5 * self.g * T * T
        v[2] -= self.g * T
        return p, v

    def observe(self, t_now: float) -> np.ndarray:
        if not self.seen:
            return np.r_[self.placeholder, np.zeros(3), 0.0]
        p, v = self.state_at(t_now)
        return np.r_[p, v, 1.0]
