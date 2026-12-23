"""Ball state estimator (robot base frame): position + velocity from timestamped 3D measurements.

Velocity is NOT a finite difference of positions: it comes out of the filter, which knows the ball's physics.
Three regimes:
  flight     gravity + quadratic air drag
  impact     when the ball reaches the paddle plane moving into it: normal relative velocity *= -e
  on paddle  ball resting / rolling on the face: rides with the paddle, rolls with 0.6 g sin(tilt) (thin shell)
The paddle pose and velocity come from the robot (forward kinematics of the encoder readings).

Latency: every measurement is fused at its EXPOSURE time; query(t_now) predicts the state forward to "now", so
the policy gets a latency-compensated estimate (spec.CATCH trains for what is left of the latency).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = np.array([0.0, 0.0, -9.81])


@dataclass
class Paddle:
    center: np.ndarray  # face center, base frame (m)
    normal: np.ndarray  # unit face normal
    velocity: np.ndarray  # face center velocity (m/s)
    radius: float = 0.075


def _paddle_at(paddle, t: float):
    """`paddle` may be a Paddle (fixed) or a callable t -> Paddle (the face where it WAS at time t: during a hit the
    paddle moves ~1 m/s, so between two measurements 20-40 ms apart the current pose is centimetres off)."""
    return paddle(t) if callable(paddle) else paddle


class BallEKF:
    def __init__(self, ball_radius: float = 0.020, restitution: float = 0.82, drag_k: float = 0.14,
                 q_acc: float = 4.0, q_acc_paddle: float = 1.0, sub_dt: float = 0.002, gate_chi2: float = 16.0,
                 lost_s: float = 0.15, init_vel_std: float = 2.0, impact_vel_std: float = 0.8,
                 impact_gate_s: float = 0.1, gravity: float = 9.81, require_overlap: bool = False):
        """drag_k = rho Cd A / (2 m) (1/m): 0.14 for a 40 mm, 2.7 g ball. q_acc: random-acceleration noise (m/s^2).
        gravity: the ball's free-fall acceleration (m/s^2). A ping-pong ball in air falls at ~9.59, not 9.81: buoyancy
        (1.5 %) and the air it drags along (added mass, 0.7 %); measured 2026-12-06 (docs/04_vision_and_ekf.md)."""
        self.r, self.e, self.k = ball_radius, restitution, drag_k
        # h is the signed distance of the *bottom* of the ball. When its top is
        # already below the face, a downward-moving ball cannot rebound off it.
        self.min_contact_h = -2.0 * self.r if require_overlap else -np.inf
        self.G = np.array([0.0, 0.0, -float(gravity)])
        self.q_acc, self.q_acc_paddle, self.sub_dt = q_acc, q_acc_paddle, sub_dt
        self.gate, self.lost_s, self.init_vel_std = gate_chi2, lost_s, init_vel_std
        # the rebound off a MOVING (absorbing) paddle is much less certain than e * v: open the velocity covariance and
        # accept the next measurements even if they disagree with the predicted rebound
        self.impact_vel_std, self.impact_gate_s = impact_vel_std, impact_gate_s
        self.t_impact = -1e9
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.t: float | None = None
        self.on_paddle = False
        self.last_meas_t: float | None = None
        self.n_rejected = 0
        self.n_consec_rejected = 0
        self.n_since_reset = 0  # accepted measurements in the current track (a new track is "confirmed" at >= 3)
        self._impact = False
        self._last_impact_in_propagate = None

    @property
    def initialized(self) -> bool:
        return self.x is not None

    def reset(self, t: float, p, R) -> None:
        self.x = np.r_[np.asarray(p, dtype=float), np.zeros(3)]
        self.P = np.zeros((6, 6))
        self.P[:3, :3] = R
        self.P[3:, 3:] = np.eye(3) * self.init_vel_std ** 2
        self.t, self.last_meas_t, self.on_paddle = t, t, False
        # A new track must not inherit the relaxed gate of a previous bounce.
        self.t_impact = -1e9
        self._impact = False
        self._last_impact_in_propagate = None
        self.n_consec_rejected = 0
        self.n_since_reset = 1

    # process model
    def _step(self, x: np.ndarray, P: np.ndarray, dt: float, paddle: Paddle | None, on_paddle: bool):
        p, v = x[:3].copy(), x[3:].copy()
        q = self.q_acc
        if on_paddle and paddle is not None:
            n = paddle.normal
            g_t = self.G - np.dot(self.G, n) * n  # gravity along the face
            v_rel = v - paddle.velocity
            v_rel -= np.dot(v_rel, n) * n
            v_rel += 0.6 * g_t * dt
            v = paddle.velocity + v_rel
            p = p + v * dt
            p -= (np.dot(p - paddle.center, n) - self.r) * n  # stay on the face
            q = self.q_acc_paddle
        else:
            a = self.G - self.k * np.linalg.norm(v) * v
            p = p + v * dt + 0.5 * a * dt * dt
            v = v + a * dt
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        Q = np.zeros((6, 6))
        Q[:3, :3] = np.eye(3) * dt ** 4 / 4
        Q[:3, 3:] = Q[3:, :3] = np.eye(3) * dt ** 3 / 2
        Q[3:, 3:] = np.eye(3) * dt ** 2
        P = F @ P @ F.T + q * q * Q
        # impact with the paddle face
        if paddle is not None and not on_paddle:
            n = paddle.normal
            rel = p - paddle.center
            h = np.dot(rel, n) - self.r
            lateral = np.linalg.norm(rel - np.dot(rel, n) * n)
            v_rel = v - paddle.velocity
            vn = np.dot(v_rel, n)
            if self.min_contact_h <= h < 0.0 and vn < 0.0 and lateral < paddle.radius + self.r:
                if self.e * abs(vn) < 0.15:  # rebound too small to fly: it now rests on the face
                    on_paddle = True
                    p = p - h * n
                    v = paddle.velocity + (v_rel - np.dot(v_rel, n) * n)
                else:
                    v = v - (1.0 + self.e) * vn * n
                    p = p - h * n
                    P[3:, 3:] += np.eye(3) * self.impact_vel_std ** 2  # restitution / paddle motion / spin uncertainty
                    P[:3, :3] += np.eye(3) * 0.003 ** 2
                    self._impact = True
        return np.r_[p, v], P, on_paddle

    def _propagate(self, x, P, t0: float, t1: float, paddle: Paddle | None, on_paddle: bool):
        t_imp = None
        total = t1 - t0
        if total <= 0.0:
            self._last_impact_in_propagate = None
            return x, P, on_paddle
        n = max(1, int(np.ceil(total / self.sub_dt - 1e-6)))  # fixed step count: no float loop on big timestamps
        if n > 5000:  # > 10 s without a measurement: do not integrate a ballistic flight for minutes
            raise RuntimeError(f"EKF asked to propagate {total:.3f} s (from t={t0:.3f} to t={t1:.3f})")
        dt = total / n
        for i in range(n):
            self._impact = False
            x, P, on_paddle = self._step(x, P, dt, _paddle_at(paddle, t0 + (i + 1) * dt), on_paddle)
            if self._impact:
                t_imp = t0 + (i + 1) * dt
        self._last_impact_in_propagate = t_imp
        return x, P, on_paddle

    # public API
    def predict_to(self, t: float, paddle: Paddle | None = None) -> None:
        if self.x is None or t <= self.t:
            return
        self.x, self.P, self.on_paddle = self._propagate(self.x, self.P, self.t, t, paddle, self.on_paddle)
        if self._last_impact_in_propagate is not None:
            self.t_impact = self._last_impact_in_propagate
        self.t = t

    def update(self, t: float, z, R, paddle: Paddle | None = None) -> bool:
        """Fuse a 3D measurement taken at (exposure) time t. Returns False if it was rejected as an outlier."""
        z = np.asarray(z, dtype=float)
        if self.x is None or t - self.t > 1.0:  # first measurement, or the ball was gone for > 1 s: start over
            self.reset(t, z, R)
            return True
        self.predict_to(t, paddle)
        y = z - self.x[:3]
        S = self.P[:3, :3] + R
        m2 = float(y @ np.linalg.solve(S, y))
        after_impact = self.impact_gate_s > 0 and t - self.t_impact <= self.impact_gate_s
        gate = 25.0 * self.gate if after_impact else self.gate
        if m2 > gate:
            self.n_rejected += 1
            self.n_consec_rejected += 1
            # lost for too long, or the track itself is wrong (3 good-looking measurements in a row disagree with it)
            if t - self.last_meas_t > self.lost_s or self.n_consec_rejected >= 3:
                self.reset(t, z, R)
                return True
            return False
        self.n_consec_rejected = 0
        self.n_since_reset += 1
        K = self.P[:, :3] @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K[:, :3] @ np.eye(3, 6)) @ self.P
        self.last_meas_t = t
        paddle = _paddle_at(paddle, t)
        if self.on_paddle and paddle is not None:  # measured clearly above the face -> flying again
            if np.dot(z - paddle.center, paddle.normal) - self.r > 0.008:
                self.on_paddle = False
        return True

    def trajectory(self, horizon: float = 0.6, dt: float = 0.01, paddle: Paddle | None = None) -> np.ndarray:
        """Cheap state-only rollout from the current state (drag + bounces on the paddle plane), for display.
        Returns (n, 3) ball centers; a ball resting on the paddle just gives its position."""
        if self.x is None:
            return np.zeros((0, 3))
        p, v = self.x[:3].copy(), self.x[3:].copy()
        out = [p.copy()]
        if self.on_paddle:
            return np.array(out)
        for _ in range(int(round(horizon / dt))):
            v = v + (self.G - self.k * np.linalg.norm(v) * v) * dt
            p = p + v * dt
            if paddle is not None:
                n = paddle.normal
                h = float((p - paddle.center) @ n) - self.r
                vn = float((v - paddle.velocity) @ n)
                if self.min_contact_h <= h < 0.0 and vn < 0.0:
                    p = p - h * n
                    v = v - (1.0 + self.e) * vn * n
            out.append(p.copy())
        return np.array(out)

    def query(self, t: float, paddle: Paddle | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        """Latency-compensated estimate at time t (does not change the filter)."""
        if self.x is None or t - self.t > 1.0:  # no measurement for > 1 s: the ball is lost, no estimate
            return None
        x = self._propagate_state(self.x.copy(), self.t, max(t, self.t), paddle, self.on_paddle)
        return x[:3], x[3:]

    def _propagate_state(self, x, t0: float, t1: float, paddle: Paddle | None, on_paddle: bool):
        """Same motion model as _propagate without the covariance (query() only needs the state): ~10x faster."""
        total = t1 - t0
        if total <= 0.0:
            return x
        n = max(1, int(np.ceil(total / self.sub_dt - 1e-6)))
        if n > 5000:
            raise RuntimeError(f"EKF asked to propagate {total:.3f} s")
        dt = total / n
        P0 = np.zeros((6, 6))
        whole = paddle
        for i in range(n):
            paddle = _paddle_at(whole, t0 + (i + 1) * dt)
            if on_paddle and paddle is not None:
                x, _, on_paddle = self._step(x, P0, dt, paddle, on_paddle)
                continue
            p, v = x[:3], x[3:]
            a = self.G - self.k * np.linalg.norm(v) * v
            p = p + v * dt + 0.5 * a * dt * dt
            v = v + a * dt
            if paddle is not None:
                n_ = paddle.normal
                rel = p - paddle.center
                h = float(rel @ n_) - self.r
                vrel = v - paddle.velocity
                vn = float(vrel @ n_)
                if self.min_contact_h <= h < 0.0 and vn < 0.0 and np.linalg.norm(rel - (rel @ n_) * n_) < paddle.radius + self.r:
                    v = v - (1.0 + self.e) * vn * n_
                    p = p - h * n_
                    if self.e * abs(vn) < 0.15:
                        on_paddle = True
                        v = paddle.velocity + (vrel - (vrel @ n_) * n_)
            x = np.r_[p, v]
        return x
