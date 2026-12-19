#!/usr/bin/env python3
"""Offline LiteArm SE checks: seven-axis tracking, level hold, drops and closed-loop balance."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import ball_mjcf as scene
from rebot_lab.litearm_mjcf import build_model
from rebot_lab import litearm as arm
from rebot_lab import spec
from rebot_lab.balance import BallPlateController, ball_offset
from rebot_lab.carry import _minjerk

BALL = spec.BOUNCE
STEPS = round(spec.CONTROL_DT / scene.PHYSICS_DT)


def reset(m, q, offset=None):
    d = mj.MjData(m)
    d.qpos[:m.nu] = q
    d.ctrl[:] = q
    if offset is not None:
        d.qpos[m.nu:m.nu + 3] = arm.READY_CENTER + offset + [0, 0, BALL.BALL_RADIUS]
    mj.mj_forward(m, d)
    return d


def face_pose(d):
    paddle = d.body(spec.PADDLE_LINK)
    return paddle.xpos, paddle.xmat.reshape(3, 3)[:, 2]


class MotionChecks:
    """Check contacts at physics rate, including between consecutive control samples."""

    def __init__(self, m):
        self.m = m
        self.allowed = {m.geom("ball").id, m.geom("face").id} if m.nv > m.nu else set()
        self.peak_speed = 0.0
        self.peak_force_fraction = 0.0
        self.min_margin = np.inf
        self.limits = m.jnt_range[:m.nu]
        self.force_limit = m.actuator_forcerange[:, 1]

    def step(self, d):
        mj.mj_step(self.m, d)
        for contact in d.contact:
            if set(contact.geom) != self.allowed:
                names = [self.m.geom(i).name for i in contact.geom]
                raise RuntimeError(f"Unexpected contact at {d.time:.4f}s: {names}")
        if d.warning.number.any() or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError(f"Unstable simulation at {d.time:.4f}s")
        n = self.m.nu
        self.peak_speed = max(self.peak_speed, np.max(np.abs(d.qvel[:n])))
        # The asset supplies gravity compensation as a passive force outside the position servo.
        force = np.abs(d.actuator_force + d.qfrc_gravcomp[:n])
        self.peak_force_fraction = max(self.peak_force_fraction, np.max(force / self.force_limit))
        q = d.qpos[:n]
        margin = min(np.min(q - self.limits[:, 0]), np.min(self.limits[:, 1] - q))
        self.min_margin = min(self.min_margin, margin)
        if self.min_margin <= 0 or self.peak_speed > arm.MAX_SPEED or self.peak_force_fraction >= 1:
            raise RuntimeError(f"Tracking exceeded limits: {self.metrics()}")

    def track(self, d, target):
        m = self.m
        initial = d.ctrl.copy()
        increment = (target - initial) / STEPS
        if np.max(np.abs(increment)) > arm.MAX_SPEED * scene.PHYSICS_DT + 1e-10:
            raise RuntimeError("Command velocity exceeded the URDF limit")
        for i in range(STEPS):
            d.ctrl[:] = initial + (i + 1) * increment
            self.step(d)
        mj.mj_kinematics(m, d)

    def metrics(self):
        return dict(peak_rad_s=self.peak_speed, peak_force_fraction=self.peak_force_fraction,
                    min_limit_margin_rad=self.min_margin)


def check_arm(m, pose):
    d = reset(m, pose.home)
    checks = MotionChecks(m)
    max_fk = 0.0
    max_rotation = 0.0
    # Minimum-jerk blend from the supplied home (respecting MAX_SPEED), then a one-second hold.
    duration = max(3.0, float(np.ceil(2.0 * np.max(np.abs(pose.ready - pose.home)) / arm.MAX_SPEED)))
    for t in np.arange(1, round((duration + 1.0) / spec.CONTROL_DT) + 1) * spec.CONTROL_DT:
        blend = _minjerk(min(t / duration, 1.0))[0]
        checks.track(d, pose.home + blend * (pose.ready - pose.home))
        expected, rotation = pose.face(d.qpos)
        center, normal = face_pose(d)
        max_fk = max(max_fk, np.linalg.norm(center - expected))
        max_rotation = max(max_rotation, np.max(np.abs(d.body(spec.PADDLE_LINK).xmat - rotation.ravel())))
    level_deg = np.degrees(np.arctan2(np.linalg.norm(normal[:2]), normal[2]))
    center_mm = 1000 * np.linalg.norm(center - arm.READY_CENTER)
    if max_fk > 1e-7 or max_rotation > 1e-7 or level_deg > 0.1 or center_mm > 1:
        raise RuntimeError("Pose mismatch between URDF, MJCF or requested ready pose")
    return dict(ready_rad=pose.ready.tolist(), center_m=center.tolist(), level_deg=level_deg,
                center_error_mm=center_mm, max_fk_m=max_fk, max_rotation_error=max_rotation,
                **checks.metrics())


def check_tilt(m, pose):
    """Rate-limited step in each horizontal direction, returning to level in between."""
    d = reset(m, pose.ready)
    checks = MotionChecks(m)
    max_drift = 0.0
    responses = []
    for direction in np.vstack((np.eye(2), -np.eye(2))):
        for tilt in (0.05 * direction, np.zeros(2)):
            time_to_90 = None
            for tick in range(round(1 / spec.CONTROL_DT)):
                checks.track(d, pose.target(d.ctrl, tilt))
                center, normal = face_pose(d)
                max_drift = max(max_drift, np.linalg.norm(center - arm.READY_CENTER))
                error = np.linalg.norm(normal[:2] - tilt)
                if time_to_90 is None and error <= 0.005:
                    time_to_90 = (tick + 1) * spec.CONTROL_DT
            if time_to_90 is None or error > 0.001 or normal[2] <= 0:
                raise RuntimeError(f"Missed normal target {tilt}")
            responses.append(dict(target_xy=tilt.tolist(), time_to_90_s=time_to_90))
    return dict(responses=responses, max_center_drift_mm=max_drift * 1000, **checks.metrics())


def drop(m, pose, height):
    d = reset(m, pose.ready, [0, 0, height])
    checks = MotionChecks(m)
    hit = False
    rising = False
    penetration = 0.0
    while d.time < 1.5:
        checks.step(d)
        if d.ncon:
            hit = True
            penetration = max(penetration, -min(d.contact.dist))
        vz = d.qvel[m.nu + 2]
        if hit and vz > 0.05:
            rising = True
        if rising and vz <= 0:
            mj.mj_kinematics(m, d)
            apex = d.qpos[m.nu + 2] - BALL.BALL_RADIUS - face_pose(d)[0][2]
            if not 0 < apex < height:
                raise RuntimeError(f"Invalid rebound height {apex}")
            return dict(height_m=height, apex_m=apex, effective_e=np.sqrt(apex / height),
                        penetration_mm=penetration * 1000, **checks.metrics())
    raise RuntimeError(f"No complete face rebound from {height} m")


def balance(m, pose, xy, rng=None):
    d = reset(m, pose.ready, [*xy, 0.0005])
    checks = MotionChecks(m)
    controller = BallPlateController()
    errors = []
    max_drift = 0.0
    pending = None
    for _ in range(round(8 / spec.CONTROL_DT)):
        center, normal = face_pose(d)
        ball = d.body("ball").xpos
        measurement = ball_offset(ball, center, normal)
        if rng is None:
            controller.measure(d.time, measurement)
        else:
            # Deliver the previous sample at its original exposure time.
            if pending is not None:
                controller.measure(*pending)
            pending = (d.time, measurement + rng.normal(0, 0.0008, size=2))
        command = pose.target(d.ctrl, controller.command(d.time))
        checks.track(d, command)
        center, normal = face_pose(d)
        relative = d.body("ball").xpos - center
        height = relative @ normal
        radius = np.linalg.norm(relative - height * normal)
        if radius >= arm.FACE_RADIUS or height < 0 or height > 0.045:
            raise RuntimeError(f"Ball left the paddle at {d.time:.3f}s")
        errors.append(radius)
        max_drift = max(max_drift, np.linalg.norm(center - arm.READY_CENTER))
    outside = np.flatnonzero(np.array(errors) >= 0.01)
    settled = (outside[-1] + 2) * spec.CONTROL_DT if outside.size else 0.0
    if settled > 7:
        raise RuntimeError(f"Did not settle inside 10 mm for the last second: {xy}")
    return dict(start_mm=(xy * 1000).tolist(), settle_s=settled, max_center_drift_mm=max_drift * 1000,
                final_mm=np.mean(errors[-round(1 / spec.CONTROL_DT):]) * 1000, **checks.metrics())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=8, help="equally spaced starts on a 55 mm circle")
    parser.add_argument("--output", type=Path, help="write JSON measurements")
    parser.add_argument("--noisy", action="store_true", help="20 ms observation delay and 0.8 mm noise per axis")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    arm_only = build_model(with_ball=False)
    pose = arm.LiteArmPose(arm_only.jnt_range)
    rng = np.random.default_rng(42) if args.noisy else None
    results = dict(mujoco=mj.__version__, dt=scene.PHYSICS_DT, control_dt=spec.CONTROL_DT,
                   observation_delay_s=spec.CONTROL_DT if args.noisy else 0,
                   noise_std_mm=0.8 if args.noisy else 0, seed=42 if args.noisy else None,
                   tcp_to_face_m=arm.TCP_TO_FACE.tolist(), finger_opening_m=arm.FINGER_OPENING,
                   mass_with_paddle_kg=arm_only.body_mass.sum(), arm=check_arm(arm_only, pose),
                   tilt=check_tilt(arm_only, pose))
    m = build_model()
    results["drops"] = [drop(m, pose, h) for h in (0.10, 0.30, 0.45)]
    results["balance"] = []
    for angle in np.linspace(0, 2 * np.pi, args.episodes, endpoint=False):
        xy = 0.055 * np.array([np.cos(angle), np.sin(angle)])
        results["balance"].append(balance(m, pose, xy, rng))
    report = json.dumps(results, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
