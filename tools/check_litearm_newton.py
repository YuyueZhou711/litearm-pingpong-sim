#!/usr/bin/env python3
"""Compare the actual Isaac Lab Newton task against independent P2 MuJoCo."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from litearm_mujoco import BALL, MotionChecks, arm, build_model, drop, face_pose, reset, spec
from rebot_lab.policy_io import EmaJointTargets
from rebot_lab.tasks.litearm_newton import LiteArmEnv, LiteBounceCfg, LiteReturnCfg


def check_drops(env, model):
    env.reset()
    heights = [0.10, 0.30, 0.45]
    ids = torch.arange(3, dtype=torch.int32, device=env.device)
    env.q[:3, 9] = env.center[2] + BALL.BALL_RADIUS + env.center.new_tensor(heights)
    env.pm.invalidate_fk(env_ids=wp.from_torch(ids), articulation_ids=env.articulations)
    samples = []
    for _ in range(33):
        _, _, done, timeout, _ = env.step(torch.zeros_like(env.ctrl))
        if (done | timeout)[:3].any():
            raise RuntimeError("Unexpected termination during drop")
        samples.append(torch.stack((env.q[:3, 9] - BALL.BALL_RADIUS - env.face[:3, 2], env.v[:3, 9]), dim=1))
    results = []
    trajectories = torch.stack(samples).cpu().numpy().transpose(1, 0, 2)
    for height, trajectory in zip(heights, trajectories):
        reference = drop(model, env.pose, height)
        rising = np.flatnonzero(trajectory[:, 1] > 0.1)
        if not len(rising):
            raise RuntimeError(f"No rebound at {height} m")
        peak = int(np.argmax(trajectory[rising[0]:, 0])) + rising[0]
        if peak == len(trajectory) - 1:
            raise RuntimeError("No complete first apex")
        e = float(np.sqrt(trajectory[peak, 0] / height))
        if not np.isfinite(e) or abs(e - reference["effective_e"]) > 0.03:
            raise RuntimeError(f"Drop mismatch at {height} m: {e}, {reference}")
        results.append(dict(height_m=height, mujoco_e=reference["effective_e"], newton_e=e))
    return results


def compare_actions(env):
    env.reset()
    model = build_model(with_ball=False)
    q = env.ready.cpu().numpy().astype(float)
    data = reset(model, q)
    checks = MotionChecks(model)
    target = q.copy()
    ema = EmaJointTargets(np.column_stack((q - env.span, q + env.span)), env.alpha)
    ema.reset(q)
    errors = []
    # Short pulses in opposite directions. Keep the ball in free flight.
    for tick, value in enumerate([1., 1., 0., -1., -1., 0., 0., 0.]):
        action = value * np.array([1., -1., 1., -1., 1., -1., 1.])
        filtered = ema(action)
        limit = spec.CONTROL_DT * env.cfg.target_rate
        target += np.clip(filtered - target, -limit, limit)
        checks.track(data, target)
        _, _, done, _, _ = env.step(env.ctrl.new_tensor(action).expand_as(env.ctrl))
        if done.any():
            raise RuntimeError(f"Unexpected termination on pulse {tick}")
        errors.append([np.max(np.abs(env.ctrl.cpu().numpy() - target)),
                       np.max(np.abs(env.q[:, :7].cpu().numpy() - data.qpos)),
                       np.linalg.norm(env.face[0, :3].cpu().numpy() - face_pose(data)[0])])
    peak = np.max(errors, axis=0)
    if not np.isfinite(peak).all() or np.any(peak > [5e-5, 5e-4, 0.0005]):
        raise RuntimeError(f"Servo mismatch {peak}")
    return dict(max_target_rad=peak[0], max_joint_rad=peak[1], max_center_mm=peak[2] * 1000)


def compare_strike(env, model):
    """Replay the same moving paddle and incoming ball through the first contact."""
    env.reset()
    initial = env.q[0].cpu().numpy().astype(float)
    data = reset(model, initial[:7])
    data.qpos[7:10] = initial[7:10]
    data.qvel[7:10] = env.v[0, 7:10].cpu().numpy()
    checks = MotionChecks(model)
    action = torch.zeros_like(env.ctrl)
    # Start moving J4 two ticks before the nominal impact.
    start = 28 if env.cfg.rally else 9
    for tick in range(start + 6):
        if tick == start:
            action[:, 3] = 0.45
        _, _, done, _, _ = env.step(action)
        if done.any():
            raise RuntimeError("Early termination during strike")
        checks.track(data, env.target[0].cpu().numpy().astype(float))
    outgoing = env.v[0, 7:10].cpu().numpy()
    error = np.linalg.norm(outgoing - data.qvel[7:10])
    if not env.struck.all() or data.qvel[9] <= 0 or not np.isfinite(error) or error > 0.15:
        raise RuntimeError(f"Strike mismatch: {outgoing} versus {data.qvel[7:10]}")
    return dict(mujoco_m_s=data.qvel[7:10].tolist(), newton_m_s=outgoing.tolist(), delta_m_s=error)


def check_resets(env):
    env.cfg.randomize = True
    env.reset()
    ids = torch.arange(0, env.num_envs, 2, device=env.device, dtype=torch.int32)
    old = torch.cat((env.q, env.v, env.ctrl, env.face, env.bias), dim=1).clone()
    env._reset_idx(ids)
    env.sim.forward()
    env._get_observations()
    new = torch.cat((env.q, env.v, env.ctrl, env.face, env.bias), dim=1)
    if not torch.equal(old[1::2], new[1::2]) or (old[ids, 7:10] == new[ids, 7:10]).all(dim=1).any():
        raise RuntimeError("Partial reset failed to isolate worlds")
    if not torch.equal(env.ctrl[ids], env.ready.expand(len(ids), 7)):
        raise RuntimeError("Stale controls after reset")
    counts = torch.zeros_like(env.episode_length_buf)
    max_speed = 0.
    for _ in range(env.max_episode_length + 10):
        obs, reward, done, timeout, _ = env.step(torch.rand_like(env.ctrl) * 2 - 1)
        counts += done | timeout
        if not all(torch.isfinite(tensor).all() for tensor in (env.q, env.v, reward, *obs.values())):
            raise FloatingPointError("Non-finite state, reward or observation")
        if (env.ctrl - env.ready).abs().max() > env.span + 1e-4:
            raise RuntimeError("Action exceeded training window")
        max_speed = max(max_speed, float(env.tick_peak.max()))
    if not counts.all():
        raise RuntimeError("Expected at least one automatic reset per world")
    return dict(auto_resets=int(counts.sum()), unchanged_worlds=env.num_envs // 2, peak_rad_s=max_speed,
                actor_dim=obs["policy"].shape[1], critic_dim=obs["critic"].shape[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["bounce", "return"], default="bounce")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    cfg = (LiteBounceCfg if args.task == "bounce" else LiteReturnCfg)(randomize=False)
    cfg.scene.num_envs = 8
    env = LiteArmEnv(cfg)
    try:
        model = build_model()
        env.reset()
        mass = float(env.pm.get_model().body_mass.numpy().reshape(env.num_envs, -1)[0, :-1].sum())
        fk = float((env.face[:, :3] - env.center).norm(dim=1).max())
        if abs(mass - model.body_mass[:-1].sum()) > 1e-5 or fk > 0.00005:
            raise RuntimeError(f"Mass or FK mismatch: {mass}, {fk}")
        result = dict(task=args.task, worlds=env.num_envs, mass_kg=mass, ready_error_mm=fk * 1000,
                      tracking=compare_actions(env))
        if not cfg.rally:
            result["drops"] = check_drops(env, model)
        result["strike"] = compare_strike(env, model)
        result["randomized"] = check_resets(env)
        report = json.dumps(result, indent=2, allow_nan=False)
        print(report)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(report + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
