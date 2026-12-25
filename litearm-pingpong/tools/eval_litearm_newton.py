#!/usr/bin/env python3
"""Compare deterministic RSL-RL actors with zero commands on paired P3 initial states."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from eval_checkpoints_mujoco import load_actor
from rebot_lab import spec
from rebot_lab.tasks.litearm_newton import LiteArmEnv, LiteBounceCfg, LiteReturnCfg


@torch.inference_mode()
def evaluate(env, actor, seed, bounce_trace=None):
    obs, _ = env.reset(seed=seed)
    if bounce_trace is not None:
        # Copy before autoreset can replace episode parameters. Retain the actual
        # measurement residual, so the other solver can add it to its own state.
        initial = dict(seed=seed, ready=env.ready.cpu().numpy(), bias=env.bias.cpu().numpy().copy(),
                       q_init=env.q[:, :7].cpu().numpy().copy(),
                       target_rate_env=env.ep_target_rate[:, 0].cpu().numpy().copy(),
                       ball_bias=env.ball_bias.cpu().numpy().copy(),
                       delay=env.obs_delay.cpu().numpy().copy(),
                       cmd_delay=env.cmd_delay[:, 0].cpu().numpy().copy(),
                       hidden_bias=bool(env.cfg.hidden_bias),
                       ball=env.prev_ball.cpu().numpy().copy(),
                       span=env.span_np, target_rate=env.cfg.target_rate, alpha=env.alpha)
        frames = []
        dropped_frames = []
        joint_noise_frames = []
    play = env.in_zone.clone()
    accepted = env.play.clone()
    active = torch.ones_like(play)
    hits = torch.zeros_like(play, dtype=torch.int32)
    returned = torch.zeros_like(play)
    max_action = torch.zeros_like(play, dtype=torch.float)
    max_applied = torch.zeros_like(max_action)
    max_speed = torch.zeros_like(max_action)
    apex_error = torch.zeros_like(max_action)
    rising = torch.zeros_like(active)
    actual_error = torch.zeros_like(max_action)
    peaks = torch.zeros_like(hits)
    total_reward = torch.zeros_like(max_action)
    env_idx = torch.arange(env.num_envs, device=env.device)
    for _ in range(env.max_episode_length):
        action = torch.zeros_like(env.ctrl) if actor is None else actor(obs["policy"])
        if not torch.isfinite(action).all():
            raise FloatingPointError("Non-finite policy output")
        if bounce_trace is not None:
            clean = env.ball_hist[env_idx, env.obs_delay].clone()
            clean[:, :3] -= env.center
            noise = obs["policy"][:, 14:20] - clean
            q_clean = env.q[:, :7] - env.ready - (env.bias if env.cfg.hidden_bias else 0)
            q_noise = obs["policy"][:, :7] - q_clean
            dq_noise = obs["policy"][:, 7:14] - env.v[:, :7]
            frames.append(torch.cat((obs["policy"], action, noise, env.last_cmd, active[:, None]), dim=1))
            dropped_frames.append(env.last_dropped.clone())
            joint_noise_frames.append(torch.cat((q_noise, dq_noise), dim=1))
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward * active
        max_action = torch.maximum(max_action, action.abs().amax(dim=1) * active)
        max_speed = torch.maximum(max_speed, env.tick_peak * active)
        if env.cfg.rally:
            max_applied = torch.maximum(max_applied, env.applied_amplitude * active)
            hits += env.hit & active
            returned |= env.returned & active
        else:
            valid = env.valid_hit & active
            hits += valid
            apex_error += valid * (env.apex - spec.BOUNCE.TARGET_APEX).abs()
            # Count only observed peaks, omitting the last ascent if the episode timed out.
            peak = rising & active & ~terminated & ~truncated & (env.v[:, 9] <= 0)
            height = env.q[:, 9] - env.center[2] - spec.BOUNCE.BALL_RADIUS
            actual_error += peak * (height - spec.BOUNCE.TARGET_APEX).abs()
            peaks += peak
            rising = (rising | valid) & ~peak
        active &= ~(terminated | truncated)
        if not active.any():
            break
    result = dict(mean_reward=total_reward.mean().item(), peak_speed_rad_s=max_speed.max().item())
    if bounce_trace is not None:
        bounce_trace.parent.mkdir(parents=True, exist_ok=True)
        observations, actions, noise, ctrl, mask = torch.stack(frames, dim=1).split([27, 7, 6, 7, 1], dim=2)
        np.savez(bounce_trace, **initial, obs=observations.cpu().numpy(), actions=actions.cpu().numpy(),
                 noise=noise.cpu().numpy(), ctrl=ctrl.cpu().numpy(), active=mask[:, :, 0].bool().cpu().numpy(),
                 dropped=torch.stack(dropped_frames, dim=1).cpu().numpy(),
                 joint_noise=torch.stack(joint_noise_frames, dim=1).cpu().numpy(),
                 hits=hits.cpu().numpy(), peaks=peaks.cpu().numpy(), apex_error=actual_error.cpu().numpy())
    if env.cfg.rally:
        result.update(in_zone=int(play.sum()), hits=int((hits[play] > 0).sum()),
                      returned=int(returned[play].sum()), out_zone=int((~play).sum()),
                      out_zone_hits=int((hits[~play] > 0).sum()),
                      in_zone_rejected=int((play & ~accepted).sum()), out_zone_accepted=int((~play & accepted).sum()),
                      out_zone_raw_over_half=int((max_action[~play] > 0.5).sum()),
                      out_zone_applied_over_half=int((max_applied[~play] > 0.5).sum()))
    else:
        result.update(mean_valid_hits=hits.float().mean().item(), two_or_more=int((hits >= 2).sum()),
                      three_or_more=int((hits >= 3).sum()),
                      observed_peaks=int(peaks.sum()),
                      observed_apex_mae_m=float(actual_error.sum() / peaks.sum()) if peaks.sum() else None,
                      predicted_apex_mae_m=float(apex_error.sum() / hits.sum()) if hits.sum() else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["bounce", "return"])
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--target-rate", type=float, help="Override the training target slew rate in rad/s")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bounce-trace", type=Path, help="Save paired sim2sim inputs for one bounce actor (.npz)")
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    if args.bounce_trace and (args.task != "bounce" or len(args.checkpoints) != 1):
        parser.error("--bounce-trace requires one bounce checkpoint")
    wp.config.log_level = wp.LOG_WARNING
    cfg = LiteReturnCfg() if args.task == "return" else LiteBounceCfg()
    cfg.curriculum = False
    cfg.scene.num_envs = args.num_envs
    if args.target_rate is not None:
        cfg.target_rate = args.target_rate
    env = LiteArmEnv(cfg)
    try:
        report = dict(task=args.task, seed=args.seed, episodes=args.num_envs, target_rate=cfg.target_rate,
                      zero=evaluate(env, None, args.seed), actors={})
        for path in args.checkpoints:
            actor = load_actor(path).to(env.device)
            if actor[0].in_features != cfg.observation_space or actor[-1].out_features != cfg.action_space:
                raise ValueError(f"Wrong policy dimensions for {args.task}: {path}")
            report["actors"][str(path)] = evaluate(env, actor, args.seed, args.bounce_trace)
        text = json.dumps(report, indent=2, allow_nan=False)
        print(text)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
