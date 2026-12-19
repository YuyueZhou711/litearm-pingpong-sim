#!/usr/bin/env python3
"""Play one trained LiteArm policy live with Isaac Lab's Newton/Viser visualizer."""

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import warp as wp

from eval_checkpoints_mujoco import load_actor
from isaaclab_visualizers.viser import ViserVisualizerCfg
from rebot_lab import spec
from rebot_lab.tasks.litearm_newton import LiteArmEnv, LiteBounceCfg, LiteReturnCfg


def setup_viewer(env, checkpoint):
    viz = env.sim.visualizers[0]
    # Isaac Lab 3.0's plane grid uses a helper moved to viewer.utils in Newton 1.6.
    viewer = viz._viewer
    if not hasattr(viewer, "_to_numpy"):
        from newton._src.viewer.utils import to_numpy
        viewer._to_numpy = to_numpy

    server = viewer._server
    if server.get_host() != "127.0.0.1" or server.get_port() != viz.cfg.port:
        raise RuntimeError("Could not bind the requested local Viser address")
    server.initial_camera.position = viz.cfg.eye
    server.initial_camera.look_at = viz.cfg.lookat
    server.initial_camera.up = (0, 0, 1)
    server.initial_camera.fov = np.deg2rad(viz._focal_length_to_vertical_fov_degrees())
    server.scene.add_light_directional("/key", intensity=1.6, position=(1, -1, 2))

    task = "回球" if env.cfg.rally else "颠球"
    server.gui.set_panel_label(f"LiteArm · {task}")
    server.gui.add_markdown(f"**Isaac Lab + Newton** · `{checkpoint.name}`", order=-3)
    status = server.gui.add_markdown("等待发球", order=-2)
    speed = server.gui.add_slider("播放倍速", 0.25, 1.0, 0.25, 0.5 if env.cfg.rally else 1.0, order=-1)
    if env.cfg.rally:
        # A visual guide only. The ball is scored in the original task at the crossing.
        angle = np.linspace(0, 2 * np.pi, 81)
        ring = np.stack([np.zeros_like(angle), np.cos(angle), np.sin(angle)], axis=1)
        ring = np.array(spec.RETURN.TARGET) + spec.RETURN.TARGET_STD * ring
        server.scene.add_line_segments("/goal", np.stack([ring[:-1], ring[1:]], axis=1),
                                       colors=(10, 180, 145), line_width=3)
    trail = server.scene.add_line_segments("/trail", np.zeros((1, 2, 3), dtype=np.float32),
                                           colors=(240, 151, 37), line_width=2)
    print(f"{checkpoint}  http://127.0.0.1:{server.get_port()}/", flush=True)
    return server, speed, status, trail


@torch.inference_mode()
def play(env, checkpoint, seed):
    actor = load_actor(checkpoint).to(env.device)
    if actor[0].in_features != env.cfg.observation_space or actor[-1].out_features != env.cfg.action_space:
        raise ValueError(f"Wrong checkpoint dimensions for this task: {checkpoint}")
    obs, _ = env.reset(seed=seed)
    server, speed, status, trail = setup_viewer(env, checkpoint)
    history = deque(maxlen=12)
    episode = 1
    hits = 0
    result = ""
    deadline = time.monotonic()
    while env.sim.is_running():
        if not server.get_clients() or env.sim.visualizers[0].is_training_paused():
            time.sleep(0.1)
            deadline = time.monotonic()
            continue
        if not history:
            in_zone = bool(env.in_zone[0])
            accepted = bool(env.play[0])
            state = ("接球" if accepted else "放行") if env.cfg.rally else "颠球"
            status.content = f"第 {episode} 回合 · {state}\n\n{result}"
        history.append(env.q[0, 7:10].cpu().numpy().copy())
        action = actor(obs["policy"])
        if not torch.isfinite(action).all():
            raise FloatingPointError("Non-finite policy output")
        obs, _, terminated, truncated, _ = env.step(action)
        if not env.sim.visualizers:
            raise RuntimeError("Isaac Lab stopped rendering")
        if not env.sim.visualizers[0].is_rendering_paused():
            points = np.asarray(history)
            trail.points = np.stack([points[:-1], points[1:]], axis=1) if len(points) > 1 else points[None].repeat(2, axis=1)
        if env.cfg.rally:
            hits += int(env.hit[0])
        elif env.valid_hit[0]:
            hits += 1
            status.content = f"第 {episode} 回合 · 有效颠球 {hits} 次\n\n{result}"
        if terminated[0] or truncated[0]:
            if env.cfg.rally:
                zone = "区内" if in_zone else "区外"
                outcome = "命中目标" if env.returned[0] else ("击中球" if hits else "未触球")
                result = f"上回合 · {zone} · {outcome}"
            else:
                result = f"上回合 · 有效颠球 {hits} 次"
            print(f"episode={episode} hits={hits} {result}", flush=True)
            episode += 1
            hits = 0
            history.clear()
        deadline += env.step_dt / speed.value
        now = time.monotonic()
        if deadline > now:
            time.sleep(deadline - now)
        else:
            deadline = now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("bounce", "return"))
    parser.add_argument("--port", type=int)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("checkpoint", type=Path, help="Trusted local RSL-RL .pt checkpoint")
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    if args.task == "return":
        cfg = LiteReturnCfg()
        cfg.target_rate = 0.75
        eye, lookat = (1.28, -1.65, 0.89), (0.56, 0.0, 0.46)
        port = 8772
    else:
        cfg = LiteBounceCfg()
        eye, lookat = (0.72, -1.08, 0.7), (0.19, 0.0, 0.34)
        port = 8771
    cfg.scene.num_envs = 1
    cfg.sim.visualizer_cfgs = [ViserVisualizerCfg(
        bind_address="127.0.0.1", port=args.port or port, eye=eye, lookat=lookat, focal_length=19.0,
    )]
    env = LiteArmEnv(cfg, render_mode="human")
    try:
        play(env, args.checkpoint, args.seed)
    finally:
        env.close()


if __name__ == "__main__":
    main()
