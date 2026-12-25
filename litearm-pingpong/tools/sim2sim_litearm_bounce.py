#!/usr/bin/env python3
"""Run the seven-axis Newton bounce actor in native MuJoCo, without Isaac Lab or Torch."""

import argparse
import json
import multiprocessing as mp
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np

from litearm_mujoco import BALL, MotionChecks, arm, build_model, face_pose, reset, spec
from rebot_lab.policy_io import EmaJointTargets, NumpyMLPPolicy

ROOT = spec.PROJECT_ROOT
POLICY = ROOT / "deploy/policies/litearm_bounce_79.npz"
DIRECTORY = ROOT / "logs/litearm/sim2sim"
CASES = ("paired", "zero", "long", "delay40", "command20", "noise4x", "delay40_noise4x", "damping120", "rest")


class BounceControl:
    """P3 controller. The observation carries the clipped action, before EMA and slew limiting."""

    def __init__(self, ready, bias, actor, hidden_bias=False):
        self.ready = ready
        self.bias = bias
        self.actor = actor
        self.hidden_bias = bool(hidden_bias)
        limits = np.column_stack((ready - arm.BOUNCE_SPAN, ready + arm.BOUNCE_SPAN))
        self.ema = EmaJointTargets(limits, BALL.EMA_ALPHA)
        self.ema.reset(ready)

    def step(self, q, dq, measured, previous_target, q_noise=None, dq_noise=None, max_speed=None):
        q_obs = q - self.ready - (self.bias if self.hidden_bias else 0.0)
        if q_noise is not None:
            q_obs = q_obs + q_noise
        dq_obs = dq if dq_noise is None else dq + dq_noise
        obs = np.concatenate((q_obs, dq_obs, measured[:3] - arm.READY_CENTER,
                              measured[3:], self.ema.last_raw)).astype(np.float32)
        action = self.actor(obs) if self.actor is not None else np.zeros(7)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected seven finite actions")
        filtered = self.ema(np.clip(action, -1, 1))
        desired = np.clip(filtered + self.bias, self.ema.lower, self.ema.upper)
        rate = spec.CONTROL_DT * (arm.MAX_SPEED if max_speed is None else float(max_speed))
        return previous_target + np.clip(desired - previous_target, -rate, rate)


def check_export(trace, actor):
    # Compare every recorded policy input, including noisy post-impact observations.
    inputs = trace["obs"][trace["active"]]
    expected = trace["actions"][trace["active"]]
    max_action_error = max(float(np.max(np.abs(actor(x) - y))) for x, y in zip(inputs, expected))
    hidden = bool(trace["hidden_bias"]) if "hidden_bias" in trace else False
    q_inits = trace["q_init"] if "q_init" in trace else None
    rates = trace["target_rate_env"] if "target_rate_env" in trace else None
    max_ctrl_error = 0.0
    for i, active in enumerate(trace["active"]):
        policy = BounceControl(trace["ready"], trace["bias"][i], actor, hidden_bias=hidden)
        q0 = q_inits[i].astype(np.float64) if q_inits is not None else trace["ready"].astype(np.float64)
        policy.ema.reset(q0)
        ctrl = q0.copy()
        sp = float(rates[i]) if rates is not None else None
        for obs, ref in zip(trace["obs"][i, active], trace["ctrl"][i, active]):
            max_ctrl_error = max(max_ctrl_error, float(np.max(np.abs(ctrl - ref))))
            measured = obs[14:20].astype(np.float64)
            measured[:3] += arm.READY_CENTER
            q = obs[:7].astype(np.float64) + policy.ready + (policy.bias if hidden else 0.0)
            ctrl = policy.step(q, obs[7:14], measured, ctrl, max_speed=sp)
    if max_action_error > 1e-4 or max_ctrl_error > 1e-4:
        raise ValueError(f"Export mismatch: action={max_action_error}, control={max_ctrl_error}")
    return dict(samples=len(inputs), max_action_error=max_action_error, max_target_error_rad=max_ctrl_error)


class BounceChecks(MotionChecks):
    """Require real ball/face contact near each velocity-based hit counted by P3."""

    def __init__(self, model):
        super().__init__(model)
        self.last_contact = -np.inf
        self.touching = False
        self.contacts = 0

    def step(self, data):
        super().step(data)
        if data.ncon:
            self.last_contact = data.time
            if not self.touching:
                self.contacts += 1
        self.touching = bool(data.ncon)


def episode(model, actor, trace, index, case="paired", on_frame=None):
    ready = trace["ready"].astype(np.float64)
    hidden = bool(trace["hidden_bias"]) if "hidden_bias" in trace else False
    policy = BounceControl(ready, trace["bias"][index], None if case == "zero" else actor, hidden_bias=hidden)
    ball = trace["ball"][index].astype(np.float64)
    if case == "rest":
        ball[:3] = arm.READY_CENTER + [0, 0, BALL.BALL_RADIUS + 0.0005]
        ball[3:] = 0
    data = reset(model, ready)
    data.qpos[7:10] = ball[:3]
    data.qvel[7:10] = ball[3:]
    mj.mj_forward(model, data)
    checks = BounceChecks(model)
    delay = 2 if case in ("delay40", "delay40_noise4x") else int(trace["delay"][index])
    use_cmd_delay = True if case == "command20" else (bool(trace["cmd_delay"][index]) if "cmd_delay" in trace else False)
    history = deque([ball] * (delay + 1), maxlen=delay + 1)
    noise = trace["noise"][index].astype(np.float64)
    dropped = trace["dropped"][index] if "dropped" in trace else np.zeros(len(noise), dtype=bool)
    jnoise = trace["joint_noise"][index].astype(np.float64) if "joint_noise" in trace else np.zeros((len(noise), 14))
    if case == "long":
        target_len = round(15 / spec.CONTROL_DT)
        if target_len > len(noise):
            rng = np.random.default_rng([int(trace["seed"]), index])
            extra = rng.normal(size=(target_len - len(noise), 6)) * ([0.003] * 3 + [0.06] * 3)
            if "ball_bias" in trace:
                extra[:, :3] += trace["ball_bias"][index]
            noise = np.vstack((noise, extra))
            dropped = np.concatenate((dropped, np.zeros(target_len - len(dropped), dtype=bool)))
            jnoise = np.vstack((jnoise, np.zeros((target_len - len(jnoise), 14))))
    if case in ("noise4x", "delay40_noise4x"):
        # Stress noise: 4x baseline (4 mm / 0.08 m/s) around any bias, or 2x if already high-noise trace.
        rng = np.random.default_rng([int(trace["seed"]) + 99, index])
        noise = rng.normal(size=noise.shape) * ([0.004] * 3 + [0.08] * 3)
        if "ball_bias" in trace:
            noise[:, :3] += trace["ball_bias"][index]

    hits = 0
    peaks = []
    rising = False
    stop = "timeout"
    pending = ready
    last_meas = history[0] + noise[0]
    for tick, residual in enumerate(noise):
        if case == "paired" and dropped[tick] and tick > 0:
            meas = last_meas
        else:
            meas = history[0] + residual
            last_meas = meas
        qn = jnoise[tick, :7] if case == "paired" else None
        dqn = jnoise[tick, 7:14] if case == "paired" else None
        target = policy.step(data.qpos[:7], data.qvel[:7], meas, pending, q_noise=qn, dq_noise=dqn)
        try:
            checks.track(data, pending if use_cmd_delay else target)
        except RuntimeError as exc:
            stop = str(exc)
            break
        pending = target
        position = data.qpos[7:10]
        vz = data.qvel[9]
        face, _ = face_pose(data)
        near = np.linalg.norm(position - face) < 0.12
        valid = near and vz - history[-1][5] > 0.8 and vz >= BALL.HIT_MIN_UP_SPEED
        if valid:
            if data.time - checks.last_contact > spec.CONTROL_DT + model.opt.timestep:
                raise RuntimeError(f"Hit without contact in episode {index} at {data.time:.3f}s")
            hits += 1
        if on_frame is not None:
            on_frame(data, hits)
        if (position[2] < arm.READY_CENTER[2] - 0.12 or position[2] > 1.6
                or np.linalg.norm(position[:2] - arm.READY_CENTER[:2]) > 0.20):
            stop = "lost"
            break
        if rising and vz <= 0 and tick + 1 < len(noise):
            peaks.append(float(position[2] - arm.READY_CENTER[2] - BALL.BALL_RADIUS))
            rising = False
        rising = rising or valid
        history.append(np.concatenate((position, data.qvel[7:10])))
    return dict(index=index, hits=hits, contacts=checks.contacts, apex_m=peaks, stop=stop,
                duration_s=round(data.time, 5), delay=delay, **checks.metrics())


def summarize(rows):
    hits = np.array([row["hits"] for row in rows])
    heights = np.array([peak for row in rows for peak in row["apex_m"]])
    return dict(episodes=len(rows), mean_valid_hits=float(hits.mean()), min_hits=int(hits.min()),
                three_or_more=int(sum(hits >= 3)), observed_peaks=len(heights),
                observed_apex_mae_m=float(np.abs(heights - BALL.TARGET_APEX).mean()) if heights.size else None,
                full_duration=sum(row["stop"] == "timeout" for row in rows),
                lost=sum(row["stop"] == "lost" for row in rows),
                check_failures=sum(row["stop"] not in ("timeout", "lost") for row in rows),
                peak_rad_s=max(row["peak_rad_s"] for row in rows),
                peak_force_fraction=max(row["peak_force_fraction"] for row in rows),
                min_limit_margin_rad=min(row["min_limit_margin_rad"] for row in rows))


def load_inputs(path, policy):
    model = build_model()
    actor = NumpyMLPPolicy(policy)
    with np.load(path, allow_pickle=False) as data:
        trace = dict(data)
    pose = arm.LiteArmPose(model.jnt_range[:7])
    np.testing.assert_allclose(trace["ready"], pose.ready, atol=1e-6)
    np.testing.assert_allclose(np.broadcast_to(trace["span"], (7,)), np.broadcast_to(arm.BOUNCE_SPAN, (7,)))
    np.testing.assert_allclose([trace["target_rate"], trace["alpha"]], [arm.MAX_SPEED, BALL.EMA_ALPHA])
    if trace["noise"].ndim != 3 or trace["noise"].shape[2] != 6:
        raise ValueError("Expected (episodes, ticks, 6) Newton noise sequence")
    return model, actor, trace


def run_job(job):
    case, index = job
    # Each fork has a private copy of the CPU model. Restore the contact parameter between cases.
    model.geom("ball").solref[1] = -120.0 if case == "damping120" else nominal_damping
    return episode(model, actor, trace, index, case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=DIRECTORY / "trace.npz")
    parser.add_argument("--actor", type=Path, default=POLICY)
    parser.add_argument("--output", type=Path, default=DIRECTORY / "mujoco.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--stress-episodes", type=int, default=64)
    args = parser.parse_args()
    global model, actor, trace, nominal_damping
    model, actor, trace = load_inputs(args.trace, args.actor)
    nominal_damping = float(model.geom("ball").solref[1])
    report = dict(seed=int(trace["seed"]), mujoco=mj.__version__, export=check_export(trace, actor), cases={})
    print(report, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for case in args.cases:
            count = len(trace["hits"])
            if case not in ("paired", "zero"):
                count = min(args.stress_episodes, count)
            rows = pool.map(run_job, [(case, i) for i in range(count)], chunksize=2)
            summary = summarize(rows)
            if case == "paired":
                diff = np.array([row["hits"] for row in rows]) - trace["hits"]
                summary.update(same_hits=int(sum(diff == 0)), hits_within_one=int(sum(abs(diff) <= 1)),
                               mean_hit_delta=float(diff.mean()))
            report["cases"][case] = dict(summary=summary, rows=rows)
            print(case, summary, flush=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if any(case["summary"]["check_failures"] for case in report["cases"].values()):
        raise SystemExit("One or more episodes tripped a motion check. Inspect the per-episode results.")


if __name__ == "__main__":
    main()
