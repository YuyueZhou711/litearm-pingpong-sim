#!/usr/bin/env python3
"""Sim2real of the ARM: replay the joint commands the real arm got (the 50 Hz policy targets of a real run, from its
200 Hz motor log logs/return/*_servo.npz) open-loop on the MuJoCo arm (real/balance_ball.SimRig: the deploy's servo --
step targets, 5 rad/s rate cap, MIT PD, friction feed-forward -- plus a command delay and joint friction), and
compare the measured joint motion with the simulated one.

Per joint: RMS / max difference, the time shift that best aligns the real motion with the simulated one (+ = the real
joint is later), the peak speed ratio, and how far each lags its sent target; then a small grid over the command delay
and the joint friction (and the PD stiffness) shows which simulation matches the real arm best -- to compare with what
training randomizes (spec.RETURN: delay 10-45 ms, friction x0-1.3, gains x0.8-1.2, armature x0.5-2).

    python tools/replay_sim2real.py logs/return/return_real_run_<...>_servo.npz [...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT / "source"))
import balance_ball as bb  # noqa: E402

from rebot_lab import spec  # noqa: E402


def sim_args(delay_ms: float, friction: float):
    return SimpleNamespace(max_joint_speed=spec.RETURN.MAX_TARGET_RATE, seed=0, sim_ball_noise_mm=3.0,
                           sim_camera_yaw_deg=-149.0, sim_cmd_delay_ms=delay_ms, sim_imu_error_deg=0.0, sim_latency_ms=15.0,
                           sim_joint_friction=friction, sim_phantom=False, sim_wrist_latency_ms=60.0,
                           sim_zero_error_deg=0.0, sim_wrist_flip_x=False, viewer=False, sim_urdf=spec.RETURN_V4_URDF)


def replay(z, delay_ms=5.0, friction=0.3, kp_scale=1.0):
    """-> (t_real_grid, q_real, q_sim, sent_real, sent_sim) on the 5 ms grid of the simulation."""
    L, C = z["loop"], z["cmd"]
    t_r, sent_r, q_r = L[:, 0], L[:, 1:7], L[:, 7:13]
    sim = bb.SimRig(sim_args(delay_ms, friction))
    sim.start()
    bb.apply_servo(sim, False, np.asarray(z["kd"], float), smooth=False)  # = the deploy: step targets, rate cap
    sim.fric_scale = float(z["fric_scale"])
    if kp_scale != 1.0:
        spec_kp = spec.MIT_KP.copy()
        spec.MIT_KP[:] = spec_kp * kp_scale  # SimRig reads spec.MIT_KP every step
    t0 = C[0, 0]
    i0 = int(np.searchsorted(t_r, t0))
    sim.d.qpos[sim.qadr] = q_r[i0]
    sim.d.qvel[sim.vadr] = 0.0
    sim.mj.mj_forward(sim.m, sim.d)
    sim._sent = sent_r[i0].copy()
    sim._cur = sent_r[i0].copy()
    sim._target = C[0, 1:7].copy()
    sim._pending.clear()
    sim.start_servo_log()
    ts0 = sim.d.time
    for k in range(len(C)):
        sim.command(C[k, 1:7])
        t_next = C[k + 1, 0] if k + 1 < len(C) else C[k, 0] + spec.CONTROL_DT
        while sim.d.time - ts0 < t_next - t0 - 1e-4:
            sim.tick()
    rows = np.array(sim._rows)
    sim._rows = None
    if kp_scale != 1.0:
        spec.MIT_KP[:] = spec_kp
    ts = rows[:, 0] - ts0 + t0
    grid = ts[(ts >= t_r[i0]) & (ts <= t_r[-1])]
    qr = np.stack([np.interp(grid, t_r, q_r[:, j]) for j in range(6)], 1)
    sr = np.stack([np.interp(grid, t_r, sent_r[:, j]) for j in range(6)], 1)
    qs = np.stack([np.interp(grid, ts, rows[:, 7 + j]) for j in range(6)], 1)
    ss = np.stack([np.interp(grid, ts, rows[:, 1 + j]) for j in range(6)], 1)
    return grid, qr, qs, sr, ss


def moving(grid, sr, thr=0.3):
    """Samples where the sent targets move (strokes), +-0.3 s."""
    v = np.abs(np.gradient(sr, grid, axis=0)).max(1)
    m = v > thr
    k = int(0.3 / np.median(np.diff(grid)))
    return np.convolve(m.astype(float), np.ones(2 * k + 1), "same") > 0


def best_shift(grid, a, b, max_ms=60):
    """Shift s (s) with a(t) ~ b(t - s): + = a is later than b."""
    dt = float(np.median(np.diff(grid)))
    best = (np.inf, 0.0)
    for k in range(-int(max_ms / 1000 / dt), int(max_ms / 1000 / dt) + 1):
        if k >= 0:
            e = a[k:] - b[:len(b) - k]
        else:
            e = a[:k] - b[-k:]
        r = float(np.sqrt(np.mean(e ** 2)))
        best = min(best, (r, k * dt))
    return best[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", type=Path)
    a = ap.parse_args()
    zs = [np.load(p, allow_pickle=True) for p in a.logs]
    J = [f"J{i}" for i in range(1, 7)]

    def run_all(delay, fric, kp=1.0):
        out = [replay(z, delay, fric, kp) for z in zs]
        g = np.concatenate([o[0] - o[0][0] + 1000 * i for i, o in enumerate(out)])
        cat = [np.concatenate([o[j] for o in out]) for j in range(1, 5)]
        mv = np.concatenate([moving(o[0], o[3]) for o in out])
        return out, g, cat, mv

    out, g, (qr, qs, sr, ss), mv = run_all(5.0, 0.3)
    print(f"{sum(len(o[0]) for o in out)} samples of 5 ms, {mv.mean():.0%} of them in strokes (sent targets moving)\n")
    print("deploy's MuJoCo arm (command delay 5 ms, joint friction 0.3 Nm) vs the real arm, during strokes:")
    print("joint |  RMS diff  max diff | real later than sim | peak speed real / sim | lag behind sent: real / sim (deg, p95)")
    for j in range(6):
        d = np.degrees(qr[mv, j] - qs[mv, j])
        shifts = [best_shift(o[0][moving(o[0], o[3])], o[1][moving(o[0], o[3]), j], o[2][moving(o[0], o[3]), j])
                  for o in out]
        vr = np.abs(np.gradient(qr[:, j], g))[mv]
        vs = np.abs(np.gradient(qs[:, j], g))[mv]
        lr = np.percentile(np.degrees(np.abs(sr[mv, j] - qr[mv, j])), 95)
        ls = np.percentile(np.degrees(np.abs(ss[mv, j] - qs[mv, j])), 95)
        print(f"  {J[j]}  | {np.sqrt(np.mean(d ** 2)):6.2f}°  {np.abs(d).max():6.2f}° |  {1000 * np.median(shifts):+5.0f} ms "
              f"          |  {np.percentile(vr, 99):.2f} / {np.percentile(vs, 99):.2f} rad/s     |  {lr:5.1f} / {ls:5.1f}")
    print("\nwhich simulation matches best (RMS over all joints during strokes, deg):")
    res = []
    for delay in (0.0, 5.0, 15.0, 30.0):
        for fric in (0.0, 0.3, 0.8):
            for kp in (0.8, 1.0, 1.2):
                _, _, (qr2, qs2, _, _), mv2 = run_all(delay, fric, kp)
                per = np.sqrt(np.mean(np.degrees(qr2[mv2] - qs2[mv2]) ** 2, 0))
                res.append((float(np.sqrt(np.mean(per ** 2))), delay, fric, kp, per))
    res.sort(key=lambda r: r[0])
    for r in res[:6]:
        print(f"  delay {r[1]:4.0f} ms, friction {r[2]:.1f} Nm, kp x{r[3]:.1f}: RMS {r[0]:.2f}°  per joint {np.round(r[4], 2).tolist()}")
    worst = res[-1]
    print(f"  (worst of the grid: delay {worst[1]:.0f} ms, friction {worst[2]:.1f}, kp x{worst[3]:.1f}: RMS {worst[0]:.2f}°)")
    for j in range(6):
        b = min(res, key=lambda r: r[4][j])
        print(f"  best for {J[j]}: delay {b[1]:.0f} ms, friction {b[2]:.1f} Nm, kp x{b[3]:.1f} ({b[4][j]:.2f}°)")


if __name__ == "__main__":
    main()
