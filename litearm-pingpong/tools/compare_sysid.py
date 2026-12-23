#!/usr/bin/env python3
"""Overlay real and simulated step responses and estimate the extra delay of the real arm.

    python tools/compare_sysid.py logs/sysid/real.csv logs/sysid/sim.csv [--out logs/sysid/compare.png]

How to read the plot
  * real lags sim by a constant time        -> latency: put it in spec.REACH.ACTION_DELAY_STEPS
  * real overshoots/oscillates more than sim -> sim damping too high or armature too low
  * real rises slower than sim               -> armature too low in sim, or torque saturation
  * constant offset after settling           -> gravity sag differs: check masses / kp, or friction
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import spec, sysid  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("real", type=Path)
    p.add_argument("sim", type=Path)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    t_r, tgt_r, q_r = sysid.load_csv(args.real)
    t_s, _, q_s = sysid.load_csv(args.sim)
    moving = np.where(np.ptp(tgt_r, axis=0) > 1e-6)[0]
    if len(moving) == 0:
        moving = np.arange(spec.NUM_JOINTS)

    # resample sim onto real time stamps
    q_s_on_r = np.stack([np.interp(t_r, t_s, q_s[:, j]) for j in range(spec.NUM_JOINTS)], axis=1)

    print("joint   RMSE(real vs sim) [deg]   best extra delay of real [ms]")
    for j in moving:
        rmse = np.degrees(np.sqrt(np.mean((q_r[:, j] - q_s_on_r[:, j]) ** 2)))
        best = min(
            range(0, 101, 2),
            key=lambda ms: np.mean((q_r[:, j] - np.interp(t_r - ms / 1000.0, t_s, q_s[:, j])) ** 2),
        )
        print(f"joint{j + 1}   {rmse:8.2f}                     {best:4d}")

    import matplotlib

    if args.out is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(moving), 1, figsize=(10, 2.8 * len(moving)), sharex=True, squeeze=False)
    for ax, j in zip(axes[:, 0], moving):
        ax.plot(t_r, np.degrees(tgt_r[:, j]), "k--", lw=1, label="target")
        ax.plot(t_r, np.degrees(q_r[:, j]), lw=1.5, label="real")
        ax.plot(t_s, np.degrees(q_s[:, j]), lw=1.5, label="sim")
        ax.set_ylabel(f"joint{j + 1} [deg]")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper right")
    axes[-1, 0].set_xlabel("time [s]")
    fig.tight_layout()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=120)
        print(f"saved {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
