#!/usr/bin/env python3
"""Plot the key TensorBoard curves of an rsl_rl run into one PNG.

    python tools/plot_training.py logs/rsl_rl/rebot_b601_bounce/<run> -o logs/figures/fig_bounce_training.png
    python tools/plot_training.py <run_dir> --tags Train/mean_reward "Episode_Reward/hit" ...

Needs tensorboard + matplotlib (both are in the Isaac Lab conda env).
"""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_TAGS = [
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Episode_Reward/hit",
    "Episode_Reward/apex",
    "Episode_Termination/ball_dropped",
    "Episode_Termination/time_out",
    "Policy/mean_noise_std",
    "Loss/value_function",
]


def load_scalars(run_dir: Path) -> dict[str, tuple[list[int], list[float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for tag in ea.Tags()["scalars"]:
        ev = ea.Scalars(tag)
        out[tag] = ([e.step for e in ev], [e.value for e in ev])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--tags", nargs="+", default=DEFAULT_TAGS)
    ap.add_argument("--title", default=None)
    a = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = load_scalars(a.run_dir)
    tags = [t for t in a.tags if t in data]
    missing = [t for t in a.tags if t not in data]
    if missing:
        print("not found:", missing, "\navailable:", sorted(data)[:60])
    n = len(tags)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.6 * rows), squeeze=False)
    for ax, tag in zip(axes.ravel(), tags):
        x, y = data[tag]
        ax.plot(x, y, lw=1.2, color="#0b5cad")
        ax.set_title(tag, fontsize=9)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("iteration", fontsize=8)
    fig.suptitle(a.title or a.run_dir.name, fontsize=10)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print(f"saved {a.out}")
    for tag in tags:
        x, y = data[tag]
        print(f"  {tag:40s} first {y[0]:9.4f}  last {y[-1]:9.4f}  max {max(y):9.4f}  (iter {x[-1]})")


if __name__ == "__main__":
    main()
