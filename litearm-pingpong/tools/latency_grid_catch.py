#!/usr/bin/env python3
"""Catch policies vs. the full loop latency: camera->policy delay x policy->motor delay, in MuJoCo.

Every cell runs tools/sim2sim_catch.py (with joint friction and tracker noise) and records the share of episodes in
which the ball stays on the paddle for the whole 10 s. Cells run in parallel processes.

    python tools/latency_grid_catch.py --onnx deploy/policies/catch_v2_it1499.onnx deploy/policies/catch_v3_it1499.onnx \
        --plot logs/figures/fig_catch_latency_grid.png
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def cell(onnx: Path, cam_steps: int, cmd_ms: float, a) -> tuple[float, float]:
    cmd = [sys.executable, str(ROOT / "tools" / "sim2sim_catch.py"), "--onnx", str(onnx), "--episodes", str(a.episodes),
           "--joint-friction", str(a.friction), "--ball-pos-noise", str(a.noise), "--obs-delay-steps", str(cam_steps),
           "--action-delay-ms", str(cmd_ms), "--seed", "1"]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout
    kept = re.search(r"kept the whole episode : (\d+)%", out)
    settle = re.search(r"settled \(resting\) from\s+: ([\d.]+|nan) s", out)
    return (float(kept.group(1)) if kept else float("nan"),
            float(settle.group(1)) if settle and settle.group(1) != "nan" else float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, nargs="+", required=True)
    ap.add_argument("--cam-ms", type=int, nargs="+", default=[0, 20, 40, 60, 80, 100])
    ap.add_argument("--cmd-ms", type=float, nargs="+", default=[0, 10, 20, 30])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--friction", type=float, default=0.3)
    ap.add_argument("--noise", type=float, default=0.005)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--plot", type=Path, default=None)
    a = ap.parse_args()

    results = {}
    with ThreadPoolExecutor(a.jobs) as pool:
        futs = {(p, c, m): pool.submit(cell, p, c // 20, m, a) for p in a.onnx for c in a.cam_ms for m in a.cmd_ms}
        for k, f in futs.items():
            results[k] = f.result()
    for p in a.onnx:
        print(f"\n{p.name}: ball kept 10 s [%] (settle time s), joint friction {a.friction} N*m, noise {a.noise * 1000:.0f} mm")
        print("camera delay \\ command delay | " + " | ".join(f"{m:4.0f} ms" for m in a.cmd_ms))
        for c in a.cam_ms:
            row = [f"{results[(p, c, m)][0]:3.0f}% ({results[(p, c, m)][1]:.1f})" for m in a.cmd_ms]
            print(f"{c:4d} ms | " + " | ".join(row))
    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(a.onnx), figsize=(5.2 * len(a.onnx), 4.2), constrained_layout=True, squeeze=False)
        for ax, p in zip(axes[0], a.onnx):
            z = np.array([[results[(p, c, m)][0] for m in a.cmd_ms] for c in a.cam_ms])
            im = ax.imshow(z, cmap="RdYlGn", vmin=0, vmax=100, origin="lower", aspect="auto")
            ax.set_xticks(range(len(a.cmd_ms)), [f"{m:.0f}" for m in a.cmd_ms])
            ax.set_yticks(range(len(a.cam_ms)), [str(c) for c in a.cam_ms])
            ax.set_xlabel("policy -> motor delay [ms]")
            ax.set_ylabel("camera -> policy delay [ms]")
            ax.set_title(p.stem)
            for i in range(z.shape[0]):
                for j in range(z.shape[1]):
                    ax.text(j, i, f"{z[i, j]:.0f}%", ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=axes[0].tolist(), label="episodes with the ball kept 10 s [%]")
        fig.suptitle(f"Catch in MuJoCo with joint friction {a.friction} N*m and {a.noise * 1000:.0f} mm tracker noise")
        a.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.plot, dpi=130)
        print(f"saved {a.plot}")


if __name__ == "__main__":
    main()
