#!/usr/bin/env python3
"""Export the actor of an rsl-rl checkpoint (MLP + ELU) to ONNX and .npz.

If the checkpoint uses RSL-RL's EmpiricalNormalization (`obs_normalizer._mean`, `obs_normalizer._std`),
it is algebraically fused into the first Linear layer so the exported ONNX / .npz still accepts raw
observations with zero extra normalization files on the robot PC.

    python tools/export_actor.py logs/rsl_rl/litearm_newton_bounce/<run>/model_8500.pt \\
        deploy/policies/litearm_bounce_v2_8500
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import litearm as arm_cfg  # noqa: E402


def main() -> None:
    ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]

    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    layers = []
    for i, j in enumerate(idx):
        w = sd[f"mlp.{j}.weight"].clone().to(torch.float64)
        b = sd[f"mlp.{j}.bias"].clone().to(torch.float64)
        if i == 0 and "obs_normalizer._mean" in sd and "obs_normalizer._std" in sd:
            mean = sd["obs_normalizer._mean"].reshape(-1).to(torch.float64)
            std = sd["obs_normalizer._std"].reshape(-1).to(torch.float64)
            eps = 1e-2  # RSL-RL EmpiricalNormalization default eps
            scale = 1.0 / (std + eps)
            w_fused = w * scale[None, :]
            b_fused = b - w_fused @ mean
            # Verify exact algebraic fusion against explicit normalization on random inputs.
            x_test = torch.randn(200, w.shape[1], dtype=torch.float64)
            y_ref = ((x_test - mean) * scale) @ w.T + b
            y_fus = x_test @ w_fused.T + b_fused
            err = float((y_ref - y_fus).abs().max())
            if err > 1e-6:
                raise SystemExit(f"Normalizer fusion verification failed: max err {err:.2e}")
            print(f"Fused EmpiricalNormalization into mlp.{j} (max err {err:.2e})")
            w, b = w_fused, b_fused
        elif i == 0 and any("normalizer" in k for k in sd):
            raise SystemExit(f"Unsupported normalizer keys: {[k for k in sd if 'normalizer' in k]}")

        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data = w.to(torch.float32)
        lin.bias.data = b.to(torch.float32)
        layers.append(lin)
        if i < len(idx) - 1:
            layers.append(torch.nn.ELU())

    net = torch.nn.Sequential(*layers).eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx_path = out.with_suffix(".onnx")
    torch.onnx.export(net, torch.zeros(1, layers[0].in_features), str(onnx_path), input_names=["obs"],
                      output_names=["actions"], opset_version=17, dynamo=False)
    shutil.copy(ckpt, out.with_suffix(".pt"))
    print(f"{onnx_path} ({len(idx)} layers)")
    cmd = [sys.executable, str(ROOT / "tools" / "onnx_to_npz.py"), str(onnx_path)]
    if layers[-1].out_features == 7 and layers[0].in_features == 27:
        span_str = ",".join(f"{float(v):.6f}" for v in np.broadcast_to(arm_cfg.BOUNCE_SPAN, (7,)))
        cmd += ["--bounce-span", span_str]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
