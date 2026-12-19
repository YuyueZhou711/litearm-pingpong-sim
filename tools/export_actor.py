#!/usr/bin/env python3
"""Export the actor of an rsl-rl checkpoint (MLP + ELU, no observation normalization) to ONNX (input "obs", output
"actions", batch 1: what eval_bounce.py / sim2sim_bounce.py use) and to .npz (real/deploy_bounce.py, numpy only).
Use this when Isaac Lab's play script is not convenient (Isaac Lab 3 changed its CLI). Needs torch: run it in the
Isaac Lab environment (env_isaaclab3).

    python tools/export_actor.py logs/rsl_rl/rebot_b601_bounce/<run>/model_2999.pt \\
        deploy/policies/bounce_v5_it2999
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


# Only the actor is exported; the .npz is read with plain numpy on the robot PC (no torch / onnxruntime there).
def main() -> None:
    ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    if any("normalizer" in k for k in sd):
        raise SystemExit("this actor has an observation normalizer: not supported here")
    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    layers = []
    for i, j in enumerate(idx):
        lin = torch.nn.Linear(sd[f"mlp.{j}.weight"].shape[1], sd[f"mlp.{j}.weight"].shape[0])
        lin.weight.data, lin.bias.data = sd[f"mlp.{j}.weight"].clone(), sd[f"mlp.{j}.bias"].clone()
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
    subprocess.run([sys.executable, str(ROOT / "tools" / "onnx_to_npz.py"), str(onnx_path)], check=True)


if __name__ == "__main__":
    main()
