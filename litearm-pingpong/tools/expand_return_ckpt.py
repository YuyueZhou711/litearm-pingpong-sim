#!/usr/bin/env python3
"""Convert a checkpoint to a new joint window (action range) and a critic input that grew by 3.

  * actor: actions in [-1, 1] map to the joint window as target = c + h * a (c = centre, h = half width per joint).
    For old window (c3, h3) and new window (c4, h4) the same target is a' = s * a + b, s = h3 / h4, b = (c3 - c4) / h4.
    The last layer, the noise std and the last-action inputs of the first layer are rescaled accordingly (targets are
    clipped by the new window where it is narrower)
  * critic: 3 zero columns inserted in the flags term (play-this-ball, target x, y); last-action inputs rescaled as
    for the actor
  * optimizer: Adam moments of the changed tensors are reset, the rest and the learning rate are kept

    python tools/expand_return_ckpt.py <old model.pt> <out.pt>     # needs torch (env_isaaclab3)
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import spec  # noqa: E402

OBS_LAST_ACTION = slice(19, 25)  # actor obs: joint pos 6 | joint vel 6 | ball 7 | last action 6
CRIT_FLAGS_END = 6 + 6 + 3 + 3 + 3 + 3 + 6  # critic: q, dq, ball p, v, paddle p, n, flags(6) | bias 6 | last action 6
CRIT_NEW = 3


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    ck = torch.load(src, map_location="cpu", weights_only=False)
    L3 = torch.tensor(spec.RETURN.JOINT_LIMITS, dtype=torch.float32)
    L4 = torch.tensor(spec.RETURN_V4.JOINT_LIMITS, dtype=torch.float32)
    c3, h3 = L3.mean(1), (L3[:, 1] - L3[:, 0]) / 2
    c4, h4 = L4.mean(1), (L4[:, 1] - L4[:, 0]) / 2
    s, b = h3 / h4, (c3 - c4) / h4
    print("per joint: scale", s.numpy().round(3), "offset", b.numpy().round(3))

    A = ck["actor_state_dict"]
    A["mlp.6.weight"] = s[:, None] * A["mlp.6.weight"]
    A["mlp.6.bias"] = s * A["mlp.6.bias"] + b
    A["distribution.std_param"] = s * A["distribution.std_param"]
    W = A["mlp.0.weight"]  # input a' -> a = (a' - b) / s
    A["mlp.0.bias"] = A["mlp.0.bias"] - W[:, OBS_LAST_ACTION] @ (b / s)
    W[:, OBS_LAST_ACTION] = W[:, OBS_LAST_ACTION] / s
    A["mlp.0.weight"] = W

    C = ck["critic_state_dict"]
    Wc = C["mlp.0.weight"]
    n_in = Wc.shape[1]
    la = slice(n_in - 6, n_in)
    C["mlp.0.bias"] = C["mlp.0.bias"] - Wc[:, la] @ (b / s)
    Wc[:, la] = Wc[:, la] / s
    C["mlp.0.weight"] = torch.cat([Wc[:, :CRIT_FLAGS_END], torch.zeros(Wc.shape[0], CRIT_NEW), Wc[:, CRIT_FLAGS_END:]], 1)
    print(f"critic input {n_in} -> {C['mlp.0.weight'].shape[1]}")

    # optimizer: params = actor (std, mlp 0..6) then critic (mlp 0..6); restart the moments of what changed
    new_shapes = {0: A["distribution.std_param"].shape, 1: A["mlp.0.weight"].shape, 2: A["mlp.0.bias"].shape,
                  7: A["mlp.6.weight"].shape, 8: A["mlp.6.bias"].shape, 9: C["mlp.0.weight"].shape,
                  10: C["mlp.0.bias"].shape}
    st = ck["optimizer_state_dict"]["state"]
    for i, shp in new_shapes.items():
        st[i]["exp_avg"] = torch.zeros(shp)
        st[i]["exp_avg_sq"] = torch.zeros(shp)
    torch.save(ck, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
