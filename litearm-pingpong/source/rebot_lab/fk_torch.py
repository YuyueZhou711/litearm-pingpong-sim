"""Batched forward kinematics in torch (GPU) from the same URDF chain as urdf_fk.UrdfChain: the paddle centre / normal
of many joint vectors at once -- used by the motion-zone wall in the action term (every policy step, every env)."""

from __future__ import annotations

import torch

from .urdf_fk import UrdfChain


class TorchChainFK:
    def __init__(self, urdf, tip_link: str, device):
        ch = UrdfChain(urdf, tip_link=tip_link)
        self.steps = []
        for j in ch.chain:
            ax = torch.tensor(j.axis, dtype=torch.float32, device=device)
            ax = ax / ax.norm().clamp(min=1e-12)
            K = torch.tensor([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], device=device)
            self.steps.append((torch.tensor(j.origin, dtype=torch.float32, device=device), K,
                               j.type in ("revolute", "continuous")))
        self.eye3 = torch.eye(3, device=device)

    def __call__(self, q: torch.Tensor):
        """q (N, 6) -> tip position (N, 3), tip z axis (N, 3) in the root (= robot base) frame."""
        n = q.shape[0]
        T = torch.eye(4, device=q.device).expand(n, 4, 4).clone()
        k = 0
        for origin, K, rev in self.steps:
            T = T @ origin
            if rev:
                th = q[:, k][:, None, None]
                Rm = self.eye3 + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)
                T = torch.cat([torch.cat([T[:, :3, :3] @ Rm, T[:, :3, 3:]], 2), T[:, 3:]], 1)
                k += 1
        return T[:, :3, 3], T[:, :3, 2]
