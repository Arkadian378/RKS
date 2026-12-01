"""Batched forward kinematics and space Jacobian in PyTorch, built from an rks.robots.Arm."""
from __future__ import annotations

import numpy as np
import torch

from .robots import Arm


class TorchArm:
    def __init__(self, arm: Arm, dtype=torch.float64, device="cpu"):
        self.name = arm.name
        self.n = arm.n
        kw = dict(dtype=dtype, device=device)
        self.pre = torch.tensor(np.stack(arm.pre), **kw)
        self.post = torch.tensor(np.stack(arm.post), **kw)
        self.T_flange = torch.tensor(arm.T_flange, **kw)
        self.q_min = torch.tensor(arm.q_min, **kw)
        self.q_max = torch.tensor(arm.q_max, **kw)
        self.q_home = torch.tensor(arm.q_home, **kw)

    @staticmethod
    def _Rz(q: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(q), torch.sin(q)
        T = torch.zeros(*q.shape, 4, 4, dtype=q.dtype, device=q.device)
        T[..., 0, 0], T[..., 0, 1], T[..., 1, 0], T[..., 1, 1] = c, -s, s, c
        T[..., 2, 2] = 1.0
        T[..., 3, 3] = 1.0
        return T

    def kinematics(self, q: torch.Tensor, T_base: torch.Tensor):
        """Returns (flange pose (B,4,4), space Jacobian (B,6,n), link poses (B,n,4,4)), all in the frame of T_base."""
        T = T_base
        cols, links = [], []
        Rz = self._Rz(q)
        for i in range(self.n):
            T = T @ self.pre[i]
            a, p = T[..., :3, 2], T[..., :3, 3]
            cols.append(torch.cat([a, torch.cross(p, a, dim=-1)], -1))
            T = T @ Rz[..., i, :, :] @ self.post[i]
            links.append(T)
        return T @ self.T_flange, torch.stack(cols, -1), torch.stack(links, -3)


def dls(J: torch.Tensor, V: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    """Damped least squares joint velocities: J^T (J J^T + lam^2 I)^{-1} V."""
    JJt = J @ J.transpose(-1, -2)
    eye = torch.eye(6, dtype=J.dtype, device=J.device)
    y = torch.linalg.solve(JJt + lam**2 * eye, V.unsqueeze(-1))
    return (J.transpose(-1, -2) @ y).squeeze(-1)
