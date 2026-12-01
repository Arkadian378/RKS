"""Batched SE(3) algebra in PyTorch (same conventions as rks.lie). All functions act on leading batch dims."""
from __future__ import annotations

import torch


def skew(p: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(p[..., 0])
    return torch.stack([
        torch.stack([z, -p[..., 2], p[..., 1]], -1),
        torch.stack([p[..., 2], z, -p[..., 0]], -1),
        torch.stack([-p[..., 1], p[..., 0], z], -1),
    ], -2)


def make_T(R: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    T = torch.zeros(*R.shape[:-2], 4, 4, dtype=R.dtype, device=R.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = p
    T[..., 3, 3] = 1.0
    return T


def inv_T(T: torch.Tensor) -> torch.Tensor:
    R, p = T[..., :3, :3], T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    return make_T(Rt, -(Rt @ p.unsqueeze(-1)).squeeze(-1))


def Ad(T: torch.Tensor) -> torch.Tensor:
    R, p = T[..., :3, :3], T[..., :3, 3]
    A = torch.zeros(*T.shape[:-2], 6, 6, dtype=T.dtype, device=T.device)
    A[..., :3, :3] = R
    A[..., 3:, 3:] = R
    A[..., 3:, :3] = skew(p) @ R
    return A


def Ad_inv(T: torch.Tensor) -> torch.Tensor:
    return Ad(inv_T(T))


def _coeffs(th: torch.Tensor):
    """sin(t)/t, (1-cos t)/t^2, (t - sin t)/t^3 with Taylor expansions near 0."""
    small = th < 1e-4
    ts = torch.where(small, torch.ones_like(th), th)
    t2 = th * th
    a = torch.where(small, 1 - t2 / 6, torch.sin(ts) / ts)
    b = torch.where(small, 0.5 - t2 / 24, (1 - torch.cos(ts)) / ts**2)
    c = torch.where(small, 1.0 / 6 - t2 / 120, (ts - torch.sin(ts)) / ts**3)
    return a, b, c


def exp_se3(V: torch.Tensor) -> torch.Tensor:
    w, v = V[..., :3], V[..., 3:]
    th = w.norm(dim=-1)
    a, b, c = _coeffs(th)
    W = skew(w)
    W2 = W @ W
    eye = torch.eye(3, dtype=V.dtype, device=V.device).expand(W.shape)
    R = eye + a[..., None, None] * W + b[..., None, None] * W2
    Jl = eye + b[..., None, None] * W + c[..., None, None] * W2
    return make_T(R, (Jl @ v.unsqueeze(-1)).squeeze(-1))


def log_so3(R: torch.Tensor) -> torch.Tensor:
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    c = ((tr - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    th = torch.acos(c)
    vee = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    small = th < 1e-4
    ts = torch.where(small, torch.ones_like(th), th)
    k = torch.where(small, 0.5 + th**2 / 12, ts / (2 * torch.sin(ts)))
    # rotations close to pi are not expected in this environment (errors are bounded well below pi)
    return k[..., None] * vee


def log_se3(T: torch.Tensor) -> torch.Tensor:
    w = log_so3(T[..., :3, :3])
    th = w.norm(dim=-1)
    _, b, c = _coeffs(th)
    W = skew(w)
    eye = torch.eye(3, dtype=T.dtype, device=T.device).expand(W.shape)
    Jl = eye + b[..., None, None] * W + c[..., None, None] * (W @ W)
    v = torch.linalg.solve(Jl, T[..., :3, 3].unsqueeze(-1)).squeeze(-1)
    return torch.cat([w, v], -1)


def rot_angle(R: torch.Tensor) -> torch.Tensor:
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    return torch.acos(((tr - 1) / 2).clamp(-1.0, 1.0))


def random_rotation(n: int, generator: torch.Generator | None = None, dtype=torch.float64) -> torch.Tensor:
    q = torch.randn(n, 4, generator=generator, dtype=dtype)
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def pose_features(T: torch.Tensor) -> torch.Tensor:
    """9 numbers per pose: position and the first two columns of R (continuous 6D rotation encoding)."""
    return torch.cat([T[..., :3, 3], T[..., :3, 0], T[..., :3, 1]], -1)
