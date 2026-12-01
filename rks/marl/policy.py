"""Actors (decentralized, with the communication layer) and the centralized critic."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from ..torch_robots import dls
from .comm import geometry, make_comm, mlp


class RunningNorm(nn.Module):
    """Running mean / std normalization (updated explicitly, not by backprop)."""

    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1])
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d**2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


@dataclass
class PolicyConfig:
    comm: str = "sheaf"               # none | commnet | gat | mpnn | sheaf | sheaf_body
    rounds: int = 2                   # K
    diffusion: str = "normalized"     # normalized | euclid (sheaf layers)
    alpha: float | None = None        # diffusion step (default 1.0 per-robot, 0.5 per-body)
    maps: str = "prior"               # prior | learned | orthogonal (sheaf layers, D2)
    residual: str = "const"           # none | const | mlp (prior maps only)
    learn_joints: bool = False        # per-body sheaf: learned joint screws and stiffnesses (D2)
    actor: str = "structured"         # structured: mean = J^+ twist (+ small MLP residual) | mlp
    sharing: str = "per_agent"        # per_agent | shared (D7: one encoder/actor conditioned on the morphology)
    hidden: int = 128
    init_log_std: float = -4.0        # exploration noise on joint velocities, std = exp(init_log_std) rad/s
    residual_actor_scale: float = 0.01


class MultiAgentPolicy(nn.Module):
    def __init__(self, cfg: PolicyConfig, obs_dims, act_dims, state_dim, morph: list[np.ndarray] | None = None):
        super().__init__()
        self.cfg = cfg
        self.N = len(obs_dims)
        self.obs_dims, self.act_dims = list(obs_dims), list(act_dims)
        H = cfg.hidden
        self.obs_norm = nn.ModuleList([RunningNorm(d) for d in obs_dims])
        self.state_norm = RunningNorm(state_dim)
        if cfg.sharing == "shared":
            self.max_obs, self.max_act = max(obs_dims), max(act_dims)
            morph = morph or [np.eye(self.N)[i] for i in range(self.N)]
            self.register_buffer("morph", torch.tensor(np.stack(morph), dtype=torch.float32))
            enc = mlp(self.max_obs + self.morph.shape[1], H, hidden=H, layers=1)
            self.enc = nn.ModuleList([enc] * self.N)
        else:
            self.enc = nn.ModuleList([mlp(d, H, hidden=H, layers=1) for d in obs_dims])
        kw = dict(rounds=cfg.rounds, diffusion=cfg.diffusion, maps=cfg.maps, residual=cfg.residual,
                  learn_joints=cfg.learn_joints)
        if cfg.alpha is not None:
            kw["alpha"] = cfg.alpha
        self.comm = make_comm(cfg.comm, self.N, H, act_dims, **kw)
        self._z_dims = None
        self.heads = None
        self.log_std = nn.ParameterList([nn.Parameter(torch.full((a,), cfg.init_log_std)) for a in act_dims])
        self.critic = mlp(state_dim, 1, hidden=256, layers=2)

    # ------------------------------------------------------------------ actors
    def _encode(self, obs):
        h = []
        for i in range(self.N):
            o = self.obs_norm[i](obs[i])
            if self.cfg.sharing == "shared":
                pad = torch.zeros(o.shape[0], self.max_obs - o.shape[1], device=o.device)
                o = torch.cat([o, pad, self.morph[i].expand(o.shape[0], -1)], -1)
            h.append(self.enc[i](o))
        return h

    def _build_heads(self, z):
        self._z_dims = [zi.shape[-1] for zi in z]
        sc = self.cfg.residual_actor_scale if self.cfg.actor == "structured" else 1.0
        if self.cfg.sharing == "shared":
            head = mlp(max(self._z_dims), self.max_act, hidden=self.cfg.hidden, layers=1, last_scale=sc)
            self.heads = nn.ModuleList([head] * self.N)
        else:
            self.heads = nn.ModuleList(
                [mlp(d, a, hidden=self.cfg.hidden, layers=1, last_scale=sc) for d, a in zip(self._z_dims, self.act_dims)])
        self.heads.to(z[0].device)

    def build(self, obs, geo_raw):
        """Instantiate the action heads (their input size depends on the communication layer)."""
        with torch.no_grad():
            self.forward_actor(obs, geo_raw, None)

    def forward_actor(self, obs, geo_raw, drop):
        dev = obs[0].device
        geo = [{k: v.to(dev) for k, v in geometry(g).items()} for g in geo_raw]
        h = self._encode(obs)
        out = self.comm(h, geo, drop)
        z = out["z"]
        if self.heads is None:
            self._build_heads(z)
        means = []
        for i in range(self.N):
            zi = z[i]
            if self.cfg.sharing == "shared":
                zi = torch.cat([zi, torch.zeros(zi.shape[0], max(self._z_dims) - zi.shape[1], device=zi.device)], -1)
            r = self.heads[i](zi)[:, : self.act_dims[i]]
            if self.cfg.actor == "structured":
                prior = out["qdot"][i] if "qdot" in out else dls(geo[i]["J_F"], out["twist"][i])
                mean = prior + r
            else:
                mean = r
            means.append(mean)
        return means, out

    def dist(self, means):
        return [torch.distributions.Normal(m, torch.exp(ls).expand_as(m)) for m, ls in zip(means, self.log_std)]

    @torch.no_grad()
    def act(self, obs, geo_raw, drop, deterministic=False):
        means, out = self.forward_actor(obs, geo_raw, drop)
        ds = self.dist(means)
        acts = [m if deterministic else d.sample() for m, d in zip(means, ds)]
        logp = torch.stack([d.log_prob(a).sum(-1) for d, a in zip(ds, acts)], -1)
        return acts, logp, out

    def value(self, state):
        return self.critic(self.state_norm(state)).squeeze(-1)

    def comm_parameters(self):
        return list(self.comm.parameters())

    def other_parameters(self):
        ids = {id(p) for p in self.comm_parameters()}
        return [p for p in self.parameters() if id(p) not in ids]


def morphology_descriptors(env) -> list[np.ndarray]:
    """mu_i: joint screws at the home configuration in the base frame, padded to 7 joints, plus n_i / 7."""
    out = []
    nmax = max(a.n for a in env.arms)
    for arm in env.arms:
        eye = torch.eye(4, dtype=torch.float64, device=arm.q_home.device)[None]
        _, J, _ = arm.kinematics(arm.q_home[None], eye)
        S = J[0].T.cpu().numpy()
        pad = np.zeros((nmax, 6))
        pad[: arm.n] = S
        out.append(np.concatenate([pad.ravel(), [arm.n / nmax]]))
    return out
