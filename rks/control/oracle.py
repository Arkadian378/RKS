"""Analytical controllers for TwoArmTransport.

CentralizedOracle  - uses the true state: upper bound and sanity check of the environment.
DecentralizedExpert - each arm plans from its own observations in its own frame and optionally talks over the
                      per-robot sheaf (D1 minimal version). It is the hand-designed analogue of the learned method
                      and is used to check that the environment produces the phenomena the experiments rely on.
"""
from __future__ import annotations

import torch

from .. import torch_lie as tl
from ..torch_robots import dls


def _goal_twist(T_O: torch.Tensor, T_G: torch.Tensor, gain: float, w_max: float, v_max: float) -> torch.Tensor:
    """Twist (in the frame where T_O, T_G are expressed) that drives T_O towards T_G, saturated."""
    zb = tl.log_se3(tl.inv_T(T_O) @ T_G) * gain  # body twist in the object frame
    s = torch.ones_like(zb[..., 0])
    s = torch.minimum(s, w_max / (zb[..., :3].norm(dim=-1) + 1e-12))
    s = torch.minimum(s, v_max / (zb[..., 3:].norm(dim=-1) + 1e-12))
    zb = zb * s[..., None]
    return (tl.Ad(T_O) @ zb.unsqueeze(-1)).squeeze(-1)


class CentralizedOracle:
    def __init__(self, env, gain=1.5, w_max=0.6, v_max=0.25, k_corr=5.0):
        self.env, self.gain, self.w_max, self.v_max, self.k_corr = env, gain, w_max, v_max, k_corr

    def act(self, _obs=None):
        st = self.env.true_state()
        V_O = _goal_twist(st["T_sO"], st["T_goal"], self.gain, self.w_max, self.v_max)
        acts = []
        for i in range(2):
            corr = tl.log_se3(st["T_sO"] @ tl.inv_T(st["O"][i]))  # move O_i back onto T_sO
            acts.append(dls(st["J"][i], V_O + self.k_corr * corr))
        return acts


class DecentralizedExpert:
    """comm: "none" | "sheaf" (normalized, edge-space) | "sheaf_euclid" (plain Laplacian). map_source: "nominal" (proprioception + nominal grasp) | "true" (oracle residual).

    The sheaf step is the per-robot sheaf with the object node eliminated: agent i sends y_i = P_i x_i,
    P_i = Ad(T_{O,F_i}); after `rounds` rounds of the normalized (edge-space) diffusion with step `alpha`,
    x_i <- x_i - alpha P_i^{-1}(y_i - y_mean). With alpha = 1 and one round this is the exact mean of Prop. 6.3.
    `drop` is the probability that a message is lost in a round.
    """

    def __init__(self, env, comm="sheaf", map_source="nominal", object_source="vision",
                 gain=1.5, w_max=0.6, v_max=0.25, k_force=0.0, rounds=1, alpha=1.0, drop=0.0):
        self.env = env
        self.comm, self.map_source, self.object_source = comm, map_source, object_source
        self.gain, self.w_max, self.v_max, self.k_force = gain, w_max, v_max, k_force
        self.rounds, self.alpha, self.drop = rounds, alpha, drop

    def act(self, out):
        env, maps = self.env, out["maps"]
        x, P = [], []
        for i in range(2):
            m = maps[i]
            T_FO = m["T_F_obj_vision"] if self.object_source == "vision" else m["T_F_obj_grasp"]
            x.append(_goal_twist(T_FO, m["T_F_goal"], self.gain, self.w_max, self.v_max))
            if self.map_source == "true":
                # object pose in F_i through the TRUE grasp (what a perfectly learned residual would give)
                T_FO_map = m["T_F_ee"] @ tl.inv_T(env.T_grasp_true[i])
            else:
                T_FO_map = m["T_F_obj_grasp"]
            P.append(tl.Ad(tl.inv_T(T_FO_map)))  # Ad(T_{O,F_i}): F_i coordinates -> object coordinates
        if self.comm == "sheaf":
            B = x[0].shape[0]
            for _ in range(self.rounds):
                y = [(P[i] @ x[i].unsqueeze(-1)).squeeze(-1) for i in range(2)]
                recv = [torch.rand(B, generator=env.gen, dtype=x[0].dtype) >= self.drop for _ in range(2)]
                new = []
                for i in range(2):
                    j = 1 - i
                    ok = recv[j].to(x[i].device)[:, None]
                    target = torch.where(ok, 0.5 * (y[i] + y[j]), y[i])
                    dx = torch.linalg.solve(P[i], (y[i] - target).unsqueeze(-1)).squeeze(-1)
                    new.append(x[i] - self.alpha * dx)
                x = new
        elif self.comm == "sheaf_euclid":
            # plain Euclidean sheaf diffusion x <- x - a L x on the edge A--B, a = 1/lambda_max(L) per env
            PA, PB = P
            D = torch.cat([PA, -PB], -1)                      # (B, 6, 12)
            L = D.transpose(-1, -2) @ D
            a = 1.0 / torch.linalg.eigvalsh(L)[:, -1]
            z = torch.cat(x, -1).unsqueeze(-1)
            for _ in range(self.rounds):
                z = z - a[:, None, None] * (L @ z)
            x = [z[:, :6, 0], z[:, 6:, 0]]
        acts = []
        for i in range(2):
            V = x[i]
            if self.k_force > 0:
                # admittance: yield to the sensed wrench. Flange wrench -> object frame with the nominal grasp,
                # divide by the stiffness to get the deformation twist, express it in F_i.
                m = maps[i]
                W_ee = m["wrench_ee"]
                K = torch.tensor([env.cfg.k_rot] * 3 + [env.cfg.k_trans] * 3, dtype=W_ee.dtype, device=W_ee.device)
                Ad_eeO = tl.Ad(m["T_ee_O_nominal"])  # Ad(T_{ee,O}); W_O = Ad(T_{ee,O})^T W_ee
                xi_O = (Ad_eeO.transpose(-1, -2) @ W_ee.unsqueeze(-1)).squeeze(-1) / K
                V = V + self.k_force * (tl.Ad(m["T_F_obj_grasp"]) @ xi_O.unsqueeze(-1)).squeeze(-1)
            acts.append(dls(maps[i]["J_F"], V))
        return acts


def rollout(env, policy, n_steps: int):
    out = env.reset()
    for _ in range(n_steps):
        out, *_ = env.step(policy.act(out))
    return env.stats.summary()
