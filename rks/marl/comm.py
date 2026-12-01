"""Communication layers for the MARL actors (PyTorch, batched, differentiable).

Every layer has the same interface:

    out = layer(h, geo, drop)          h:    list over agents of (B, H) embeddings of the local observations
                                       geo:  list over agents of dicts with the agent's geometry (see `geometry`)
                                       drop: (B, K, N) bool, True = the message of agent n is lost in round k
    out["z"][i]      (B, d_z)   features for the actor of agent i
    out["twist"][i]  (B, 6)     a twist in agent i's frame, used by the structured actor
    out["qdot"][i]   (B, n_i)   optional joint-velocity prior (per-body sheaf only)
    out["xi"]        list of (B, 6) residuals (penalized by lambda_xi), may be empty

Bandwidth: every layer sends one 6-number message per agent per round, for K rounds.

Layers
  none      no communication
  commnet   mean of messages, fixed scalar weights (CommNet / GCN class of Prop. 7.1)
  gat       one attention layer per round, scores may use the edge features, messages are not transformed
  mpnn      message-passing with the edge features inside an MLP message function (the strongest baseline)
  sheaf     per-robot sheaf (D1 = robot); maps = Ad of the grasp transform with residual (D2), or learned
  sheaf_body per-body sheaf (D1 = body): links are nodes, joints are local edges, grasps are interface edges
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .. import torch_lie as tl

# ----------------------------------------------------------------------------- geometry


def geometry(maps_i: dict, dtype=torch.float32) -> dict:
    """Pick from the environment's per-agent `maps` what the layers need, cast to the network dtype."""
    keys = ("T_F_ee", "J_F", "links_F", "T_F_obj_grasp", "T_ee_O_nominal")
    return {k: maps_i[k].to(dtype) for k in keys}


def edge_features(geo: list[dict], i: int, j: int) -> torch.Tensor:
    """Relative pose T_{F_i, F_j} through the object (grasp-based estimates), 9 numbers. Given to GAT and MPNN
    as an edge attribute 'known on the edge', not counted in the bandwidth."""
    T = geo[i]["T_F_obj_grasp"] @ tl.inv_T(geo[j]["T_F_obj_grasp"])
    return tl.pose_features(T)


def mlp(din, dout, hidden=128, layers=2, act=nn.Tanh, last_scale=1.0):
    mods, d = [], din
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), act()]
        d = hidden
    last = nn.Linear(d, dout)
    with torch.no_grad():
        last.weight.mul_(last_scale)
        last.bias.zero_()
    mods.append(last)
    return nn.Sequential(*mods)


def small_linear(din, dout, scale=0.1):
    """Linear head with a small initial output (twists start slow)."""
    lin = nn.Linear(din, dout)
    with torch.no_grad():
        lin.weight.mul_(scale)
        lin.bias.zero_()
    return lin


def _received(drop, k, i, n_agents):
    """(B, N) float mask of the messages agent i has at round k (its own is always available)."""
    if drop is None:
        return None
    m = (~drop[:, k, :]).float()
    m[:, i] = 1.0
    return m


# ----------------------------------------------------------------------------- baselines


class NoComm(nn.Module):
    def __init__(self, n_agents, H, **_):
        super().__init__()
        self.twist = nn.ModuleList([small_linear(H, 6) for _ in range(n_agents)])

    def forward(self, h, geo, drop=None):
        return dict(z=h, twist=[self.twist[i](h[i]) for i in range(len(h))], xi=[])


class CommNet(nn.Module):
    """h_i <- tanh(W_h h_i + W_c mean_{j != i} m_j), m_j = W_m h_j in R^6."""

    def __init__(self, n_agents, H, rounds=2, **_):
        super().__init__()
        self.K = rounds
        self.msg = nn.ModuleList([nn.Linear(H, 6) for _ in range(rounds)])
        self.upd_h = nn.ModuleList([nn.Linear(H, H) for _ in range(rounds)])
        self.upd_c = nn.ModuleList([nn.Linear(6, H) for _ in range(rounds)])
        self.twist = nn.ModuleList([small_linear(H, 6) for _ in range(n_agents)])

    def forward(self, h, geo, drop=None):
        N = len(h)
        for k in range(self.K):
            m = torch.stack([self.msg[k](x) for x in h], 1)  # (B, N, 6)
            new = []
            for i in range(N):
                w = torch.ones(m.shape[0], N, device=m.device) if drop is None else _received(drop, k, i, N)
                w = w.clone()
                w[:, i] = 0.0
                c = (w[..., None] * m).sum(1) / w.sum(1, keepdim=True).clamp(min=1.0)
                new.append(torch.tanh(self.upd_h[k](h[i]) + self.upd_c[k](c)))
            h = new
        return dict(z=h, twist=[self.twist[i](h[i]) for i in range(N)], xi=[])


class GAT(nn.Module):
    """One attention layer per round over {self, neighbours}; scores see the edge features, messages do not."""

    def __init__(self, n_agents, H, rounds=2, **_):
        super().__init__()
        self.K = rounds
        self.msg = nn.ModuleList([nn.Linear(H, 6) for _ in range(rounds)])
        self.score = nn.ModuleList([mlp(H + 6 + 9, 1, hidden=64, layers=1) for _ in range(rounds)])
        self.upd_h = nn.ModuleList([nn.Linear(H, H) for _ in range(rounds)])
        self.upd_c = nn.ModuleList([nn.Linear(6, H) for _ in range(rounds)])
        self.twist = nn.ModuleList([small_linear(H, 6) for _ in range(n_agents)])

    def forward(self, h, geo, drop=None):
        N = len(h)
        B = h[0].shape[0]
        eye_feat = tl.pose_features(torch.eye(4, device=h[0].device).expand(B, 4, 4))
        for k in range(self.K):
            m = [self.msg[k](x) for x in h]
            new = []
            for i in range(N):
                scores, msgs = [], []
                for j in range(N):
                    ef = eye_feat if j == i else edge_features(geo, i, j)
                    s = self.score[k](torch.cat([h[i], m[j], ef], -1)).squeeze(-1)
                    if drop is not None and j != i:
                        s = s.masked_fill(drop[:, k, j], -1e9)
                    scores.append(s)
                    msgs.append(m[j])
                a = torch.softmax(torch.stack(scores, 1), 1)  # (B, N) scalar weights
                agg = (a[..., None] * torch.stack(msgs, 1)).sum(1)
                new.append(torch.tanh(self.upd_h[k](h[i]) + self.upd_c[k](agg)))
            h = new
        return dict(z=h, twist=[self.twist[i](h[i]) for i in range(N)], xi=[])


class MPNN(nn.Module):
    """Messages m_j in R^6 are sent; the receiver applies an MLP to (m_j, edge features of (i, j))."""

    def __init__(self, n_agents, H, rounds=2, **_):
        super().__init__()
        self.K = rounds
        self.msg = nn.ModuleList([nn.Linear(H, 6) for _ in range(rounds)])
        self.edge = nn.ModuleList([mlp(6 + 9, H, hidden=128, layers=2) for _ in range(rounds)])
        self.upd_h = nn.ModuleList([nn.Linear(H, H) for _ in range(rounds)])
        self.upd_c = nn.ModuleList([nn.Linear(H, H) for _ in range(rounds)])
        self.twist = nn.ModuleList([small_linear(H, 6) for _ in range(n_agents)])

    def forward(self, h, geo, drop=None):
        N = len(h)
        for k in range(self.K):
            m = [self.msg[k](x) for x in h]
            new = []
            for i in range(N):
                acc, cnt = 0.0, 0.0
                for j in range(N):
                    if j == i:
                        continue
                    mu = self.edge[k](torch.cat([m[j], edge_features(geo, i, j)], -1))
                    w = 1.0 if drop is None else (~drop[:, k, j]).float()[:, None]
                    acc = acc + w * mu
                    cnt = cnt + w
                c = acc / (cnt.clamp(min=1.0) if torch.is_tensor(cnt) else max(cnt, 1.0))
                new.append(torch.tanh(self.upd_h[k](h[i]) + self.upd_c[k](c)))
            h = new
        return dict(z=h, twist=[self.twist[i](h[i]) for i in range(N)], xi=[])


# ----------------------------------------------------------------------------- sheaf helpers


class GraspMaps(nn.Module):
    """Restriction maps from agent i's frame to the object frame (choice D2).

    prior:     P_i = Ad(T~_{O,F_i}),  T~_{O,F_i} = T_{O,ee}^{nom} exp([xi_i]) T_{ee,F_i}   (Def. 8.1)
               xi: "none" | "const" (one learnable twist per agent) | "mlp" (xi = s * tanh(MLP(h_i) + b_i))
               With the environment's calibration error eps_i, the ideal residual is xi_i = eps_i.
    learned:   P_i = I + MLP(h_i) reshaped to 6x6 (fully learned maps, ablation A1)
    orthogonal:P_i = exp(skew(MLP(h_i))) in SO(6) (maps in O(d), ablation A10)
    """

    def __init__(self, n_agents, H, maps="prior", residual="const", xi_scale=(0.2, 0.05)):
        super().__init__()
        self.maps, self.residual = maps, residual
        self.register_buffer("scale", torch.tensor([xi_scale[0]] * 3 + [xi_scale[1]] * 3))
        self.bias = nn.Parameter(torch.zeros(n_agents, 6))
        if residual == "mlp":
            self.net = nn.ModuleList([mlp(H, 6, hidden=64, layers=1, last_scale=0.01) for _ in range(n_agents)])
        if maps in ("learned", "orthogonal"):
            self.free = nn.ModuleList([mlp(H, 36, hidden=128, layers=2, last_scale=0.01) for _ in range(n_agents)])

    def xi(self, i, h_i):
        if self.residual == "none" or self.maps != "prior":
            return None
        pre = self.bias[i].expand(h_i.shape[0], 6)
        if self.residual == "mlp":
            pre = pre + self.net[i](h_i)
        return self.scale * torch.tanh(pre / self.scale.clamp(min=1e-6)) if self.residual == "mlp" else pre

    def forward(self, i, h_i, g):
        B = h_i.shape[0]
        xi = self.xi(i, h_i)
        if self.maps == "prior":
            T_O_ee = tl.inv_T(g["T_ee_O_nominal"])
            if xi is not None:
                T_O_ee = T_O_ee @ tl.exp_se3(xi)
            P = tl.Ad(T_O_ee @ tl.inv_T(g["T_F_ee"]))
        elif self.maps == "learned":
            P = torch.eye(6, device=h_i.device).expand(B, 6, 6) + self.free[i](h_i).view(B, 6, 6)
        elif self.maps == "orthogonal":
            A = self.free[i](h_i).view(B, 6, 6)
            P = torch.matrix_exp(A - A.transpose(-1, -2))
        else:
            raise ValueError(self.maps)
        return P, xi


# ----------------------------------------------------------------------------- per-robot sheaf


class SheafRobot(nn.Module):
    """D1 = one node per robot. Node stalk: a proposal of the object twist in the agent's frame. The object node is
    computed on each robot from the messages it receives (D8 = "on each robot"), i.e. it is eliminated.

    Round k, agent i: y_i = P_i x_i is sent; target_i = mean of y_i and the received y_j;
        normalized: x_i <- x_i - alpha P_i^{-1} (y_i - target_i)      (equivariant under any change of frame)
        euclid:     x_i <- x_i - alpha/lambda P_i^T (y_i - target_i)   (lambda = max_i lambda_max(P_i^T P_i))
    """

    def __init__(self, n_agents, H, rounds=2, diffusion="normalized", alpha=1.0, maps="prior", residual="const",
                 **_):
        super().__init__()
        self.K, self.diffusion, self.alpha = rounds, diffusion, alpha
        self.enc = nn.ModuleList([small_linear(H, 6) for _ in range(n_agents)])
        self.maps = GraspMaps(n_agents, H, maps, residual)

    def forward(self, h, geo, drop=None):
        N = len(h)
        x = [self.enc[i](h[i]) for i in range(N)]
        PX = [self.maps(i, h[i], geo[i]) for i in range(N)]
        P = [p for p, _ in PX]
        xis = [xi for _, xi in PX if xi is not None]
        x0 = x
        if self.diffusion == "euclid":
            lam = torch.stack([torch.linalg.eigvalsh(Pi.transpose(-1, -2) @ Pi)[:, -1] for Pi in P], 1).amax(1)
            lam = lam.detach()[:, None]
        energy = 0.0
        for k in range(self.K):
            y = torch.stack([(P[i] @ x[i].unsqueeze(-1)).squeeze(-1) for i in range(N)], 1)  # (B, N, 6)
            new = []
            for i in range(N):
                w = torch.ones(y.shape[0], N, device=y.device) if drop is None else _received(drop, k, i, N)
                target = (w[..., None] * y).sum(1) / w.sum(1, keepdim=True)
                r = y[:, i] - target
                if self.diffusion == "normalized":
                    dx = torch.linalg.solve(P[i], r.unsqueeze(-1)).squeeze(-1)
                    new.append(x[i] - self.alpha * dx)
                else:
                    dx = (P[i].transpose(-1, -2) @ r.unsqueeze(-1)).squeeze(-1)
                    new.append(x[i] - self.alpha / lam * dx)
            x = new
        y = torch.stack([(P[i] @ x[i].unsqueeze(-1)).squeeze(-1) for i in range(N)], 1)
        energy = ((y - y.mean(1, keepdim=True)) ** 2).sum((1, 2))
        z = [torch.cat([h[i], x[i], x0[i]], -1) for i in range(N)]
        return dict(z=z, twist=x, xi=xis, energy=energy)


# ----------------------------------------------------------------------------- per-body sheaf


class SheafBody(nn.Module):
    """D1 = one node per rigid body: the links of every arm (stalk se(3), twists in the agent's frame) and the
    object; the base is fixed. Joint edges are local (each robot evaluates them itself): restriction map
    Pi_j = sqrt(k_j) (I - s_j s_j^T / |s_j|^2) on both sides, with s_j the joint screw (column of J_F), optionally
    corrected by a learned residual and a learned stiffness k_j (D2 = "joints"). Grasp edges are the only ones that
    cross robots: link n_i -> object with P_i (GraspMaps) and I. The object node starts at the mean of the received
    P_i x_ee_i and is updated by the same diffusion (an edge server, D8 = "explicit").
    The joint-velocity prior read from the diffused link twists is qdot_j = s_j^T (V_j - V_{j-1}) / |s_j|^2.
    """

    def __init__(self, n_agents, H, n_joints, rounds=2, diffusion="normalized", alpha=0.5, maps="prior",
                 residual="const", learn_joints=False, **_):
        super().__init__()
        self.K, self.diffusion, self.alpha, self.n = rounds, diffusion, alpha, list(n_joints)
        self.link_enc = nn.ModuleList([mlp(H + 9, 6, hidden=64, layers=1, last_scale=0.1) for _ in n_joints])
        self.maps = GraspMaps(n_agents, H, maps, residual)
        self.learn_joints = learn_joints
        if learn_joints:
            self.ds = nn.ParameterList([nn.Parameter(torch.zeros(n, 6)) for n in n_joints])
            self.logk = nn.ParameterList([nn.Parameter(torch.zeros(n)) for n in n_joints])

    def _screws(self, i, g):
        s = g["J_F"].transpose(-1, -2)  # (B, n, 6)
        if self.learn_joints:
            s = s + 0.1 * torch.tanh(self.ds[i])
        return s

    def forward(self, h, geo, drop=None):
        N = len(h)
        B = h[0].shape[0]
        dev = h[0].device
        n = self.n
        off = [0]
        for ni in n:
            off.append(off[-1] + 6 * ni)
        o_obj = off[-1]
        C0 = o_obj + 6
        # node states
        xs = []
        for i in range(N):
            lf = tl.pose_features(geo[i]["links_F"])  # (B, n, 9)
            hin = torch.cat([h[i][:, None].expand(B, n[i], h[i].shape[-1]), lf], -1)
            xs.append(self.link_enc[i](hin).reshape(B, -1))
        PX = [self.maps(i, h[i], geo[i]) for i in range(N)]
        P = [p for p, _ in PX]
        xis = [xi for _, xi in PX if xi is not None]
        y_ee = torch.stack([(P[i] @ xs[i][:, -6:].unsqueeze(-1)).squeeze(-1) for i in range(N)], 1)
        x = torch.cat(xs + [y_ee.mean(1)], -1)
        # coboundary blocks
        rows = []  # list of (row_block (B, 6, C0), is_grasp_of_agent or None)
        eye = torch.eye(6, device=dev)
        screws = []
        for i in range(N):
            s = self._screws(i, geo[i])
            screws.append(s)
            sn = s / s.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            Pi = eye - sn.unsqueeze(-1) * sn.unsqueeze(-2)  # (B, n, 6, 6)
            if self.learn_joints:
                Pi = Pi * torch.exp(0.5 * self.logk[i])[None, :, None, None]
            for j in range(n[i]):
                R = torch.zeros(B, 6, C0, device=dev)
                R[:, :, off[i] + 6 * j: off[i] + 6 * j + 6] = Pi[:, j]
                if j > 0:
                    R[:, :, off[i] + 6 * (j - 1): off[i] + 6 * j] = -Pi[:, j]
                rows.append((R, None))
            R = torch.zeros(B, 6, C0, device=dev)
            R[:, :, o_obj:] = eye
            R[:, :, off[i + 1] - 6: off[i + 1]] = -P[i]
            rows.append((R, i))
        D = torch.cat([r for r, _ in rows], 1)  # (B, C1, C0)
        grasp_rows = [(idx, a) for idx, (_, a) in enumerate(rows) if a is not None]
        L_full = D.transpose(-1, -2) @ D
        if self.diffusion == "normalized":
            Dg = torch.zeros_like(L_full)
            for a in range(0, C0, 6):
                Dg[:, a:a + 6, a:a + 6] = L_full[:, a:a + 6, a:a + 6]
            Dg = Dg + 1e-4 * torch.eye(C0, device=dev)
        else:
            lam = torch.linalg.eigvalsh(L_full)[:, -1].detach()[:, None]
        for k in range(self.K):
            if drop is None:
                L = L_full
            else:
                mask = torch.ones(B, D.shape[1], device=dev)
                for idx, a in grasp_rows:
                    mask[:, 6 * idx: 6 * idx + 6] = (~drop[:, k, a]).float()[:, None]
                Dm = D * mask[..., None]
                L = Dm.transpose(-1, -2) @ Dm
            step = (L @ x.unsqueeze(-1)).squeeze(-1)
            if self.diffusion == "normalized":
                x = x - self.alpha * torch.linalg.solve(Dg, step.unsqueeze(-1)).squeeze(-1)
            else:
                x = x - step / lam
        energy = ((D @ x.unsqueeze(-1)).squeeze(-1) ** 2).sum(-1)
        z, twist, qdot = [], [], []
        for i in range(N):
            V = x[:, off[i]: off[i + 1]].view(B, n[i], 6)
            Vprev = torch.cat([torch.zeros(B, 1, 6, device=dev), V[:, :-1]], 1)
            s = screws[i]
            qd = ((V - Vprev) * s).sum(-1) / (s * s).sum(-1).clamp(min=1e-6)
            qdot.append(qd)
            twist.append(V[:, -1])
            z.append(torch.cat([h[i], V.reshape(B, -1)], -1))
        return dict(z=z, twist=twist, qdot=qdot, xi=xis, energy=energy)


def make_comm(kind: str, n_agents: int, H: int, n_joints, **kw) -> nn.Module:
    table = dict(none=NoComm, commnet=CommNet, gat=GAT, mpnn=MPNN, sheaf=SheafRobot, sheaf_body=SheafBody)
    if kind == "sheaf_body":
        return SheafBody(n_agents, H, n_joints, **kw)
    return table[kind](n_agents, H, **kw)
