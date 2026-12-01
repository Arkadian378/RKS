"""Quasi-static two-arm transport environment (vectorized, PyTorch).

Physics (first order, consistent with the velocity sheaf of the proposal):
  * Each arm is velocity controlled: q_i <- q_i + dt * qdot_i (clamped to joint limits).
  * Each grasp is a stiff 6-D spring between the flange and the object. Arm i "wants" the object at
        O_i = T_s,ee_i(q_i) @ inv(T_O,ee_i^true).
    With two equal springs and no external load the object sits at the geodesic midpoint
        T_sO = O_A exp(zeta / 2),   zeta = log(O_A^{-1} O_B)  (twist in the object frame),
    and the springs carry the internal wrench K * zeta / 2 (opposite on the two grasps). This is the
    self-equilibrated internal force of H^1 of the locked sheaf, the quantity the agents must keep small.
  * The episode fails if the internal moment or force exceeds its limit (the grasp would slip).

Heterogeneity: arm 0 is a UR5 (6R), arm 1 a Franka Panda (7R).
Frames (`frames`):
  * "shared": every agent observes in the world frame (the object orientation is random, so the observations
              themselves are randomly rotated; the two agents' coordinates are directly comparable).
  * "random": every agent observes in its own frame F_i = T_base_i T_off_i, with T_off_i a random pose drawn per
              agent and per episode (H2: frames known only through relative transforms). Same distribution of the
              agent's own observations as "shared", but messages are no longer comparable without transport.
  * "local":  every agent observes in its own base frame. Note that the relative pose of the two bases is fixed by
              the closed chain (grasps and joint angles), so it varies little between episodes.
Calibration error: the true grasp is T_O,ee^true = T_O,ee^nominal exp(eps_i). Agents only know the nominal
grasp, so maps computed from proprioception + nominal grasp are wrong by eps_i (the learned residual's target).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .. import torch_lie as tl
from ..robots import panda, ur5
from ..torch_robots import TorchArm


@dataclass
class EnvConfig:
    n_envs: int = 1024
    dt: float = 0.05
    horizon: int = 120
    frames: str = "shared"            # "shared" | "random" | "local"
    frame_offset_trans: float = 0.5   # "random" frames: std of the translation of T_off_i (m)
    obj_rot_deg: float = 180.0        # max rotation of the initial object pose from identity (180 = uniform)
    calib_rot_deg: float = 0.0        # grasp calibration error (rotation), per arm
    calib_trans: float = 0.0          # grasp calibration error (translation, m), per arm
    calib_mode: str = "fixed"         # "fixed": drawn once from `calib_seed`; "episode": redrawn every episode
    calib_seed: int | None = None     # seed of the fixed calibration error (None: use `seed`)
    obj_noise_pos: float = 0.005      # vision noise on the observed object pose
    obj_noise_rot_deg: float = 1.0
    goal_trans: float = 0.15          # max goal displacement (m)
    goal_rot_deg: float = 20.0        # max goal rotation
    q_noise: float = 0.3              # initial joint noise around home (rad)
    min_sigma_J: float = 0.05         # reject initial configurations closer than this to a singularity
    qdot_max: float = 1.0             # rad/s
    k_rot: float = 100.0              # grasp stiffness, N m / rad
    k_trans: float = 1.0e4            # grasp stiffness, N / m
    m_max: float = 2.0                # internal moment limit, N m
    f_max: float = 50.0               # internal force limit, N
    success_pos: float = 0.01         # m
    success_rot_deg: float = 3.0
    grasp_halfwidth: float = 0.2      # the arms hold the two ends of a bar of length 2 * halfwidth
    w_progress: float = 10.0
    w_internal: float = 0.05
    w_action: float = 0.001
    r_success: float = 10.0
    r_fail: float = 20.0         # must exceed the internal-force cost of a whole episode (no "suicide" incentive)
    seed: int = 0
    device: str = "cpu"


@dataclass
class EpisodeStats:
    success: list = field(default_factory=list)
    failed: list = field(default_factory=list)
    length: list = field(default_factory=list)
    peak_force: list = field(default_factory=list)
    peak_moment: list = field(default_factory=list)
    mean_force: list = field(default_factory=list)
    final_pos_err: list = field(default_factory=list)
    final_rot_err_deg: list = field(default_factory=list)

    def summary(self) -> dict:
        out = {"episodes": len(self.success)}
        for k, v in self.__dict__.items():
            if v:
                out[k] = float(np.mean(v))
        return out


def _rot_from_axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    V = torch.cat([axis / axis.norm(dim=-1, keepdim=True) * angle[..., None], torch.zeros_like(axis)], -1)
    return tl.exp_se3(V)[..., :3, :3]


class TwoArmTransport:
    n_agents = 2

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.dtype = torch.float64
        self.dev = torch.device(cfg.device)
        self.arms = [TorchArm(ur5(), self.dtype, self.dev), TorchArm(panda(), self.dtype, self.dev)]
        self.act_dims = [a.n for a in self.arms]
        self.gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        B = cfg.n_envs
        kw = dict(dtype=self.dtype, device=self.dev)
        # nominal grasps: the flange z axis points into the bar, at its two ends
        h = cfg.grasp_halfwidth
        RA = torch.tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], **kw)   # z -> +x
        RB = torch.tensor([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], **kw)  # z -> -x
        self.T_grasp_nom = torch.stack([tl.make_T(RA, torch.tensor([-h, 0, 0], **kw)),
                                        tl.make_T(RB, torch.tensor([h, 0, 0], **kw))])
        self.eps = torch.zeros(2, B, 6, **kw)  # calibration errors (body twists of the true grasp offset)
        if cfg.calib_mode == "fixed":
            g = self.gen
            if cfg.calib_seed is not None:
                self.gen = torch.Generator(device="cpu").manual_seed(cfg.calib_seed)
            self.eps[:] = self._sample_eps(1)
            self.gen = g
        self.q = [torch.zeros(B, a.n, **kw) for a in self.arms]
        self.T_base = torch.eye(4, **kw).repeat(2, B, 1, 1)
        self.T_goal = torch.eye(4, **kw).repeat(B, 1, 1)
        self.T_off = torch.eye(4, **kw).repeat(2, B, 1, 1)
        self.t = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.ep_peak_f = torch.zeros(B, **kw)
        self.ep_peak_m = torch.zeros(B, **kw)
        self.ep_sum_f = torch.zeros(B, **kw)
        self.stats = EpisodeStats()

    # ------------------------------------------------------------------ helpers
    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, dtype=self.dtype).to(self.dev)

    def _randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, dtype=self.dtype).to(self.dev)

    def _sample_eps(self, n: int) -> torch.Tensor:
        c = self.cfg
        w = self._randn(2, n, 3)
        w = w / w.norm(dim=-1, keepdim=True) * np.deg2rad(c.calib_rot_deg)
        v = self._randn(2, n, 3)
        v = v / v.norm(dim=-1, keepdim=True) * c.calib_trans
        return torch.cat([w, v], -1)

    @property
    def T_grasp_true(self) -> torch.Tensor:  # (2, B, 4, 4)
        return self.T_grasp_nom[:, None] @ tl.exp_se3(self.eps)

    def frame(self, i: int) -> torch.Tensor:
        """Pose of agent i's observation frame in the world."""
        if self.cfg.frames == "shared":
            return torch.eye(4, dtype=self.dtype, device=self.dev).expand(self.cfg.n_envs, 4, 4)
        if self.cfg.frames == "random":
            return self.T_base[i] @ self.T_off[i]
        if self.cfg.frames == "local":
            return self.T_base[i]
        raise ValueError(self.cfg.frames)

    # ------------------------------------------------------------------ physics
    def _physics(self):
        """Flange poses, Jacobians (world frame), object pose and internal wrench from the joint state."""
        ee, J, links = [], [], []
        for i, arm in enumerate(self.arms):
            T, Ji, Li = arm.kinematics(self.q[i], self.T_base[i])
            ee.append(T)
            J.append(Ji)
            links.append(Li)
        Gt = self.T_grasp_true
        O = [ee[i] @ tl.inv_T(Gt[i]) for i in range(2)]          # where each arm puts the object
        zeta = tl.log_se3(tl.inv_T(O[0]) @ O[1])                  # mismatch, object frame
        T_sO = O[0] @ tl.exp_se3(0.5 * zeta)
        K = torch.tensor([self.cfg.k_rot] * 3 + [self.cfg.k_trans] * 3, dtype=self.dtype, device=self.dev)
        W_int = 0.5 * K * zeta                                    # internal wrench (m, f), object frame
        return dict(ee=ee, J=J, links=links, O=O, T_sO=T_sO, zeta=zeta, W_int=W_int)

    def _errors(self, T_sO):
        dp = (self.T_goal[:, :3, 3] - T_sO[:, :3, 3]).norm(dim=-1)
        dr = tl.rot_angle(self.T_goal[:, :3, :3] @ T_sO[:, :3, :3].transpose(-1, -2))
        return dp, dr

    def _potential(self, T_sO):
        dp, dr = self._errors(T_sO)
        return dp / self.cfg.goal_trans + dr / np.deg2rad(self.cfg.goal_rot_deg)

    # -------------------------------------------------------------------- reset
    def _reset_idx(self, idx: torch.Tensor):
        c, n = self.cfg, len(idx)
        if n == 0:
            return
        kw = dict(dtype=self.dtype, device=self.dev)
        if c.calib_mode == "episode":
            self.eps[:, idx] = self._sample_eps(n)
        # joint configurations away from singularities
        for i, arm in enumerate(self.arms):
            q = torch.empty(n, arm.n, **kw)
            todo = torch.ones(n, dtype=torch.bool, device=self.dev)
            for _ in range(50):
                k = int(todo.sum())
                if k == 0:
                    break
                cand = arm.q_home + c.q_noise * (2 * self._rand(k, arm.n) - 1)
                cand = torch.maximum(torch.minimum(cand, arm.q_max), arm.q_min)
                eye = torch.eye(4, **kw).expand(k, 4, 4)
                _, J, _ = arm.kinematics(cand, eye)
                ok = torch.linalg.svdvals(J)[:, -1] > c.min_sigma_J
                tgt = todo.nonzero().squeeze(-1)
                q[tgt[ok]] = cand[ok]
                todo[tgt[ok]] = False
            if bool(todo.any()):
                q[todo] = arm.q_home
            self.q[i][idx] = q
        # object pose, goal, and base poses consistent with the true grasps (zero initial internal force)
        if c.obj_rot_deg >= 180.0:
            R_O = tl.random_rotation(n, self.gen, self.dtype).to(self.dev)
        else:
            R_O = _rot_from_axis_angle(self._randn(n, 3), np.deg2rad(c.obj_rot_deg) * self._rand(n))
        p_O = 0.3 * self._randn(n, 3)
        T_sO = tl.make_T(R_O, p_O)
        ang = np.deg2rad(c.goal_rot_deg) * (0.3 + 0.7 * self._rand(n))
        R_g = _rot_from_axis_angle(self._randn(n, 3), ang)
        dp = self._randn(n, 3)
        dp = dp / dp.norm(dim=-1, keepdim=True) * c.goal_trans * (0.3 + 0.7 * self._rand(n, 1))
        self.T_goal[idx] = tl.make_T(R_g @ R_O, p_O + dp)
        Gt = self.T_grasp_true[:, idx]
        for i, arm in enumerate(self.arms):
            eye = torch.eye(4, **kw).expand(n, 4, 4)
            T_be, _, _ = arm.kinematics(self.q[i][idx], eye)
            self.T_base[i, idx] = T_sO @ Gt[i] @ tl.inv_T(T_be)
        for i in range(2):
            Roff = tl.random_rotation(n, self.gen, self.dtype).to(self.dev)
            self.T_off[i, idx] = tl.make_T(Roff, c.frame_offset_trans * self._randn(n, 3))
        self.t[idx] = 0
        self.ep_peak_f[idx] = 0
        self.ep_peak_m[idx] = 0
        self.ep_sum_f[idx] = 0

    def reset(self):
        self.stats = EpisodeStats()
        self._reset_idx(torch.arange(self.cfg.n_envs, device=self.dev))
        ph = self._physics()
        self._phi = self._potential(ph["T_sO"])
        self._ph = ph
        return self.observe(ph)

    # ---------------------------------------------------------------- observe
    def observe(self, ph=None) -> dict:
        """Per-agent observations (in each agent's frame), the critic state, and the quantities the
        communication layer needs (`maps`): poses, Jacobians and link poses in the agent's frame."""
        c = self.cfg
        ph = ph or self._physics()
        B = c.n_envs
        R_noise = _rot_from_axis_angle(self._randn(2, B, 3), np.deg2rad(c.obj_noise_rot_deg) * self._randn(2, B).abs())
        p_noise = c.obj_noise_pos * self._randn(2, B, 3)
        scale = torch.tensor([1 / c.m_max] * 3 + [1 / c.f_max] * 3, dtype=self.dtype, device=self.dev)
        obs, info = [], []
        tfrac = (self.t.to(self.dtype) / c.horizon)[:, None]
        for i in range(2):
            Finv = tl.inv_T(self.frame(i))
            ee_F = Finv @ ph["ee"][i]
            T_vis = tl.make_T(R_noise[i] @ ph["T_sO"][:, :3, :3], ph["T_sO"][:, :3, 3] + p_noise[i])
            obj_vis_F = Finv @ T_vis
            obj_grasp_F = ee_F @ tl.inv_T(self.T_grasp_nom[i])  # proprioception + nominal grasp
            goal_F = Finv @ self.T_goal
            # wrench that the object exerts on flange i (true grasp, physical), expressed in the flange frame.
            # O_A = T_sO exp(-zeta/2): the spring pulls flange A along +zeta/2, flange B along -zeta/2.
            W_O = (1.0 if i == 0 else -1.0) * ph["W_int"]
            W_ee = (tl.Ad(self.T_grasp_true[i]).transpose(-1, -2) @ W_O.unsqueeze(-1)).squeeze(-1)
            o = torch.cat([self.q[i], tl.pose_features(ee_F), tl.pose_features(obj_vis_F),
                           tl.pose_features(goal_F), W_ee * scale, tfrac], -1)
            obs.append(o)
            info.append(dict(
                T_F_ee=ee_F, T_F_obj_vision=obj_vis_F, T_F_obj_grasp=obj_grasp_F, T_F_goal=goal_F,
                J_F=tl.Ad(Finv) @ ph["J"][i], links_F=Finv[:, None] @ ph["links"][i], wrench_ee=W_ee,
                T_ee_O_nominal=tl.inv_T(self.T_grasp_nom[i]).expand(B, 4, 4),
            ))
        state = torch.cat([self.q[0], self.q[1], tl.pose_features(ph["ee"][0]), tl.pose_features(ph["ee"][1]),
                           tl.pose_features(ph["T_sO"]), tl.pose_features(self.T_goal), ph["W_int"] * scale, tfrac], -1)
        return dict(obs=obs, state=state, maps=info)

    # -------------------------------------------------------------------- step
    def step(self, actions: list[torch.Tensor]):
        c = self.cfg
        qd_norm = torch.zeros(c.n_envs, dtype=self.dtype, device=self.dev)
        for i, arm in enumerate(self.arms):
            a = actions[i].to(self.dtype).clamp(-c.qdot_max, c.qdot_max)
            q_new = torch.maximum(torch.minimum(self.q[i] + c.dt * a, arm.q_max), arm.q_min)
            qd_norm += ((q_new - self.q[i]) / c.dt).pow(2).mean(-1)
            self.q[i] = q_new
        self.t += 1
        ph = self._physics()
        m = ph["W_int"][:, :3].norm(dim=-1)
        f = ph["W_int"][:, 3:].norm(dim=-1)
        self.ep_peak_f = torch.maximum(self.ep_peak_f, f)
        self.ep_peak_m = torch.maximum(self.ep_peak_m, m)
        self.ep_sum_f += f
        dp, dr = self._errors(ph["T_sO"])
        success = (dp < c.success_pos) & (dr < np.deg2rad(c.success_rot_deg))
        failed = (m > c.m_max) | (f > c.f_max)
        success = success & ~failed
        timeout = self.t >= c.horizon
        phi = self._potential(ph["T_sO"])
        reward = (c.w_progress * (self._phi - phi)
                  - c.w_internal * ((m / c.m_max) ** 2 + (f / c.f_max) ** 2)
                  - c.w_action * qd_norm
                  + c.r_success * success.to(self.dtype) - c.r_fail * failed.to(self.dtype))
        done = success | failed | timeout
        terminated = success | failed
        idx = done.nonzero().squeeze(-1)
        if len(idx):
            s = self.stats
            s.success += success[idx].tolist()
            s.failed += failed[idx].tolist()
            s.length += self.t[idx].tolist()
            s.peak_force += self.ep_peak_f[idx].tolist()
            s.peak_moment += self.ep_peak_m[idx].tolist()
            s.mean_force += (self.ep_sum_f[idx] / self.t[idx]).tolist()
            s.final_pos_err += dp[idx].tolist()
            s.final_rot_err_deg += torch.rad2deg(dr[idx]).tolist()
            self._reset_idx(idx)
            ph = self._physics()
            phi = torch.where(done, self._potential(ph["T_sO"]), phi)
        self._phi = phi
        self._ph = ph
        out = self.observe(ph)
        return out, reward, done, terminated, dict(success=success, failed=failed, force=f, moment=m)

    # ------------------------------------------------------- privileged access
    def true_state(self) -> dict:
        """Ground truth for oracles and diagnostics (never given to decentralized actors)."""
        ph = self._ph
        return dict(**ph, T_goal=self.T_goal, eps=self.eps, T_grasp_true=self.T_grasp_true,
                    T_grasp_nom=self.T_grasp_nom, T_base=self.T_base)
