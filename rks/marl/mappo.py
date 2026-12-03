"""MAPPO with a communication layer inside the actors (CTDE).

The policy gradient flows through the communication layer (sheaf diffusion included) into the maps; the residual xi
is penalized with lambda_xi * ||xi||^2 (Section 8.2). Messages lost in a round are sampled during the rollout,
stored, and replayed in the update so that the log-probabilities are consistent.
"""
from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from ..envs.quasistatic import EnvConfig, TwoArmTransport
from .policy import MultiAgentPolicy, PolicyConfig, morphology_descriptors


@dataclass
class TrainConfig:
    total_steps: int = 20_000_000     # environment steps (n_envs x rollout x iterations)
    rollout: int = 32
    epochs: int = 4
    minibatches: int = 4
    lr: float = 3e-4
    lr_comm: float = 1e-4             # separate learning rate for the communication layer (Risks section)
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    lambda_xi: float = 1e-2           # penalty on the residual
    freeze_xi_iters: int = 0          # keep the residual fixed (at zero) for the first iterations (Risks section)
    lambda_energy: float = 0.0        # consistency energy E(x~) (D5); keep small, the zero section has zero energy
    drop: float = 0.0                 # message loss probability per round during training
    eval_every: int = 10              # iterations
    eval_envs: int = 256
    eval_drop: float = 0.0
    seed: int = 0
    threads: int = 0                  # torch threads (0 = all cores)
    out_dir: str = "runs/debug"
    device: str = "cpu"


def nn_empty():
    return torch.nn.Module()


def _to(xs, dev):
    return [x.to(dev, torch.float32) for x in xs]


def _geo(maps, dev):
    keys = ("T_F_ee", "J_F", "links_F", "T_F_obj_grasp", "T_ee_O_nominal")
    return [{k: m[k].to(dev, torch.float32) for k in keys} for m in maps]


def _stack_geo(seq):
    """List over time of list over agents of dicts -> list over agents of dicts of (T*B, ...)."""
    N = len(seq[0])
    return [{k: torch.cat([s[i][k] for s in seq], 0) for k in seq[0][i]} for i in range(N)]


def _index_geo(geo, idx):
    return [{k: v[idx] for k, v in g.items()} for g in geo]


def xi_recovery(policy, env, out_geo) -> dict:
    """Error between the learned residual and the true calibration error eps_i (ideal xi_i = eps_i)."""
    comm = policy.comm
    if not hasattr(comm, "maps") or comm.maps.maps != "prior" or comm.maps.residual == "none":
        return {}
    with torch.no_grad():
        res = {}
        h = policy._encode(out_geo["obs"])
        for i in range(policy.N):
            xi = comm.maps.xi(i, h[i]).mean(0).double()
            eps = env.eps[i].mean(0).to(xi.device)
            res[f"xi_rot_err_deg_{i}"] = float(torch.rad2deg((xi[:3] - eps[:3]).norm()))
            res[f"xi_trans_err_mm_{i}"] = float(1000 * (xi[3:] - eps[3:]).norm())
            res[f"eps_rot_deg_{i}"] = float(torch.rad2deg(eps[:3].norm()))
        return res


@torch.no_grad()
def evaluate(policy, env_cfg: EnvConfig, tcfg: TrainConfig, n_steps=None) -> dict:
    ev = TwoArmTransport(EnvConfig(**{**asdict(env_cfg), "n_envs": tcfg.eval_envs, "seed": env_cfg.seed + 10_000,
                                      "calib_seed": env_cfg.calib_seed if env_cfg.calib_seed is not None
                                      else env_cfg.seed}))
    out = ev.reset()
    dev = torch.device(tcfg.device)
    K = policy.cfg.rounds
    for _ in range(n_steps or 2 * env_cfg.horizon):
        drop = (torch.rand(tcfg.eval_envs, K, policy.N) < tcfg.eval_drop).to(dev)
        acts, _, _ = policy.act(_to(out["obs"], dev), _geo(out["maps"], dev), drop, deterministic=True)
        out, *_ = ev.step([a.to(ev.dev, torch.float64) for a in acts])
    s = ev.stats.summary()
    s.update(xi_recovery(policy, ev, {"obs": _to(out["obs"], dev)}))
    return s


def train(env_cfg: EnvConfig, pol_cfg: PolicyConfig, tcfg: TrainConfig) -> dict:
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    if tcfg.threads:
        torch.set_num_threads(tcfg.threads)
    dev = torch.device(tcfg.device)
    env = TwoArmTransport(env_cfg)
    out = env.reset()
    N, B, T, K = env.n_agents, env_cfg.n_envs, tcfg.rollout, pol_cfg.rounds
    obs_dims = [o.shape[-1] for o in out["obs"]]
    policy = MultiAgentPolicy(pol_cfg, obs_dims, env.act_dims, out["state"].shape[-1],
                              morph=morphology_descriptors(env)).to(dev)
    policy.build(_to(out["obs"], dev), _geo(out["maps"], dev))
    opt = torch.optim.Adam([{"params": policy.other_parameters(), "lr": tcfg.lr},
                            {"params": policy.comm_parameters(), "lr": tcfg.lr_comm}], eps=1e-5)
    os.makedirs(tcfg.out_dir, exist_ok=True)
    with open(os.path.join(tcfg.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(env=asdict(env_cfg), policy=asdict(pol_cfg), train=asdict(tcfg)), f, indent=2)
    log_path = os.path.join(tcfg.out_dir, "progress.csv")
    writer, logf = None, open(log_path, "w", newline="", encoding="utf-8")
    n_iters = max(1, tcfg.total_steps // (B * T))
    steps, t0 = 0, time.time()
    last_eval = {}
    for it in range(1, n_iters + 1):
        env.stats = type(env.stats)()
        buf = dict(obs=[], geo=[], state=[], act=[], logp=[], val=[], rew=[], done=[], drop=[])
        for _ in range(T):
            obs = _to(out["obs"], dev)
            geo = _geo(out["maps"], dev)
            state = out["state"].to(dev, torch.float32)
            drop = (torch.rand(B, K, N) < tcfg.drop).to(dev)
            acts, logp, _ = policy.act(obs, geo, drop)
            with torch.no_grad():
                v = policy.value(state)
            out, r, done, term, info = env.step([a.to(env.dev, torch.float64) for a in acts])
            for k, x in (("obs", obs), ("geo", geo), ("state", state), ("act", acts), ("logp", logp), ("val", v),
                         ("rew", r.to(dev, torch.float32)), ("done", done.to(dev, torch.float32)), ("drop", drop)):
                buf[k].append(x)
        steps += B * T
        with torch.no_grad():
            last_v = policy.value(out["state"].to(dev, torch.float32))
        # GAE (timeouts are treated as terminal; the time fraction is part of the observation)
        rew, done, val = torch.stack(buf["rew"]), torch.stack(buf["done"]), torch.stack(buf["val"])
        adv = torch.zeros_like(rew)
        gae = torch.zeros(B, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else val[t + 1]
            delta = rew[t] + tcfg.gamma * nv * (1 - done[t]) - val[t]
            gae = delta + tcfg.gamma * tcfg.gae_lambda * (1 - done[t]) * gae
            adv[t] = gae
        ret = adv + val
        # flatten
        obs_f = [torch.cat([o[i] for o in buf["obs"]], 0) for i in range(N)]
        act_f = [torch.cat([a[i] for a in buf["act"]], 0) for i in range(N)]
        geo_f = _stack_geo(buf["geo"])
        state_f = torch.cat(buf["state"], 0)
        logp_f = torch.cat(buf["logp"], 0)
        drop_f = torch.cat(buf["drop"], 0)
        adv_f, ret_f = adv.reshape(-1), ret.reshape(-1)
        M = B * T
        mb = M // tcfg.minibatches
        stats = dict(pg=0.0, vf=0.0, ent=0.0, xi=0.0, energy=0.0, clipfrac=0.0, kl=0.0)
        nup = 0
        for _ in range(tcfg.epochs):
            perm = torch.randperm(M, device=dev)
            for s in range(0, M, mb):
                idx = perm[s:s + mb]
                a_adv = adv_f[idx]
                a_adv = (a_adv - a_adv.mean()) / (a_adv.std() + 1e-8)
                means, cout = policy.forward_actor([o[idx] for o in obs_f], _index_geo(geo_f, idx), drop_f[idx])
                ds = policy.dist(means)
                pg = 0.0
                ent = 0.0
                for i in range(N):
                    lp = ds[i].log_prob(act_f[i][idx]).sum(-1)
                    ratio = torch.exp(lp - logp_f[idx, i])
                    pg = pg - torch.min(ratio * a_adv, ratio.clamp(1 - tcfg.clip, 1 + tcfg.clip) * a_adv).mean()
                    ent = ent + ds[i].entropy().sum(-1).mean()
                    with torch.no_grad():
                        stats["clipfrac"] += float(((ratio - 1).abs() > tcfg.clip).float().mean()) / N
                        stats["kl"] += float((logp_f[idx, i] - lp).mean()) / N
                v = policy.value(state_f[idx])
                vf = 0.5 * ((v - ret_f[idx]) ** 2).mean()
                xi_pen = sum((x ** 2).sum(-1).mean() for x in cout["xi"]) if cout["xi"] else torch.zeros((), device=dev)
                energy = cout["energy"].mean() if "energy" in cout else torch.zeros((), device=dev)
                loss = (pg + tcfg.vf_coef * vf - tcfg.ent_coef * ent + tcfg.lambda_xi * xi_pen
                        + tcfg.lambda_energy * energy)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), tcfg.max_grad_norm)
                if it <= tcfg.freeze_xi_iters and hasattr(policy.comm, "maps"):
                    for p in (policy.comm.maps.bias, *getattr(policy.comm.maps, "net", nn_empty()).parameters()):
                        p.grad = None
                opt.step()
                nup += 1
                for k, x in (("pg", pg), ("vf", vf), ("ent", ent), ("xi", xi_pen), ("energy", energy)):
                    stats[k] += float(x.detach()) if torch.is_tensor(x) else float(x)
        # update the observation statistics AFTER the PPO epochs, so that the update uses the same normalization
        # as the rollout that produced the stored log-probabilities (otherwise the first ratios are off)
        for i in range(N):
            policy.obs_norm[i].update(obs_f[i])
        policy.state_norm.update(state_f)
        row = dict(iter=it, env_steps=steps, time_s=round(time.time() - t0, 1),
                   reward=float(rew.mean()), **{k: v / nup for k, v in stats.items()})
        row.update({f"train_{k}": v for k, v in env.stats.summary().items()})
        if it % tcfg.eval_every == 0 or it == n_iters:
            last_eval = evaluate(policy, env_cfg, tcfg)
        row.update({f"eval_{k}": v for k, v in last_eval.items()})
        if writer is None:
            fields = list(row.keys())
            # make room for keys that only appear later (eval, xi)
            extra = [f"eval_{k}" for k in ("episodes", "success", "failed", "length", "peak_force", "peak_moment",
                                           "mean_force", "final_pos_err", "final_rot_err_deg")]
            extra += [f"eval_{p}_{i}" for p in ("xi_rot_err_deg", "xi_trans_err_mm", "eps_rot_deg")
                      for i in range(N)]
            fields += [k for k in extra if k not in fields]
            writer = csv.DictWriter(logf, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
        writer.writerow(row)
        logf.flush()
        if it % tcfg.eval_every == 0 or it == 1 or it == n_iters:
            msg = (f"it {it}/{n_iters} steps {steps} t {row['time_s']}s rew {row['reward']:.3f} "
                   f"train_succ {row.get('train_success', float('nan')):.3f} "
                   f"eval_succ {last_eval.get('success', float('nan')):.3f} "
                   f"eval_peakF {last_eval.get('peak_force', float('nan')):.1f}")
            if "xi_rot_err_deg_0" in last_eval:
                msg += (f" xi_err {last_eval['xi_rot_err_deg_0']:.2f}/{last_eval['xi_rot_err_deg_1']:.2f} deg "
                        f"{last_eval['xi_trans_err_mm_0']:.1f}/{last_eval['xi_trans_err_mm_1']:.1f} mm")
            print(msg, flush=True)
    logf.close()
    final = evaluate(policy, env_cfg, tcfg, n_steps=4 * env_cfg.horizon)
    with open(os.path.join(tcfg.out_dir, "final_eval.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)
    torch.save(policy.state_dict(), os.path.join(tcfg.out_dir, "policy.pt"))
    return final
