"""Smoke tests of the communication layers, the policy and the MAPPO loop."""
import json
import os
import subprocess
import sys

import pytest
import torch

from rks import torch_lie as tl
from rks.envs.quasistatic import EnvConfig, TwoArmTransport
from rks.marl.comm import GraspMaps, SheafRobot, geometry
from rks.marl.mappo import TrainConfig, train
from rks.marl.policy import MultiAgentPolicy, PolicyConfig, morphology_descriptors

ROOT = os.path.join(os.path.dirname(__file__), "..")


def setup(frames="shared", **pk):
    env = TwoArmTransport(EnvConfig(n_envs=16, frames=frames, calib_rot_deg=5.0, calib_trans=0.01))
    out = env.reset()
    pol = MultiAgentPolicy(PolicyConfig(**pk), [o.shape[-1] for o in out["obs"]], env.act_dims,
                           out["state"].shape[-1], morph=morphology_descriptors(env))
    obs = [o.float() for o in out["obs"]]
    pol.build(obs, out["maps"])
    return env, out, pol, obs


CASES = [dict(comm=c) for c in ("none", "commnet", "gat", "mpnn", "sheaf", "sheaf_body")] + [
    dict(comm="sheaf", residual="mlp"), dict(comm="sheaf", maps="learned"), dict(comm="sheaf", maps="orthogonal"),
    dict(comm="sheaf", diffusion="euclid"), dict(comm="sheaf_body", learn_joints=True),
    dict(comm="sheaf_body", diffusion="euclid"), dict(comm="sheaf", actor="mlp"), dict(comm="sheaf", sharing="shared"),
    dict(comm="gat", sharing="shared")]


@pytest.mark.parametrize("pk", CASES, ids=lambda d: "-".join(f"{k}={v}" for k, v in d.items()))
def test_forward_backward_all_layers(pk):
    env, out, pol, obs = setup(**pk)
    drop = torch.rand(16, pol.cfg.rounds, 2) < 0.3
    means, cout = pol.forward_actor(obs, out["maps"], drop)
    assert [m.shape for m in means] == [(16, 6), (16, 7)]
    loss = sum(m.pow(2).mean() for m in means)
    loss.backward()
    grads = [p.grad for p in pol.comm.parameters() if p.requires_grad]
    assert all(torch.isfinite(g).all() for g in grads if g is not None)
    if pk["comm"] != "none":
        assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_policy_gradient_reaches_the_residual():
    """The gradient of the actor output flows through the diffusion into xi (Section 8.1, item 4)."""
    env, out, pol, obs = setup(comm="sheaf", residual="const")
    means, _ = pol.forward_actor(obs, out["maps"], None)
    sum(m.sum() for m in means).backward()
    assert pol.comm.maps.bias.grad is not None and pol.comm.maps.bias.grad.abs().sum() > 0


def test_sheaf_layer_consensus_is_exact_with_true_maps():
    """With the residual set to the true calibration error, one normalized round gives the same physical twist
    to both arms (in the world frame), whatever the agents' frames."""
    env = TwoArmTransport(EnvConfig(n_envs=8, frames="random", calib_rot_deg=5.0, calib_trans=0.01))
    out = env.reset()
    layer = SheafRobot(2, 4, rounds=1, residual="const")
    with torch.no_grad():
        layer.maps.bias.copy_(env.eps[:, 0].float())
    geo = [geometry(m) for m in out["maps"]]
    h = [torch.randn(8, 4) for _ in range(2)]
    res = layer(h, geo, None)
    V_world = [(tl.Ad(env.frame(i).float()) @ res["twist"][i].unsqueeze(-1)).squeeze(-1) for i in range(2)]
    assert torch.allclose(V_world[0], V_world[1], atol=1e-4)


def test_grasp_maps_zero_residual_is_prior():
    env = TwoArmTransport(EnvConfig(n_envs=4))
    out = env.reset()
    g = geometry(out["maps"][0])
    gm = GraspMaps(2, 4, residual="const")
    P, xi = gm(0, torch.zeros(4, 4), g)
    T_O_F = tl.inv_T(g["T_ee_O_nominal"]) @ tl.inv_T(g["T_F_ee"])
    assert torch.allclose(P, tl.Ad(T_O_F), atol=1e-5)


def test_short_training_runs(tmp_path):
    env_cfg = EnvConfig(n_envs=32, frames="random")
    tcfg = TrainConfig(total_steps=32 * 8 * 3, rollout=8, epochs=1, minibatches=2, eval_every=2, eval_envs=16,
                       out_dir=str(tmp_path / "run"), drop=0.2)
    final = train(env_cfg, PolicyConfig(comm="sheaf", rounds=2), tcfg)
    assert "success" in final
    for f in ("config.json", "progress.csv", "final_eval.json", "policy.pt"):
        assert (tmp_path / "run" / f).exists()


def test_cli_and_sweep_and_analyze(tmp_path):
    root = tmp_path / "runs"
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--comm", "mpnn", "--frames", "random",
           "--envs", "16", "--steps", "256", "--rollout", "8", "--epochs", "1", "--eval-envs", "8",
           "--out", str(root / "toy" / "cfgA" / "s0")]
    subprocess.run(cmd, check=True, capture_output=True)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "sweep.py"), "--plan", "screen", "--dry-run",
                        "--seeds", "1"], check=True, capture_output=True, text=True)
    assert r.stdout.count("train.py") == 16
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "analyze.py"), str(root / "toy")],
                       check=True, capture_output=True, text=True)
    assert "cfgA" in r.stdout
    assert json.load(open(root / "toy" / "cfgA" / "s0" / "final_eval.json"))["episodes"] >= 0
