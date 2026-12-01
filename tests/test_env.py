"""Sanity checks of the quasi-static environment and of the analytical controllers."""
import numpy as np
import torch

from rks import torch_lie as tl
from rks.control.oracle import CentralizedOracle, DecentralizedExpert, rollout
from rks.envs.quasistatic import EnvConfig, TwoArmTransport


def make(**kw):
    return TwoArmTransport(EnvConfig(n_envs=kw.pop("n_envs", 64), **kw))


def test_reset_has_no_internal_force_even_with_calibration_error():
    env = make(calib_rot_deg=5.0, calib_trans=0.01)
    env.reset()
    W = env.true_state()["W_int"]
    assert W.abs().max() < 1e-8


def test_zero_action_keeps_everything_still():
    env = make()
    out = env.reset()
    T0 = env.true_state()["T_sO"].clone()
    out, r, done, term, info = env.step([torch.zeros(64, 6), torch.zeros(64, 7)])
    assert torch.allclose(env.true_state()["T_sO"], T0)
    assert info["force"].max() < 1e-8


def test_rigid_common_twist_creates_no_internal_force():
    """If both flanges follow the same spatial twist the closed chain moves rigidly (H^0): no internal force."""
    from rks.torch_robots import dls

    env = make(n_envs=32)
    env.reset()
    V = torch.zeros(32, 6, dtype=torch.float64)
    V[:, 0], V[:, 4] = 0.2, 0.05
    st = env.true_state()
    V = (tl.Ad(st["T_sO"]) @ V.unsqueeze(-1)).squeeze(-1)  # a twist given in the object frame, to world
    acts = [dls(st["J"][i], V, lam=1e-6) for i in range(2)]
    _, _, _, _, info = env.step(acts)
    # second-order effects only: (dt * |V|)^2 scale
    assert info["force"].max() < 0.5


def test_observations_are_frame_covariant():
    """'local' and 'shared' runs with the same seed produce the same physics, only the coordinates change."""
    a, b = make(frames="shared", seed=3), make(frames="local", seed=3)
    oa, ob = a.reset(), b.reset()
    for i in range(2):
        Ta = oa["maps"][i]["T_F_goal"]
        Tb = ob["maps"][i]["T_F_goal"]
        assert torch.allclose(b.T_base[i] @ Tb, Ta, atol=1e-10)
        assert not torch.allclose(Ta, Tb)


def test_random_frames_are_covariant_and_independent():
    a, b = make(frames="shared", seed=4), make(frames="random", seed=4)
    oa, ob = a.reset(), b.reset()
    F = [b.frame(i) for i in range(2)]
    for i in range(2):
        assert torch.allclose(F[i] @ ob["maps"][i]["T_F_goal"], oa["maps"][i]["T_F_goal"], atol=1e-10)
    # the relative pose of the two observation frames varies a lot across episodes (not fixed by the chain)
    rel = tl.inv_T(F[0]) @ F[1]
    assert tl.rot_angle(rel[:, :3, :3]).std() > 0.3


def test_centralized_oracle_solves_transport():
    env = make(n_envs=128)
    s = rollout(env, CentralizedOracle(env), 150)
    assert s["success"] > 0.98
    assert s["peak_force"] < 0.2 * env.cfg.f_max


def test_calibration_error_hurts_nominal_maps_only():
    """The phenomenon the learned residual is meant to fix: with a grasp calibration error, the sheaf with
    nominal maps builds up internal forces; with the true maps (a perfectly learned residual) it does not."""
    res = {}
    for maps in ("nominal", "true"):
        env = make(n_envs=128, calib_rot_deg=5.0, calib_trans=0.01, seed=1)
        res[maps] = rollout(env, DecentralizedExpert(env, comm="sheaf", map_source=maps), 150)
    assert res["true"]["success"] > 0.98
    assert res["nominal"]["peak_force"] > 3 * res["true"]["peak_force"]
    assert res["nominal"]["success"] < res["true"]["success"] - 0.05
