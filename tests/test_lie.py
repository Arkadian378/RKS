import numpy as np
import torch

from rks import lie
from rks import torch_lie as tl


def test_exp_log_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        V = rng.normal(size=6)
        V[:3] *= rng.uniform(1e-7, 3.0) / np.linalg.norm(V[:3])  # rotation angle below pi
        assert np.allclose(lie.log_se3(lie.exp_se3(V)), V, atol=1e-9)


def test_ad_homomorphism_and_power():
    """Lemma 3.3: Ad_{T1 T2} = Ad_{T1} Ad_{T2}; wrenches transform with Ad^{-T}; power is frame invariant."""
    rng = np.random.default_rng(1)
    T1, T2 = lie.random_pose(rng), lie.random_pose(rng)
    assert np.allclose(lie.Ad(T1 @ T2), lie.Ad(T1) @ lie.Ad(T2))
    V, W = rng.normal(size=6), rng.normal(size=6)
    Va = lie.Ad(T1) @ V
    Wa = np.linalg.inv(lie.Ad(T1)).T @ W
    assert np.isclose(Wa @ Va, W @ V)


def test_ad_of_exp_is_rigid():
    """Def. 8.1: Ad(T exp(xi)) is the adjoint of a rigid motion for every residual xi."""
    rng = np.random.default_rng(2)
    T, xi = lie.random_pose(rng), 0.1 * rng.normal(size=6)
    Tt = T @ lie.exp_se3(xi)
    R = Tt[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(lie.Ad(Tt), lie.Ad(T) @ lie.Ad(lie.exp_se3(xi)))


def test_ad_not_orthogonal_with_translation():
    rng = np.random.default_rng(3)
    T = lie.random_pose(rng)
    A = lie.Ad(T)
    assert np.linalg.norm(A.T @ A - np.eye(6)) > 0.1
    Tr = lie.make_T(lie.random_rotation(rng), np.zeros(3))
    assert np.allclose(lie.Ad(Tr).T @ lie.Ad(Tr), np.eye(6))


def test_torch_matches_numpy():
    rng = np.random.default_rng(4)
    Vs = rng.normal(size=(20, 6))
    Vs[:, :3] *= rng.uniform(1e-7, 3.0, size=(20, 1)) / np.linalg.norm(Vs[:, :3], axis=1, keepdims=True)
    Tn = np.stack([lie.exp_se3(v) for v in Vs])
    Tt = tl.exp_se3(torch.tensor(Vs))
    assert np.allclose(Tt.numpy(), Tn, atol=1e-10)
    assert np.allclose(tl.log_se3(Tt).numpy(), Vs, atol=1e-8)
    assert np.allclose(tl.Ad(Tt).numpy(), np.stack([lie.Ad(T) for T in Tn]))
    assert np.allclose(tl.inv_T(Tt).numpy(), np.stack([lie.inv_T(T) for T in Tn]))
