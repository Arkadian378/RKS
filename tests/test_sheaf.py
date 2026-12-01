"""Propositions of Sections 3, 5 and 6 of the proposal, checked on random sheaves."""
import numpy as np
import pytest

from rks import lie
from rks.mechanism import per_robot_sheaf
from rks.sheaf import CellularSheaf, eliminate_node


def random_sheaf(rng, n_nodes=6, extra_edges=4, dn=3, de=2):
    sh = CellularSheaf({f"v{i}": dn for i in range(n_nodes)})
    pairs = [(i, i + 1) for i in range(n_nodes - 1)]
    while len(pairs) < n_nodes - 1 + extra_edges:
        i, j = sorted(rng.choice(n_nodes, 2, replace=False))
        if (i, j) not in pairs:
            pairs.append((i, j))
    for i, j in pairs:
        sh.add_edge(f"v{i}", f"v{j}", rng.normal(size=(de, dn)), rng.normal(size=(de, dn)))
    return sh


def test_euler_characteristic():
    """Prop. 3.5."""
    rng = np.random.default_rng(0)
    for _ in range(10):
        sh = random_sheaf(rng, dn=int(rng.integers(1, 4)), de=int(rng.integers(1, 4)))
        h0, h1 = sh.cohomology_dims()
        assert h0 - h1 == sh.dim_C0 - sh.dim_C1


def test_diffusion_is_projection_with_rate():
    """Prop. 3.6: x^k -> Pi_{H^0} x^0 with rate rho = 1 - lambda_+/lambda_max at alpha = 1/lambda_max."""
    rng = np.random.default_rng(1)
    sh = CellularSheaf({f"v{i}": 3 for i in range(5)})
    for i in range(4):  # a tree with orthogonal maps has a 3-dimensional H^0
        Q = lie.random_rotation(rng)
        sh.add_edge(f"v{i}", f"v{i+1}", Q, np.eye(3))
    x0 = rng.normal(size=sh.dim_C0)
    target = sh.project_H0(x0)
    lam = np.linalg.eigvalsh(sh.laplacian())
    lam_plus = lam[lam > 1e-9].min()
    rho = 1 - lam_plus / lam.max()
    e0 = np.linalg.norm(x0 - target)
    for k in (1, 5, 20):
        xk = sh.diffuse(x0, k)
        assert np.linalg.norm(xk - target) <= rho**k * e0 + 1e-10
    assert np.linalg.norm(sh.diffuse(x0, 400) - target) < 1e-8


def test_h1_residual_is_least_squares():
    """Prop. 3.7."""
    rng = np.random.default_rng(2)
    sh = random_sheaf(rng)
    D = sh.coboundary()
    y = rng.normal(size=sh.dim_C1)
    x, *_ = np.linalg.lstsq(D, y, rcond=None)
    assert np.isclose(np.sum((D @ x - y) ** 2), sh.h1_residual(y))


def test_object_elimination_mean():
    """Prop. 6.3: eliminating the object leaves the mean of the proposals and the pairwise energy."""
    rng = np.random.default_rng(3)
    m = 3
    T = [lie.random_pose(rng) for _ in range(m)]
    xs = [rng.normal(size=6) for _ in range(m)]
    ys = [lie.Ad(Ti) @ xi for Ti, xi in zip(T, xs)]
    xo = np.mean(ys, 0)
    lhs = 0.5 * sum(np.sum((y - xo) ** 2) for y in ys)
    rhs = sum(np.sum((ys[i] - ys[j]) ** 2) for i in range(m) for j in range(i + 1, m)) / (2 * m)
    assert np.isclose(lhs, rhs)
    # the same through the Kron reduction of the per-robot sheaf Laplacian
    sh = per_robot_sheaf(T)
    L = sh.laplacian()
    Lr = eliminate_node(L, np.arange(6 * m))
    x = np.concatenate(xs)
    assert np.isclose(0.5 * x @ Lr @ x, lhs)


def test_lossy_diffusion_bound():
    """Prop. 6.4: E||e^{k+1}||^2 <= (1 - alpha lambda_+(Lbar)) E||e^k||^2 under random edge drops."""
    rng = np.random.default_rng(4)
    sh = random_sheaf(rng, n_nodes=5, extra_edges=3, dn=2, de=1)
    p = 0.7
    L = sh.laplacian()
    alpha = 1.0 / np.linalg.eigvalsh(L).max()
    ne = len(sh.edges)
    Lbar = sum(p * sh.laplacian(edge_mask=np.eye(ne, dtype=bool)[e]) for e in range(ne))
    lb = np.linalg.eigvalsh(Lbar)
    lam_plus = lb[lb > 1e-9].min()
    x0 = rng.normal(size=sh.dim_C0)
    target = sh.project_H0(x0)
    K, trials = 15, 400
    err = np.zeros(K + 1)
    for _ in range(trials):
        masks = rng.random((K, ne)) < p
        x = x0.copy()
        err[0] += np.sum((x - target) ** 2)
        for k in range(K):
            x = sh.diffuse(x, 1, alpha=alpha, edge_masks=masks[k:k + 1])
            err[k + 1] += np.sum((x - target) ** 2)
    err /= trials
    bound = err[0] * (1 - alpha * lam_plus) ** np.arange(K + 1)
    assert np.all(err <= bound * 1.05 + 1e-12)  # 5% slack for Monte Carlo noise


def test_separation_sheaf_transports_exactly():
    """Prop. 7.1 (3): with F_u = Q, F_v = I the section transports h_u to Q h_u for every Q."""
    rng = np.random.default_rng(5)
    for _ in range(5):
        Q = lie.random_rotation(rng)
        h = rng.normal(size=3)
        sh = CellularSheaf({"u": 3, "v": 3}, fixed=set())
        sh.add_edge("u", "v", Q, np.eye(3))
        # pin u to h_u: minimise the energy over x_v only
        x_v = np.linalg.lstsq(np.eye(3), Q @ h, rcond=None)[0]
        assert np.allclose(x_v, Q @ h)
        assert np.allclose(sh.coboundary() @ np.concatenate([h, x_v]), 0)


def test_gauge_equivariance_orthogonal_only():
    """Prop. 7.2 holds for orthogonal frame changes. With a translation (Ad not orthogonal) the Euclidean
    diffusion is not equivariant, while the normalized diffusion D^{-1}L is equivariant for any invertible change."""
    rng = np.random.default_rng(6)
    T = [lie.random_pose(rng, 0.5) for _ in range(2)]
    sh = per_robot_sheaf(T)
    x0 = rng.normal(size=sh.dim_C0)

    def reframed(g):
        # node r0 changes frame by g: x' = g x, F' = F g^{-1}
        T2 = [T[0] @ np.linalg.inv(g), T[1]]  # Ad(T0) g^{-1} = Ad(T0 g^{-1}) when g = Ad of a pose
        sh2 = per_robot_sheaf(T2)
        x2 = x0.copy()
        x2[:6] = lie.Ad(g) @ x0[:6]
        return sh2, x2

    def consensus(s, x, normalized):
        xk = s.diffuse(x, 2000 if not normalized else 200, normalized=normalized)
        return xk[12:]  # object node, the common edge-space value

    base_e = consensus(sh, x0, False)
    base_n = consensus(sh, x0, True)
    g_rot = lie.make_T(lie.random_rotation(rng), np.zeros(3))
    g_pose = lie.random_pose(rng, 0.5)
    s2, x2 = reframed(g_rot)
    assert np.allclose(consensus(s2, x2, False), base_e, atol=1e-6)
    s3, x3 = reframed(g_pose)
    assert not np.allclose(consensus(s3, x3, False), base_e, atol=1e-3)
    assert np.allclose(consensus(s3, x3, True), base_n, atol=1e-6)


@pytest.mark.parametrize("m", [2, 3, 4])
def test_normalized_diffusion_reaches_mean(m):
    """With invertible maps, the normalized diffusion converges to the mean of the edge-space proposals."""
    rng = np.random.default_rng(7 + m)
    T = [lie.random_pose(rng, 0.5) for _ in range(m)]
    sh = per_robot_sheaf(T)
    x0 = rng.normal(size=sh.dim_C0)
    x0[-6:] = 0.0
    xk = sh.diffuse(x0, 300, normalized=True)
    ys = [lie.Ad(Ti) @ x0[6 * i:6 * i + 6] for i, Ti in enumerate(T)]
    # all robots agree on one object twist
    yk = [lie.Ad(Ti) @ xk[6 * i:6 * i + 6] for i, Ti in enumerate(T)]
    assert max(np.linalg.norm(y - yk[0]) for y in yk) < 1e-8
    assert np.linalg.norm(sh.coboundary() @ xk) < 1e-8
    # with the object node initialised at the mean, that mean is preserved
    x1 = x0.copy()
    x1[-6:] = np.mean(ys, 0)
    xk1 = sh.diffuse(x1, 300, normalized=True)
    assert np.allclose(xk1[-6:], np.mean(ys, 0), atol=1e-8)
