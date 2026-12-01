"""Reproduces Tables 1, 2 and 4 of the proposal (Sections 4, 5 and 9) and checks Prop. 5.4 (tolerance criterion)."""
import numpy as np
import pytest

from rks import lie
from rks.mechanism import Mechanism, serial_chain, two_arms_rigid_grasp
from rks.robots import panda, random_arm_screws, ur5

SEEDS = range(5)


def dims(sh):
    return sh.dim_C0 - sh.dim_C1, *sh.cohomology_dims()


# ---------------------------------------------------------------- Table 1
@pytest.mark.parametrize("seed", SEEDS)
def test_table1_open_chain(seed):
    rng = np.random.default_rng(seed)
    b, j = serial_chain(random_arm_screws(7, rng), "A")
    assert dims(Mechanism(["ground"] + b, {"ground"}, j).velocity_sheaf()) == (7, 7, 0)


def test_table1_four_bar_in_space():
    pts = [np.array(p, float) for p in ([0, 0, 0], [0.3, 0.4, 0], [1.1, 0.5, 0], [1.0, 0, 0])]
    m = Mechanism(["ground", "L1", "L2", "L3"], {"ground"})
    for k, (u, v) in enumerate([("ground", "L1"), ("L1", "L2"), ("L2", "L3"), ("L3", "ground")]):
        m.add_revolute(u, v, lie.revolute_screw(np.array([0, 0, 1.0]), pts[k]), f"j{k}")
    assert dims(m.velocity_sheaf()) == (-2, 1, 3)


@pytest.mark.parametrize("seed", SEEDS)
def test_table1_spatial_4R_loop(seed):
    rng = np.random.default_rng(seed)
    m = Mechanism(["ground", "L1", "L2", "L3"], {"ground"})
    for k, (u, v) in enumerate([("ground", "L1"), ("L1", "L2"), ("L2", "L3"), ("L3", "ground")]):
        m.add_revolute(u, v, lie.revolute_screw(rng.normal(size=3), rng.normal(size=3)), f"j{k}")
    assert dims(m.velocity_sheaf()) == (-2, 0, 2)


@pytest.mark.parametrize("seed", SEEDS)
def test_table1_two_arms(seed):
    rng = np.random.default_rng(seed)
    m = two_arms_rigid_grasp(random_arm_screws(6, rng), random_arm_screws(6, rng))
    assert dims(m.velocity_sheaf()) == (6, 6, 0)
    assert dims(m.locked_sheaf()) == (-6, 0, 6)


# ---------------------------------------------------------------- Table 2
# Each entry: (dim H^0(T), rank rho_O) with no fault, one brake, two brakes on the same arm.
# The proposal does not say which arm is braked in the 7 + 6 row: it matches braking the 7-joint arm.
TABLE2 = {
    (6, 6, "A"): [(6, 6), (5, 5), (4, 4)],
    (7, 7, "A"): [(8, 6), (7, 6), (6, 5)],
    (7, 6, "A"): [(7, 6), (6, 6), (5, 5)],
    (7, 6, "B"): [(7, 6), (6, 5), (5, 4)],  # braking the 6-joint arm instead (not in the proposal)
}


@pytest.mark.parametrize("key", list(TABLE2))
@pytest.mark.parametrize("seed", SEEDS)
def test_table2_faults(key, seed):
    na, nb, arm = key
    rng = np.random.default_rng(seed)
    m = two_arms_rigid_grasp(random_arm_screws(na, rng), random_arm_screws(nb, rng))
    got = []
    for brakes in ([], [f"{arm}q2"], [f"{arm}q2", f"{arm}q4"]):
        mm = m
        for b in brakes:
            mm = mm.brake(b)
        sh = mm.velocity_sheaf()
        got.append((sh.cohomology_dims()[0], mm.restriction_rank("O", sh)))
    assert got == TABLE2[key]


@pytest.mark.parametrize("seed", SEEDS)
def test_locked_sheaf_and_lost_actuator(seed):
    """Text after Table 2: H(T_A) = (0, 6); one lost actuator -> H^1(T_A) = 5; a single 6-joint arm with a
    lost actuator has dim H^0(T_A) = 1."""
    rng = np.random.default_rng(seed)
    m = two_arms_rigid_grasp(random_arm_screws(6, rng), random_arm_screws(6, rng))
    assert m.locked_sheaf().cohomology_dims() == (0, 6)
    assert m.lose_actuator("Aq3").locked_sheaf().cohomology_dims() == (0, 5)
    b, j = serial_chain(random_arm_screws(6, rng), "A")
    single = Mechanism(["ground"] + b, {"ground"}, j)
    assert single.lose_actuator("Aq3").locked_sheaf().cohomology_dims()[0] == 1


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("arm,joint", [("A", "Aq3"), ("B", "Bq3")])
def test_tolerance_criterion(seed, arm, joint):
    """Prop. 5.4: rho_O stays surjective after a brake on e iff g_e(ker rho_O) = g_e(H^0)."""
    rng = np.random.default_rng(seed)
    m = two_arms_rigid_grasp(random_arm_screws(7, rng), random_arm_screws(6, rng))
    sh = m.velocity_sheaf()
    H0 = sh.H0_basis()
    rows = H0[sh.node_slices()["O"]]
    _, s, Vt = np.linalg.svd(rows)
    r = int(np.sum(s > 1e-9))
    kerrho = H0 @ Vt[r:].T
    g_all = m.joint_velocity_map(joint, sh, H0)
    g_ker = m.joint_velocity_map(joint, sh, kerrho)
    criterion = np.linalg.matrix_rank(g_ker, 1e-9) == np.linalg.matrix_rank(g_all, 1e-9)
    mb = m.brake(joint)
    survives = mb.restriction_rank("O") == 6
    assert criterion == survives


# ---------------------------------------------------------------- Table 4
def ur5_closed_chain(q):
    arm = ur5()
    b, j = serial_chain(arm.screws(q), "A")
    m = Mechanism(["ground"] + b, {"ground"}, j)
    m.add_rigid(b[-1], "ground", "grasp")
    return m.velocity_sheaf()


def test_table4_ur5_wrist_singularity():
    """sigma_min(delta) decreases linearly in q5 and (dim H^0, dim H^1) jumps to (1, 1) at q5 = 0.
    The proposal does not state the other joint values; the absolute numbers depend on them. At the home
    configuration used here they are 16-21% below those of Table 4, with the same linear behaviour."""
    q = ur5().q_home.copy()
    sig = {}
    for q5 in [0.6, 0.3, 0.1, 0.03, 0.01, 0.0]:
        q[4] = q5
        sh = ur5_closed_chain(q)
        sig[q5] = np.linalg.svd(sh.coboundary(), compute_uv=False).min()
        assert sh.cohomology_dims() == ((1, 1) if q5 == 0.0 else (0, 0))
    # linear near zero: sigma(q5)/q5 roughly constant
    ratios = [sig[q5] / q5 for q5 in (0.1, 0.03, 0.01)]
    assert max(ratios) / min(ratios) < 1.05
    assert sig[0.0] < 1e-12


def test_kinematics_against_reference_poses():
    """Zero-configuration flange positions of the published DH models."""
    assert np.allclose(ur5().fk(np.zeros(6))[:3, 3], [-0.81725, -0.19145, 0.089159 - 0.09465], atol=1e-6)
    assert np.allclose(panda().fk(np.zeros(7))[:3, 3], [0.088, 0.0, 0.926], atol=1e-6)


@pytest.mark.parametrize("arm", [ur5(), panda()])
def test_space_jacobian_finite_differences(arm):
    rng = np.random.default_rng(0)
    q = arm.q_home + 0.3 * rng.normal(size=arm.n)
    dq = rng.normal(size=arm.n)
    h = 1e-7
    V = lie.log_se3(arm.fk(q + h * dq) @ lie.inv_T(arm.fk(q - h * dq))) / (2 * h)
    assert np.allclose(V, arm.jacobian_space(q) @ dq, atol=1e-5)
