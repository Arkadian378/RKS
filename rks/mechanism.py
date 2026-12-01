"""Mechanisms and their velocity sheaves (Sections 4 and 5 of the proposal).

A mechanism is a graph of rigid bodies (nodes) and joints (edges). Twists are expressed in the spatial frame.
For a joint e = (u -> v) with allowed relative twists S_e (6 x f_e), the velocity sheaf has edge stalk
R^{c_e}, c_e = 6 - f_e, and (delta V)_e = W_e^T (V_v - V_u) with W_e an orthonormal basis of S_e^perp.

Two granularities (choice D1):
  * per-body:  `Mechanism.velocity_sheaf()`  (one node per rigid body, joints and grasps as edges)
  * per-robot: `per_robot_sheaf()`           (one node per robot end effector, grasp edges to the object)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lie import Ad
from .sheaf import CellularSheaf


def reciprocal_basis(S: np.ndarray) -> np.ndarray:
    """Orthonormal basis (columns) of {W : W^T s = 0 for all columns s of S}. S may have zero columns."""
    if S.size == 0 or S.shape[1] == 0:
        return np.eye(6)
    U, s, _ = np.linalg.svd(S, full_matrices=True)
    r = int(np.sum(s > 1e-10 * max(1.0, s[0])))
    return U[:, r:]


@dataclass
class Joint:
    u: str
    v: str
    S: np.ndarray  # (6, f) allowed relative twists, spatial frame; shape (6, 0) for a rigid joint
    actuated: bool = False
    name: str = ""

    @property
    def f(self) -> int:
        return self.S.shape[1]


@dataclass
class Mechanism:
    bodies: list[str]
    fixed: set[str]
    joints: list[Joint] = field(default_factory=list)

    def joint(self, name: str) -> Joint:
        return next(j for j in self.joints if j.name == name)

    def add_revolute(self, u: str, v: str, screw: np.ndarray, name: str, actuated: bool = True) -> None:
        self.joints.append(Joint(u, v, np.asarray(screw, float).reshape(6, 1), actuated, name))

    def add_rigid(self, u: str, v: str, name: str) -> None:
        self.joints.append(Joint(u, v, np.zeros((6, 0)), False, name))

    # ------------------------------------------------------------------ sheaves
    def velocity_sheaf(self, locked: set[str] | None = None) -> CellularSheaf:
        """Velocity sheaf T. Joints whose name is in `locked` are treated as rigid (W_e = I_6)."""
        locked = locked or set()
        sh = CellularSheaf({b: 6 for b in self.bodies}, fixed=set(self.fixed))
        for j in self.joints:
            W = np.eye(6) if j.name in locked else reciprocal_basis(j.S)
            sh.add_edge(j.u, j.v, W.T, W.T, j.name)
        return sh

    def locked_sheaf(self) -> CellularSheaf:
        """Locked sheaf T_A: every actuated joint held still by its actuator."""
        return self.velocity_sheaf(locked={j.name for j in self.joints if j.actuated})

    # -------------------------------------------------------------- faults
    def brake(self, name: str) -> "Mechanism":
        """A brake removes the freedom of the joint (S_e = {0}) in both T and T_A."""
        js = [Joint(j.u, j.v, np.zeros((6, 0)) if j.name == name else j.S, j.actuated and j.name != name, j.name)
              for j in self.joints]
        return Mechanism(list(self.bodies), set(self.fixed), js)

    def lose_actuator(self, name: str) -> "Mechanism":
        js = [Joint(j.u, j.v, j.S, j.actuated and j.name != name, j.name) for j in self.joints]
        return Mechanism(list(self.bodies), set(self.fixed), js)

    # --------------------------------------------------------- object analysis
    def restriction_rank(self, obj: str, sheaf: CellularSheaf | None = None) -> int:
        """rank of rho_O : H^0(T) -> se(3) (restriction of global sections to the object stalk)."""
        sh = sheaf or self.velocity_sheaf()
        B = sh.H0_basis()
        if B.shape[1] == 0:
            return 0
        rows = B[sh.node_slices()[obj]]
        return CellularSheaf._rank(rows)

    def joint_velocity_map(self, name: str, sheaf: CellularSheaf, basis: np.ndarray) -> np.ndarray:
        """g_e applied to the columns of `basis` (elements of C^0): coordinates of V_v - V_u along S_e."""
        j = self.joint(name)
        ns = sheaf.node_slices()

        def V(node):
            return basis[ns[node]] if node in ns else np.zeros((6, basis.shape[1]))

        rel = V(j.v) - V(j.u)
        return np.linalg.pinv(j.S) @ rel


# --------------------------------------------------------------------- builders
def serial_chain(screws: list[np.ndarray], prefix: str, base: str = "ground") -> tuple[list[str], list[Joint]]:
    """Bodies and revolute joints of a serial arm from `base` with the given spatial screws."""
    bodies, joints, prev = [], [], base
    for i, s in enumerate(screws, start=1):
        b = f"{prefix}{i}"
        bodies.append(b)
        joints.append(Joint(prev, b, np.asarray(s, float).reshape(6, 1), True, f"{prefix}q{i}"))
        prev = b
    return bodies, joints


def two_arms_rigid_grasp(screws_a: list[np.ndarray], screws_b: list[np.ndarray]) -> Mechanism:
    """Ground - arm A - object - arm B - ground, with rigid grasps (one closed loop)."""
    ba, ja = serial_chain(screws_a, "A")
    bb, jb = serial_chain(screws_b, "B")
    m = Mechanism(["ground"] + ba + bb + ["O"], {"ground"}, ja + jb)
    m.add_rigid(ba[-1], "O", "graspA")
    m.add_rigid(bb[-1], "O", "graspB")
    return m


def per_robot_sheaf(T_O_frames: list[np.ndarray], names: list[str] | None = None) -> CellularSheaf:
    """D1 minimal version: one node per robot (stalk se(3), a proposal of the object twist expressed in the
    robot's own frame {i}) and the object node O; edge i -- O with maps Ad(T_{O,i}) and I."""
    names = names or [f"r{i}" for i in range(len(T_O_frames))]
    sh = CellularSheaf({**{n: 6 for n in names}, "O": 6})
    for n, T in zip(names, T_O_frames):
        sh.add_edge(n, "O", Ad(T), np.eye(6), f"grasp_{n}")
    return sh
