"""Serial arm models (NumPy): forward kinematics, spatial joint screws, space Jacobian.

A chain is stored as a list of (pre_i, post_i) fixed transforms with
    T_{base,flange}(q) = prod_i pre_i Rz(q_i) post_i  @  T_flange.
Standard DH (UR5):   pre = I,                         post = Tz(d) Tx(a) Rx(alpha)
Modified DH (Panda): pre = Rx(alpha_{i-1}) Tx(a_{i-1}), post = Tz(d_i)

Parameters:
  UR5   - standard DH parameters published by Universal Robots.
  Panda - modified (Craig) DH parameters and joint limits from the Franka Emika documentation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lie import inv_T, make_T


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return make_T(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), np.zeros(3))


def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return make_T(np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]]), np.zeros(3))


def Tz(d):
    return make_T(np.eye(3), np.array([0, 0, d], float))


def Tx(a):
    return make_T(np.eye(3), np.array([a, 0, 0], float))


@dataclass
class Arm:
    name: str
    pre: list[np.ndarray]
    post: list[np.ndarray]
    T_flange: np.ndarray
    q_min: np.ndarray
    q_max: np.ndarray
    q_home: np.ndarray

    @property
    def n(self) -> int:
        return len(self.pre)

    def frames(self, q: np.ndarray, T_base: np.ndarray | None = None) -> tuple[list[np.ndarray], np.ndarray]:
        """Joint frames (pose of each joint's rotation frame) and the flange pose, in the base or world frame."""
        T = np.eye(4) if T_base is None else T_base.copy()
        joint_frames = []
        for pre, post, qi in zip(self.pre, self.post, q):
            T = T @ pre
            joint_frames.append(T.copy())
            T = T @ Rz(qi) @ post
        return joint_frames, T @ self.T_flange

    def fk(self, q: np.ndarray, T_base: np.ndarray | None = None) -> np.ndarray:
        return self.frames(q, T_base)[1]

    def screws(self, q: np.ndarray, T_base: np.ndarray | None = None) -> list[np.ndarray]:
        """Spatial screw of every joint at configuration q (columns of the space Jacobian)."""
        out = []
        for F in self.frames(q, T_base)[0]:
            a, p = F[:3, 2], F[:3, 3]
            out.append(np.concatenate([a, np.cross(p, a)]))
        return out

    def jacobian_space(self, q: np.ndarray, T_base: np.ndarray | None = None) -> np.ndarray:
        return np.stack(self.screws(q, T_base), axis=1)

    def body_link_poses(self, q: np.ndarray, T_base: np.ndarray | None = None) -> list[np.ndarray]:
        """Pose of each link (the frame right after joint i), used by the per-body graph."""
        T = np.eye(4) if T_base is None else T_base.copy()
        out = []
        for pre, post, qi in zip(self.pre, self.post, q):
            T = T @ pre @ Rz(qi) @ post
            out.append(T.copy())
        return out


def ur5() -> Arm:
    d = [0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823]
    a = [0.0, -0.425, -0.39225, 0.0, 0.0, 0.0]
    al = [np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0]
    pre = [np.eye(4) for _ in range(6)]
    post = [Tz(d[i]) @ Tx(a[i]) @ Rx(al[i]) for i in range(6)]
    lim = np.full(6, 2 * np.pi)
    return Arm("ur5", pre, post, np.eye(4), -lim, lim, np.array([0.0, -1.2, 1.6, -1.97, -1.57, 0.0]))


def panda() -> Arm:
    a = [0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088]
    d = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0]
    al = [0.0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2]
    pre = [Rx(al[i]) @ Tx(a[i]) for i in range(7)]
    post = [Tz(d[i]) for i in range(7)]
    q_min = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
    q_max = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
    return Arm("panda", pre, post, Tz(0.107), q_min, q_max,
               np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]))


def random_arm_screws(n: int, rng: np.random.Generator, scale: float = 0.5) -> list[np.ndarray]:
    """n revolute joints with random axes through random points ("random axes" in the proposal tables)."""
    from .lie import revolute_screw

    return [revolute_screw(rng.normal(size=3), scale * rng.normal(size=3)) for _ in range(n)]


def relative(T_a: np.ndarray, T_b: np.ndarray) -> np.ndarray:
    """T_ab = T_a^{-1} T_b (pose of {b} in {a}) from two world poses."""
    return inv_T(T_a) @ T_b
