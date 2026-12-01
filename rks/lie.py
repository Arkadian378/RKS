"""Rigid-body algebra in NumPy, Lynch & Park conventions.

Twist  V = (omega, v)  in R^6,   wrench W = (m, f) in R^6,   pairing <W, V> = m.omega + f.v.
T_ab = pose of frame {b} in frame {a};  V_a = Ad(T_ab) V_b;  Ad_T = [[R, 0], [[p]R, R]].
"""
from __future__ import annotations

import numpy as np


def skew(p: np.ndarray) -> np.ndarray:
    """[p] such that [p] x = p x x."""
    return np.array([[0.0, -p[2], p[1]], [p[2], 0.0, -p[0]], [-p[1], p[0], 0.0]])


def unskew(S: np.ndarray) -> np.ndarray:
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R, p = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ p)


def Ad(T: np.ndarray) -> np.ndarray:
    """Adjoint of T in SE(3), a 6x6 matrix acting on twists (omega, v)."""
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, 3:] = R
    A[3:, :3] = skew(p) @ R
    return A


def hat(V: np.ndarray) -> np.ndarray:
    """Twist (omega, v) -> 4x4 element of se(3)."""
    M = np.zeros((4, 4))
    M[:3, :3] = skew(V[:3])
    M[:3, 3] = V[3:]
    return M


def exp_so3(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w)
    W = skew(w)
    if th < 1e-9:
        return np.eye(3) + W + 0.5 * W @ W
    return np.eye(3) + np.sin(th) / th * W + (1 - np.cos(th)) / th**2 * W @ W


def log_so3(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-7:
        return unskew(R - R.T) / 2
    if np.pi - th < 1e-5:
        # near pi: use the diagonal
        k = int(np.argmax(np.diag(R)))
        col = R[:, k] + np.eye(3)[:, k]
        w = col / np.sqrt(2 * (1 + R[k, k]))
        return th * w
    return th / (2 * np.sin(th)) * unskew(R - R.T)


def _left_jacobian_so3(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w)
    W = skew(w)
    if th < 1e-9:
        return np.eye(3) + 0.5 * W + W @ W / 6
    return np.eye(3) + (1 - np.cos(th)) / th**2 * W + (th - np.sin(th)) / th**3 * W @ W


def exp_se3(V: np.ndarray) -> np.ndarray:
    """Matrix exponential exp([V]) for a twist V = (omega, v)."""
    w, v = V[:3], V[3:]
    return make_T(exp_so3(w), _left_jacobian_so3(w) @ v)


def log_se3(T: np.ndarray) -> np.ndarray:
    """Inverse of exp_se3: returns the twist V with exp([V]) = T."""
    w = log_so3(T[:3, :3])
    v = np.linalg.solve(_left_jacobian_so3(w), T[:3, 3])
    return np.concatenate([w, v])


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def random_pose(rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    return make_T(random_rotation(rng), scale * rng.normal(size=3))


def revolute_screw(axis: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Spatial twist of a unit-speed revolute joint with axis `axis` through `point`: (a, p x a)."""
    a = axis / np.linalg.norm(axis)
    return np.concatenate([a, np.cross(point, a)])
