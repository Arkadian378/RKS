"""Cellular sheaves on graphs: coboundary, Laplacian, cohomology and diffusion (NumPy).

Conventions follow the proposal: for an oriented edge e = (u -> v),
    (delta x)_e = F_{v<e} x_v - F_{u<e} x_u,
H^0 = ker delta, H^1 = coker delta ~ ker delta^T, L = delta^T delta.
Nodes in `fixed` have their state pinned to zero (cohomology relative to them) and are
removed from the domain C^0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Edge:
    u: str
    v: str
    F_u: np.ndarray  # (d_e, d_u)
    F_v: np.ndarray  # (d_e, d_v)
    name: str = ""

    @property
    def dim(self) -> int:
        return self.F_u.shape[0]


@dataclass
class CellularSheaf:
    node_dims: dict[str, int]
    edges: list[Edge] = field(default_factory=list)
    fixed: set[str] = field(default_factory=set)

    # ------------------------------------------------------------------ layout
    def add_edge(self, u: str, v: str, F_u: np.ndarray, F_v: np.ndarray, name: str = "") -> None:
        F_u = np.atleast_2d(np.asarray(F_u, dtype=float))
        F_v = np.atleast_2d(np.asarray(F_v, dtype=float))
        assert F_u.shape[0] == F_v.shape[0], "both maps must land in the same edge stalk"
        assert F_u.shape[1] == self.node_dims[u] and F_v.shape[1] == self.node_dims[v]
        self.edges.append(Edge(u, v, F_u, F_v, name or f"{u}->{v}"))

    @property
    def free_nodes(self) -> list[str]:
        return [n for n in self.node_dims if n not in self.fixed]

    def node_slices(self) -> dict[str, slice]:
        out, k = {}, 0
        for n in self.free_nodes:
            out[n] = slice(k, k + self.node_dims[n])
            k += self.node_dims[n]
        return out

    def edge_slices(self) -> list[slice]:
        out, k = [], 0
        for e in self.edges:
            out.append(slice(k, k + e.dim))
            k += e.dim
        return out

    @property
    def dim_C0(self) -> int:
        return sum(self.node_dims[n] for n in self.free_nodes)

    @property
    def dim_C1(self) -> int:
        return sum(e.dim for e in self.edges)

    # ------------------------------------------------------------- operators
    def coboundary(self, edge_mask: np.ndarray | None = None) -> np.ndarray:
        """delta as a dense (dim C1, dim C0) matrix. Inactive edges (mask False) give zero rows."""
        ns, es = self.node_slices(), self.edge_slices()
        D = np.zeros((self.dim_C1, self.dim_C0))
        for i, (e, s) in enumerate(zip(self.edges, es)):
            if edge_mask is not None and not edge_mask[i]:
                continue
            if e.v in ns:
                D[s, ns[e.v]] += e.F_v
            if e.u in ns:
                D[s, ns[e.u]] -= e.F_u
        return D

    def laplacian(self, K: np.ndarray | None = None, edge_mask: np.ndarray | None = None) -> np.ndarray:
        """L = delta^T K delta (K = identity by default)."""
        D = self.coboundary(edge_mask)
        return D.T @ D if K is None else D.T @ K @ D

    def degree_blocks(self) -> np.ndarray:
        """Block diagonal of L: D_v = sum_{e incident to v} F_{v<e}^T F_{v<e}."""
        L = self.laplacian()
        Dg = np.zeros_like(L)
        for s in self.node_slices().values():
            Dg[s, s] = L[s, s]
        return Dg

    # ------------------------------------------------------------ cohomology
    @staticmethod
    def _rank(A: np.ndarray, rtol: float = 1e-9) -> int:
        if A.size == 0:
            return 0
        s = np.linalg.svd(A, compute_uv=False)
        return int(np.sum(s > rtol * max(1.0, s[0])))

    def cohomology_dims(self, rtol: float = 1e-9) -> tuple[int, int]:
        r = self._rank(self.coboundary(), rtol)
        return self.dim_C0 - r, self.dim_C1 - r

    def H0_basis(self, rtol: float = 1e-9) -> np.ndarray:
        """Orthonormal basis (columns) of ker delta."""
        D = self.coboundary()
        _, s, Vt = np.linalg.svd(D)
        r = int(np.sum(s > rtol * max(1.0, s[0] if s.size else 1.0)))
        return Vt[r:].T

    def H1_basis(self, rtol: float = 1e-9) -> np.ndarray:
        """Orthonormal basis of ker delta^T (harmonic representatives of H^1)."""
        D = self.coboundary()
        U, s, _ = np.linalg.svd(D)
        r = int(np.sum(s > rtol * max(1.0, s[0] if s.size else 1.0)))
        return U[:, r:]

    def project_H0(self, x: np.ndarray) -> np.ndarray:
        B = self.H0_basis()
        return B @ (B.T @ x)

    def h1_residual(self, y: np.ndarray) -> float:
        """min_x ||delta x - y||^2 = ||Pi_{ker delta^T} y||^2 (Prop. 3.7)."""
        B = self.H1_basis()
        return float(np.sum((B.T @ y) ** 2))

    # -------------------------------------------------------------- diffusion
    def diffuse(
        self,
        x0: np.ndarray,
        steps: int,
        alpha: float | None = None,
        normalized: bool = False,
        edge_masks: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run x <- x - alpha * L_k x (or the random-walk normalized D^{-1} L_k).

        normalized=False: Euclidean diffusion, converges to the orthogonal projection on H^0 (Prop. 3.6),
            alpha defaults to 1/lambda_max(L). Equivariant only under orthogonal changes of frame.
        normalized=True: diffusion with D^{-1} L, D the block diagonal of L. It converges to the projection
            on H^0 in the D-metric and commutes with ANY invertible change of frame per node (e.g. Ad_T with
            a translation). alpha defaults to 1/2 (spectrum of D^{-1} L lies in [0, 2]).
        edge_masks: optional (steps, n_edges) boolean array of edges received at each round.
        """
        x = np.array(x0, dtype=float)
        L_full = self.laplacian()
        if normalized:
            Dinv = np.linalg.pinv(self.degree_blocks())
            if alpha is None:
                alpha = 0.5
        elif alpha is None:
            alpha = 1.0 / np.linalg.eigvalsh(L_full).max()
        for k in range(steps):
            L = L_full if edge_masks is None else self.laplacian(edge_mask=edge_masks[k])
            step = L @ x
            if normalized:
                step = Dinv @ step
            x = x - alpha * step
        return x


def eliminate_node(L: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Kron reduction (Schur complement) of L onto the index set `keep`."""
    drop = np.setdiff1d(np.arange(L.shape[0]), keep)
    A = L[np.ix_(keep, keep)]
    B = L[np.ix_(keep, drop)]
    C = L[np.ix_(drop, drop)]
    return A - B @ np.linalg.pinv(C) @ B.T
