"""Chebyshev spectral primitives: Lobatto grid, differentiation, quadrature, and Shen basis."""

import numpy as np


def cheb_lobatto(N: int) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev-Gauss-Lobatto differentiation matrix D and nodes x on [-1, 1].

    Nodes are ordered from +1 to -1: x_j = cos(pi * j / N), j = 0..N.
    """
    if N == 0:
        return np.array([[0.0]]), np.array([1.0])
    idx = np.arange(N + 1)
    x = np.cos(np.pi * idx / N)
    c = np.hstack([2.0, np.ones(N - 1), 2.0]) * ((-1.0) ** idx)
    dX = x[:, None] - x[None, :]
    D = (c[:, None] / c[None, :]) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    return D, x


def clenshaw_curtis_weights(N: int) -> np.ndarray:
    """Clenshaw-Curtis quadrature weights on the N+1 Chebyshev-Gauss-Lobatto nodes."""
    if N == 0:
        return np.array([2.0])
    theta = np.pi * np.arange(N + 1) / N
    w = np.zeros(N + 1, dtype=float)
    ii = np.arange(1, N)
    v = np.ones(N - 1, dtype=float)
    if N % 2 == 0:
        w[0] = 1.0 / (N**2 - 1)
        w[N] = w[0]
        for k in range(1, N // 2):
            v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k**2 - 1)
        v -= np.cos(N * theta[ii]) / (N**2 - 1)
    else:
        w[0] = 1.0 / (N**2)
        w[N] = w[0]
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k**2 - 1)
    w[ii] = 2.0 * v / N
    return w


def cheb_polys_and_derivs(
    x: np.ndarray,
    max_deg: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate T_k(x), T_k'(x), and T_k''(x) for k = 0..max_deg via exact recurrences.

    Returns (T, dT, d2T), each of shape (len(x), max_deg + 1).
    """
    x = np.asarray(x, dtype=float)
    n_pts = len(x)
    T = np.zeros((n_pts, max_deg + 1), dtype=float)
    dT = np.zeros((n_pts, max_deg + 1), dtype=float)
    d2T = np.zeros((n_pts, max_deg + 1), dtype=float)

    T[:, 0] = 1.0
    if max_deg >= 1:
        T[:, 1] = x
        dT[:, 1] = 1.0
    for k in range(1, max_deg):
        T[:, k + 1] = 2.0 * x * T[:, k] - T[:, k - 1]
        dT[:, k + 1] = 2.0 * x * dT[:, k] + 2.0 * T[:, k] - dT[:, k - 1]
        d2T[:, k + 1] = 2.0 * x * d2T[:, k] + 4.0 * dT[:, k] - d2T[:, k - 1]

    return T, dT, d2T


def shen_dirichlet_basis(
    x: np.ndarray,
    N: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chebyshev-Shen homogeneous Dirichlet basis phi_k(x) = T_k(x) - T_{k+2}(x).

    For polynomial degree N, produces M = N - 1 basis functions (k = 0..N-2)
    that identically satisfy phi_k(-1) = phi_k(+1) = 0.
    Returns (Phi, dPhi, d2Phi), each of shape (len(x), N - 1).
    """
    if N < 2:
        raise ValueError("N must be >= 2 for homogeneous Dirichlet basis.")
    T, dT, d2T = cheb_polys_and_derivs(x, N)
    Phi = T[:, : N - 1] - T[:, 2 : N + 1]
    dPhi = dT[:, : N - 1] - dT[:, 2 : N + 1]
    d2Phi = d2T[:, : N - 1] - d2T[:, 2 : N + 1]
    return Phi, dPhi, d2Phi
