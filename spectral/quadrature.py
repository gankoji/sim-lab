"""Nodal differentiation and quadrature primitives for pseudospectral OCPs.

The Chebyshev-Gauss-Lobatto (CGL) primitives are re-exported here through a
small, OCP-oriented API.  For time-domain optimal control it is often convenient
to order nodes chronologically from ``-1`` to ``+1``; pass ``ascending=True``
(or use :func:`cheb_ascending`) rather than reordering arrays by hand.
"""

from __future__ import annotations

import numpy as np

from .chebyshev import cheb_lobatto
from .chebyshev import clenshaw_curtis_weights as _clenshaw_curtis_weights


def cheb(N: int, ascending: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev-Gauss-Lobatto nodes and differentiation matrix on ``[-1, 1]``.

    The default ordering is descending, ``+1 -> -1``::

        x_j = cos(pi * j / N),  j = 0, ..., N

    so ``x[0] = +1`` and ``x[N] = -1``.  This matches the convention in
    :mod:`spectral.chebyshev` and the classic Trefethen ``cheb`` helper.

    Parameters
    ----------
    N:
        Polynomial degree.  The grid has ``N + 1`` nodes.
    ascending:
        If ``True``, return nodes ordered chronologically ``-1 -> +1`` and
        permute ``D`` accordingly.  Use this for time-domain optimal control
        transcriptions where node 0 should correspond to ``t0``.

    Returns
    -------
    D:
        ``(N + 1, N + 1)`` nodal differentiation matrix satisfying
        ``(D @ f)[i] ~= df/dx(x_i)``.
    x:
        ``(N + 1,)`` CGL nodes on ``[-1, 1]``.
    """
    if N < 0:
        raise ValueError("N must be non-negative.")
    D, x = cheb_lobatto(N)
    if ascending:
        # Reverse both rows and columns: D_new = P D P with x_new = P x.
        x = x[::-1].copy()
        D = D[::-1, ::-1].copy()
    return D, x


def cheb_ascending(N: int) -> tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper returning CGL nodes ordered ``-1 -> +1``."""
    return cheb(N, ascending=True)


def clenshaw_curtis_weights(N: int, ascending: bool = False) -> np.ndarray:
    """Clenshaw-Curtis quadrature weights for the CGL grid of degree ``N``.

    The weights satisfy ``sum_i w_i f(x_i) ~= integral_{-1}^{1} f(x) dx``.
    By default they match the descending node ordering ``+1 -> -1`` returned by
    ``cheb(N)``; pass ``ascending=True`` to match ``cheb(N, ascending=True)``.
    """
    if N < 0:
        raise ValueError("N must be non-negative.")
    w = _clenshaw_curtis_weights(N)
    if ascending:
        w = w[::-1].copy()
    return np.asarray(w, dtype=float)


def legendre_gauss_lobatto(N: int, ascending: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Legendre-Gauss-Lobatto (LGL) nodes and differentiation matrix.

    Placeholder for the future Chebyshev/Clenshaw-Curtis vs. Legendre/LGL
    comparison.  Planned implementation:

    * Nodes are the roots of ``(1 - x**2) * P_N'(x)`` (endpoints included),
      computed via Newton iteration from Chebyshev initial guesses.
    * The nodal differentiation matrix follows from the barycentric formula or
      the Legendre derivative relation
      ``D_ij = P_N(x_i) / (P_N(x_j) * (x_i - x_j))`` for ``i != j``, with
      diagonal entries chosen so row sums vanish.

    Parameters
    ----------
    N:
        Polynomial degree; returns ``N + 1`` nodes.
    ascending:
        If ``True``, order nodes chronologically ``-1 -> +1``.
    """
    raise NotImplementedError(
        "Legendre-Gauss-Lobatto nodes/differentiation matrix are planned for "
        "the quadrature comparison benchmark; use Chebyshev/CC for now."
    )


def lgl_weights(N: int, ascending: bool = False) -> np.ndarray:
    """Legendre-Gauss-Lobatto quadrature weights for degree ``N``.

    Placeholder for the future quadrature/costate-mapping comparison.  Planned
    formula for the LGL nodes ``x_i``::

        w_i = 2 / (N * (N + 1) * P_N(x_i)**2)

    which integrates polynomials up to degree ``2*N - 1`` exactly on ``[-1, 1]``.
    """
    raise NotImplementedError(
        "Legendre-Gauss-Lobatto quadrature weights are planned for the "
        "quadrature comparison benchmark; use Clenshaw-Curtis for now."
    )
