"""Unified residual and error metrics for spectral & weighted-residual benchmarks."""

from dataclasses import dataclass

import numpy as np


@dataclass
class SpectralResult:
    """Summary metrics for a single spectral solve."""

    method: str
    case: str
    N: int
    l2_err: float
    linf_err: float
    cond: float


def l2_error(
    u_num: np.ndarray,
    u_exact: np.ndarray,
    weights: np.ndarray | None = None,
    domain_length: float | None = None,
) -> float:
    """Compute continuous L2 error via quadrature weights (or uniform trapezoidal rule)."""
    err = np.asarray(u_num, dtype=float) - np.asarray(u_exact, dtype=float)
    if weights is not None:
        return float(np.sqrt(np.sum(weights * (err ** 2))))
    if domain_length is not None:
        return float(np.sqrt((domain_length / len(err)) * np.sum(err ** 2)))
    return float(np.sqrt(np.mean(err ** 2)))


def linf_error(u_num: np.ndarray, u_exact: np.ndarray) -> float:
    """Compute discrete L-infinity (max absolute) error."""
    return float(np.max(np.abs(np.asarray(u_num, dtype=float) - np.asarray(u_exact, dtype=float))))


def condition_number(A: np.ndarray) -> float:
    """Compute 2-norm condition number kappa(A) via SVD."""
    return float(np.linalg.cond(A))
