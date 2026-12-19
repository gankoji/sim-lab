"""Fourier spectral primitives on a periodic domain [0, L)."""

import numpy as np


def fourier_grid(N: int, L: float = 2.0 * np.pi) -> tuple[np.ndarray, np.ndarray]:
    """Return uniform periodic grid x on [0, L) and angular wavenumbers k."""
    x = np.linspace(0.0, L, N, endpoint=False)
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=L / N)
    return x, k


def fourier_diff(u: np.ndarray, order: int = 1, L: float = 2.0 * np.pi) -> np.ndarray:
    """Compute the m-th periodic spectral derivative of real-valued array u via FFT."""
    N = len(u)
    _, k = fourier_grid(N, L=L)
    ik_m = (1j * k) ** order
    # Zero Nyquist mode for odd derivatives on even grids to keep real symmetry
    if order % 2 == 1 and N % 2 == 0:
        ik_m[N // 2] = 0.0
    u_hat = np.fft.fft(u)
    return np.fft.ifft(ik_m * u_hat).real


def dealias_23_mask(N: int) -> np.ndarray:
    """Boolean mask implementing Orszag's 2/3-rule dealiasing filter for FFT modes."""
    freqs = np.fft.fftfreq(N, d=1.0 / N)
    cutoff = N / 3.0
    return np.abs(freqs) < cutoff


def dealias_23(u_hat: np.ndarray) -> np.ndarray:
    """Apply 2/3-rule dealiasing filter to Fourier coefficients u_hat."""
    mask = dealias_23_mask(len(u_hat))
    return np.where(mask, u_hat, 0.0)
