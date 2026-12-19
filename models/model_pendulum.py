import numpy as np


class PendulumModel:
    """Undamped simple pendulum: theta'' + (g / L) * sin(theta) = 0."""

    name = "Undamped Pendulum"

    def __init__(self, g: float = 9.81, L: float = 1.0, m: float = 1.0, theta0: float = 1.2):
        self.g = g
        self.L = L
        self.m = m
        self.y0 = np.array([theta0, 0.0])  # [theta, omega]
        self.t_span = (0.0, 60.0)
        self.t_eval = np.linspace(self.t_span[0], self.t_span[1], 1200)

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        theta, omega = y
        return np.array([omega, -(self.g / self.L) * np.sin(theta)])

    def jac(self, t: float, y: np.ndarray) -> np.ndarray:
        theta, _ = y
        return np.array([
            [0.0, 1.0],
            [-(self.g / self.L) * np.cos(theta), 0.0],
        ])

    def energy(self, y: np.ndarray) -> np.ndarray:
        # Total mechanical energy E = T + V; supports shape (2, N)
        theta, omega = y[0], y[1]
        kinetic = 0.5 * self.m * (self.L * omega) ** 2
        potential = self.m * self.g * self.L * (1.0 - np.cos(theta))
        return kinetic + potential
