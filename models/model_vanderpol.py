import numpy as np


class VanDerPolModel:
    """Stiff Van der Pol oscillator: y'' - mu * (1 - y^2) * y' + y = 0."""

    name = "Van der Pol (Stiff)"

    def __init__(self, mu: float = 100.0):
        self.mu = mu
        self.y0 = np.array([2.0, 0.0])
        self.t_span = (0.0, 2.0 * mu)
        self.t_eval = np.linspace(self.t_span[0], self.t_span[1], 1000)

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        y1, y2 = y
        return np.array([y2, self.mu * (1.0 - y1**2) * y2 - y1])

    def jac(self, t: float, y: np.ndarray) -> np.ndarray:
        y1, y2 = y
        return np.array([
            [0.0, 1.0],
            [-2.0 * self.mu * y1 * y2 - 1.0, self.mu * (1.0 - y1**2)],
        ])

    def energy(self, y: np.ndarray) -> np.ndarray:
        # Not a conservative system; return None so the harness skips drift checks
        return None
