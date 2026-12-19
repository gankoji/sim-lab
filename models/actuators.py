"""Instantaneous fully-actuated 6-DOF actuator model.

Maps commanded body-frame force and torque (F_cmd, tau_cmd) to achieved
body-frame wrench (F_B, tau_B), with optional symmetric magnitude saturation.
"""

import numpy as np


class FullyActuatedInstantaneous:
    """Instantaneous 3-axis body force + 3-axis body torque actuators (ZOH)."""

    def __init__(
        self,
        max_force: float | np.ndarray | None = None,
        max_torque: float | np.ndarray | None = None,
    ):
        self.max_force = None if max_force is None else np.asarray(max_force, dtype=float)
        self.max_torque = None if max_torque is None else np.asarray(max_torque, dtype=float)

    def apply(
        self,
        force_cmd_body: np.ndarray,
        torque_cmd_body: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return achieved (force_body, torque_body) after optional saturation."""
        force = np.asarray(force_cmd_body, dtype=float).copy()
        torque = np.asarray(torque_cmd_body, dtype=float).copy()

        if self.max_force is not None:
            force = np.clip(force, -self.max_force, self.max_force)
        if self.max_torque is not None:
            torque = np.clip(torque, -self.max_torque, self.max_torque)

        return force, torque
