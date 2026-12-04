"""Capacitor energy model for intermittent computing.

Reference: Research Roadmap, Section 7.2.
All physical quantities use SI units.
"""

import math


class CapacitorModel:
    """Discrete-time capacitor model with voltage hysteresis."""

    def __init__(self, C, V_on, V_off, eta):
        if not all(math.isfinite(x) for x in (C, V_on, V_off, eta)):
            raise ValueError("Parameters must be finite")

        if C <= 0:
            raise ValueError("C must be positive")

        if not 0 <= V_off < V_on:
            raise ValueError("Require 0 <= V_off < V_on")

        if not 0 <= eta <= 1:
            raise ValueError("eta must be between 0 and 1")

        self.C = C
        self.V_on = V_on
        self.V_off = V_off
        self.eta = eta

        # Initially OFF at the lower voltage threshold.
        self.V = V_off
        self.is_on = False
        self.energy_J = 0.0

        self._on_energy = (
            0.5 * C * (V_on**2 - V_off**2)
        )

    def step(self, P_h, P_load, dt):
        """Advance one time step and return (V, is_on).

        P_h: harvested power in watts.
        P_load: requested active load power in watts.
        dt: time step in seconds.
        """
        if not all(math.isfinite(x) for x in (P_h, P_load, dt)):
            raise ValueError("Inputs must be finite")

        if P_h < 0 or P_load < 0 or dt <= 0:
            raise ValueError("Invalid power or time step")

        harvested = self.eta * P_h * dt
        available = self.energy_J + harvested

        # Active load is applied only while the device is ON.
        demand = P_load * dt if self.is_on else 0.0
        consumed = min(demand, available)

        self.energy_J = available - consumed

        self.V = math.sqrt(
            self.V_off**2
            + 2.0 * self.energy_J / self.C
        )

        # Hysteresis: update the power state at step boundaries.
        if self.is_on:
            if self.energy_J <= 0:
                self.is_on = False
        elif self.energy_J >= self._on_energy:
            self.is_on = True

        return self.V, self.is_on
