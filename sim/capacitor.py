"""Capacitor energy model for intermittent computing.

Reference: Research Roadmap, Section 7.2.
All physical quantities use SI units.
"""

import math


class CapacitorModel:
    """Discrete-time capacitor model with voltage hysteresis.

    Assumptions:
    - Ideal capacitor with no leakage or self-discharge.
    - Constant harvesting efficiency eta.
    - Usable energy is measured relative to V_off.
    - The load is curtailed when usable energy is exhausted,
      so discharge stops exactly at V_off.
    - Power state changes occur at step boundaries.
    - Net stored energy is bounded by V_max.
    - Excess energy after serving the load is discarded.

    V_max defaults to V_on when not explicitly supplied.
    """

    def __init__(self, C, V_on, V_off, eta, *, V_max=None):
        if V_max is None:
            V_max = V_on

        if not all(
            math.isfinite(x)
            for x in (C, V_on, V_off, eta, V_max)
        ):
            raise ValueError("Parameters must be finite")

        if C <= 0:
            raise ValueError("C must be positive")

        if not 0 <= V_off < V_on <= V_max:
            raise ValueError(
                "Require 0 <= V_off < V_on <= V_max"
            )

        if not 0 <= eta <= 1:
            raise ValueError("eta must be between 0 and 1")

        self.C = C
        self.V_on = V_on
        self.V_off = V_off
        self.V_max = V_max
        self.eta = eta

        self.V = V_off
        self.is_on = False
        self.energy_J = 0.0

        self.last_consumed_J = 0.0
        self.last_spilled_J = 0.0

        self._on_energy = (
            0.5 * C * (V_on**2 - V_off**2)
        )

        self.E_max_J = (
            0.5 * C * (V_max**2 - V_off**2)
        )

    def step(self, P_h, P_load, dt):
        """Advance one time step and return (V, is_on).

        P_h: harvested power in watts.
        P_load: requested active load power in watts.
        dt: time step in seconds.
        """
        if not all(
            math.isfinite(x)
            for x in (P_h, P_load, dt)
        ):
            raise ValueError("Inputs must be finite")

        if P_h < 0 or P_load < 0 or dt <= 0:
            raise ValueError("Invalid power or time step")

        harvested = self.eta * P_h * dt
        available = self.energy_J + harvested

        demand = P_load * dt if self.is_on else 0.0
        consumed = min(demand, available)

        remaining = available - consumed
        spilled = max(0.0, remaining - self.E_max_J)

        self.energy_J = min(remaining, self.E_max_J)

        self.last_consumed_J = consumed
        self.last_spilled_J = spilled

        self.V = min(
            self.V_max,
            math.sqrt(
                self.V_off**2
                + 2.0 * self.energy_J / self.C
            ),
        )

        if self.is_on:
            if self.energy_J <= 0:
                self.is_on = False
        elif self.energy_J >= self._on_energy:
            self.is_on = True

        return self.V, self.is_on
