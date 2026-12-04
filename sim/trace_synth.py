"""Synthetic Markov-modulated energy traces.

Reference: Research Roadmap, Sections 9.2 and 16.
Time is measured in seconds and power in watts.
"""

import math

import numpy as np


class MarkovTraceGen:
    """Generate reproducible synthetic harvested-power traces."""

    def __init__(
        self, states, P_mean, burstiness, *, seed=None
    ):
        if (
            isinstance(states, bool)
            or not isinstance(states, (int, np.integer))
            or not 2 <= states <= 4
        ):
            raise ValueError("states must be an integer from 2 to 4")

        if not math.isfinite(P_mean) or P_mean < 0:
            raise ValueError("P_mean must be finite and non-negative")

        if (
            not math.isfinite(burstiness)
            or not 0 <= burstiness < 1
        ):
            raise ValueError("burstiness must be in [0, 1)")

        self.states = states
        self.P_mean = P_mean
        self.burstiness = burstiness
        self.seed = seed

        self.rng = np.random.default_rng(seed)

        # Uniformly spaced power levels with mean P_mean.
        self.power_levels = np.linspace(
            0.0, 2.0 * P_mean, states
        )

        # Symmetric Markov transition matrix.
        self.transition_matrix = (
            burstiness * np.eye(states)
            + (1.0 - burstiness)
            * np.full((states, states), 1.0 / states)
        )

    def sample(self, T, dt):
        """Return an array of shape (N, 2).

        Column 0: timestamp in seconds.
        Column 1: harvested power in watts.
        """

        if (
            not math.isfinite(T)
            or not math.isfinite(dt)
            or T <= 0
            or dt <= 0
        ):
            raise ValueError("T and dt must be positive and finite")

        ratio = T / dt

        if not math.isfinite(ratio):
            raise ValueError("T / dt must be finite")

        n = round(ratio)

        if n < 1 or not math.isclose(
            ratio, n, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError("T must be an integer multiple of dt")

        timestamps = np.arange(n, dtype=float) * dt

        # Start from the uniform stationary distribution.
        indices = np.empty(n, dtype=int)
        indices[0] = self.rng.integers(self.states)

        refresh = self.rng.random(n - 1)
        candidates = self.rng.integers(
            self.states, size=n - 1
        )

        for i in range(1, n):
            if refresh[i - 1] < self.burstiness:
                indices[i] = indices[i - 1]
            else:
                indices[i] = candidates[i - 1]

        powers = self.power_levels[indices]

        return np.column_stack((timestamps, powers))
