"""Synthetic Markov-modulated energy traces.

Reference: Research Roadmap, Sections 9.2 and 16.
Time is measured in seconds and power in watts.
"""

import math

import numpy as np


class MarkovTraceGen:
    """Generate synthetic harvested-power traces using a symmetric CTMC.

    mean_dwell_s is the expected continuous-time residence in a state.
    P_mean is the stationary mean, not a fixed mean for every short trace.
    """

    def __init__(
        self, states, P_mean, mean_dwell_s, *, seed=None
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
            not math.isfinite(mean_dwell_s)
            or mean_dwell_s <= 0
        ):
            raise ValueError("mean_dwell_s must be positive and finite")

        self.states = states
        self.P_mean = P_mean
        self.mean_dwell_s = mean_dwell_s
        self.seed = seed

        self.rng = np.random.default_rng(seed)

        # Uniformly spaced power levels with mean P_mean.
        self.power_levels = np.linspace(
            0.0, 2.0 * P_mean, states
        )

    def _refresh_probability(self, dt):
        # A refresh can select the same state; correct its rate accordingly.
        return -math.expm1(
            -(dt / self.mean_dwell_s)
            * self.states / (self.states - 1)
        )

    def transition_matrix(self, dt):
        """Return the exact sampled CTMC transition matrix at interval dt."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")

        q = self._refresh_probability(dt)

        return (
            (1.0 - q) * np.eye(self.states)
            + q / self.states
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

        q = self._refresh_probability(dt)
        refresh = self.rng.random(n - 1)
        candidates = self.rng.integers(
            self.states, size=n - 1
        )

        for i in range(1, n):
            if refresh[i - 1] >= q:
                indices[i] = indices[i - 1]
            else:
                indices[i] = candidates[i - 1]

        powers = self.power_levels[indices]

        return np.column_stack((timestamps, powers))
