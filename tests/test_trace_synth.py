"""Unit tests for synthetic Markov energy traces."""

import numpy as np
import pytest

from sim.trace_synth import MarkovTraceGen


def test_trace_shape_and_timestamps():
    gen = MarkovTraceGen(
        states=3,
        P_mean=0.001,
        burstiness=0.8,
        seed=42,
    )

    trace = gen.sample(T=10.0, dt=0.01)

    assert trace.shape == (1000, 2)
    assert trace[0, 0] == pytest.approx(0.0)
    assert trace[-1, 0] == pytest.approx(9.99)

    np.testing.assert_allclose(
        np.diff(trace[:, 0]), 0.01
    )

    assert np.all(np.isfinite(trace))
    assert np.all(trace[:, 1] >= 0)


def test_reproducibility():
    gen1 = MarkovTraceGen(3, 0.001, 0.8, seed=42)
    gen2 = MarkovTraceGen(3, 0.001, 0.8, seed=42)

    trace1 = gen1.sample(10.0, 0.01)
    trace2 = gen2.sample(10.0, 0.01)

    np.testing.assert_array_equal(trace1, trace2)


def test_different_seeds():
    gen1 = MarkovTraceGen(3, 0.001, 0.8, seed=42)
    gen2 = MarkovTraceGen(3, 0.001, 0.8, seed=43)

    trace1 = gen1.sample(10.0, 0.01)
    trace2 = gen2.sample(10.0, 0.01)

    assert not np.array_equal(trace1, trace2)


@pytest.mark.parametrize("states", [2, 3, 4])
def test_valid_power_levels(states):
    gen = MarkovTraceGen(
        states, 0.001, 0.5, seed=42
    )

    trace = gen.sample(10.0, 0.01)

    assert len(gen.power_levels) == states
    assert np.all(
        np.isin(trace[:, 1], gen.power_levels)
    )


@pytest.mark.parametrize("states", [2, 3, 4])
def test_mean_harvested_power(states):
    P_mean = 0.001

    gen = MarkovTraceGen(
        states, P_mean, 0.6, seed=42
    )

    trace = gen.sample(100.0, 0.001)

    actual_mean = np.mean(trace[:, 1])

    assert actual_mean == pytest.approx(
        P_mean, rel=0.03
    )


def test_transition_matrix():
    gen = MarkovTraceGen(
        states=3,
        P_mean=0.001,
        burstiness=0.7,
        seed=42,
    )

    matrix = gen.transition_matrix

    assert matrix.shape == (3, 3)
    assert np.all(matrix >= 0)

    np.testing.assert_allclose(
        matrix.sum(axis=1), np.ones(3)
    )

    stationary = np.full(3, 1.0 / 3)

    np.testing.assert_allclose(
        stationary @ matrix, stationary
    )


def test_empirical_markov_transitions():
    states = 3
    gen = MarkovTraceGen(
        states, 0.001, 0.7, seed=42
    )

    powers = gen.sample(100.0, 0.001)[:, 1]

    indices = np.searchsorted(
        gen.power_levels, powers
    )

    counts = np.zeros((states, states))

    np.add.at(
        counts,
        (indices[:-1], indices[1:]),
        1,
    )

    totals = counts.sum(axis=1, keepdims=True)

    assert np.all(totals > 0)

    empirical = counts / totals

    np.testing.assert_allclose(
        empirical,
        gen.transition_matrix,
        atol=0.02,
        rtol=0,
    )


def test_burstiness():
    low = MarkovTraceGen(
        3, 0.001, 0.1, seed=42
    )

    high = MarkovTraceGen(
        3, 0.001, 0.9, seed=42
    )

    low_power = low.sample(100.0, 0.01)[:, 1]
    high_power = high.sample(100.0, 0.01)[:, 1]

    low_stay = np.mean(
        low_power[1:] == low_power[:-1]
    )

    high_stay = np.mean(
        high_power[1:] == high_power[:-1]
    )

    assert high_stay > low_stay

    assert low_stay == pytest.approx(
        0.1 + 0.9 / 3, abs=0.03
    )

    assert high_stay == pytest.approx(
        0.9 + 0.1 / 3, abs=0.03
    )


def test_zero_mean_power():
    gen = MarkovTraceGen(
        3, 0.0, 0.5, seed=42
    )

    trace = gen.sample(10.0, 0.01)

    assert np.all(trace[:, 1] == 0.0)


def test_single_sample():
    gen = MarkovTraceGen(
        2, 0.001, 0.5, seed=42
    )

    trace = gen.sample(T=0.01, dt=0.01)

    assert trace.shape == (1, 2)
    assert trace[0, 0] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "states, P_mean, burstiness",
    [
        (1, 0.001, 0.5),
        (5, 0.001, 0.5),
        (2.5, 0.001, 0.5),
        (True, 0.001, 0.5),
        (3, -0.001, 0.5),
        (3, float("nan"), 0.5),
        (3, 0.001, -0.1),
        (3, 0.001, 1.0),
        (3, 0.001, float("inf")),
    ],
)
def test_invalid_parameters(
    states, P_mean, burstiness
):
    with pytest.raises(ValueError):
        MarkovTraceGen(
            states, P_mean, burstiness, seed=42
        )


@pytest.mark.parametrize(
    "T, dt",
    [
        (0.0, 0.01),
        (-1.0, 0.01),
        (1.0, 0.0),
        (1.0, -0.01),
        (1.0, 0.3),
        (float("inf"), 0.01),
        (1.0, float("nan")),
    ],
)
def test_invalid_sample_inputs(T, dt):
    gen = MarkovTraceGen(
        3, 0.001, 0.5, seed=42
    )

    with pytest.raises(ValueError):
        gen.sample(T, dt)
