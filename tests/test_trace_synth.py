"""Unit tests for synthetic Markov energy traces."""

import numpy as np
import pytest

from sim.trace_synth import MarkovTraceGen


def test_trace_shape_and_timestamps():
    gen = MarkovTraceGen(
        states=3,
        P_mean=0.001,
        mean_dwell_s=0.8,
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

    trace = gen.sample(10000.0, 0.1)

    actual_mean = np.mean(trace[:, 1])

    assert actual_mean == pytest.approx(
        P_mean, rel=0.03
    )


def test_transition_matrix():
    gen = MarkovTraceGen(
        states=3,
        P_mean=0.001,
        mean_dwell_s=0.7,
        seed=42,
    )

    matrix = gen.transition_matrix(0.1)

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

    powers = gen.sample(10000.0, 0.1)[:, 1]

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
        gen.transition_matrix(0.1),
        atol=0.02,
        rtol=0,
    )


@pytest.mark.parametrize("states", [2, 3, 4])
@pytest.mark.parametrize("dt", [0.01, 0.05, 0.2])
def test_mean_dwell_seconds(states, dt):
    tau = 5.0
    T = 10000.0

    gen = MarkovTraceGen(
        states, 0.001, tau, seed=42
    )

    power = gen.sample(T, dt)[:, 1]
    changes = np.count_nonzero(np.diff(power))

    observed = (len(power) - 1) * dt / changes

    expected = dt / (
        1.0 - gen.transition_matrix(dt)[0, 0]
    )

    assert observed == pytest.approx(
        expected, rel=0.12
    )

    assert expected == pytest.approx(
        tau, rel=0.1
    )


def test_transition_matrix_time_consistency():
    gen = MarkovTraceGen(
        3, 0.001, 5.0, seed=42
    )

    small = gen.transition_matrix(0.1)
    large = gen.transition_matrix(1.0)

    np.testing.assert_allclose(
        np.linalg.matrix_power(small, 10),
        large
    )


def test_longer_dwell_increases_persistence():
    short = MarkovTraceGen(
        3, 0.001, 3.0, seed=42
    )

    long = MarkovTraceGen(
        3, 0.001, 30.0, seed=42
    )

    assert (
        long.transition_matrix(0.1)[0, 0]
        > short.transition_matrix(0.1)[0, 0]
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
    "states, P_mean, mean_dwell_s",
    [
        (1, 0.001, 0.5),
        (5, 0.001, 0.5),
        (2.5, 0.001, 0.5),
        (True, 0.001, 0.5),
        (3, -0.001, 0.5),
        (3, float("nan"), 0.5),
        (3, 0.001, -0.1),
        (3, 0.001, 0.0),
        (3, 0.001, float("nan")),
        (3, 0.001, float("inf")),
    ],
)
def test_invalid_parameters(
    states, P_mean, mean_dwell_s
):
    with pytest.raises(ValueError):
        MarkovTraceGen(
            states, P_mean, mean_dwell_s, seed=42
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
