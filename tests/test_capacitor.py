"""Unit tests for the capacitor model in Sprint 2."""

import math

import pytest

from sim.capacitor import CapacitorModel


def test_initial_state():
    cap = CapacitorModel(
        C=0.001, V_on=3.0, V_off=2.0, eta=0.8
    )

    assert cap.V == pytest.approx(2.0)
    assert cap.energy_J == pytest.approx(0.0)
    assert cap.is_on is False


def test_energy_conservation_charging():
    cap = CapacitorModel(0.001, 3.0, 2.0, 0.8)

    P_h = 0.001
    dt = 0.1
    old_energy = cap.energy_J

    V, is_on = cap.step(P_h, 0.0, dt)

    expected = old_energy + cap.eta * P_h * dt
    actual = 0.5 * cap.C * (V**2 - cap.V_off**2)

    assert actual == pytest.approx(expected)
    assert cap.energy_J == pytest.approx(expected)
    assert is_on is False


def test_energy_conservation_active():
    cap = CapacitorModel(0.001, 3.0, 2.0, 0.8)

    cap.step(0.01, 0.0, 1.0)
    assert cap.is_on is True

    old_energy = cap.energy_J
    P_h = 0.001
    P_load = 0.002
    dt = 0.1

    V, is_on = cap.step(P_h, P_load, dt)

    expected = old_energy + (
        cap.eta * P_h - P_load
    ) * dt

    actual = 0.5 * cap.C * (V**2 - cap.V_off**2)

    assert actual == pytest.approx(expected)
    assert cap.energy_J == pytest.approx(expected)
    assert is_on is True


def test_charging_time_analytical():
    C = 0.001
    V_on = 3.0
    V_off = 2.0
    eta = 0.8
    P_h = 0.001
    dt = 0.001

    cap = CapacitorModel(C, V_on, V_off, eta)

    expected_time = (
        C * (V_on**2 - V_off**2)
        / (2 * eta * P_h)
    )

    max_steps = math.ceil(expected_time / dt) + 2

    for steps in range(1, max_steps + 1):
        _, is_on = cap.step(P_h, 0.0, dt)

        if is_on:
            break

    assert cap.is_on is True

    simulated_time = steps * dt

    assert abs(simulated_time - expected_time) <= dt + 1e-9


def test_voltage_hysteresis():
    cap = CapacitorModel(0.001, 3.0, 2.0, 1.0)

    V, is_on = cap.step(0.002, 0.0, 1.0)
    assert V < cap.V_on
    assert is_on is False

    V, is_on = cap.step(0.001, 0.0, 1.0)
    assert V >= cap.V_on
    assert is_on is True

    V, is_on = cap.step(0.0, 0.001, 1.0)
    assert cap.V_off < V < cap.V_on
    assert is_on is True

    V, is_on = cap.step(0.0, 0.003, 1.0)
    assert V == pytest.approx(cap.V_off)
    assert is_on is False


def test_no_harvest_no_progress():
    cap = CapacitorModel(0.001, 3.0, 2.0, 0.8)

    for _ in range(100):
        V, is_on = cap.step(0.0, 0.001, 0.01)

        assert V == pytest.approx(cap.V_off)
        assert is_on is False


@pytest.mark.parametrize(
    "C, V_on, V_off, eta",
    [
        (0.0, 3.0, 2.0, 0.8),
        (-0.001, 3.0, 2.0, 0.8),
        (0.001, 2.0, 3.0, 0.8),
        (0.001, 3.0, 2.0, 1.5),
        (0.001, 3.0, 2.0, -0.1),
    ],
)
def test_invalid_parameters(C, V_on, V_off, eta):
    with pytest.raises(ValueError):
        CapacitorModel(C, V_on, V_off, eta)


@pytest.mark.parametrize(
    "P_h, P_load, dt",
    [
        (-0.001, 0.0, 0.1),
        (0.001, -0.001, 0.1),
        (0.001, 0.0, 0.0),
        (0.001, 0.0, -0.1),
    ],
)
def test_invalid_step_inputs(P_h, P_load, dt):
    cap = CapacitorModel(0.001, 3.0, 2.0, 0.8)

    with pytest.raises(ValueError):
        cap.step(P_h, P_load, dt)
