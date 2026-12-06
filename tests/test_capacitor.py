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


def test_voltage_saturation():
    cap = CapacitorModel(
        0.001, 3.0, 2.0, 0.8, V_max=4.0
    )

    for _ in range(100):
        V, is_on = cap.step(0.01, 0.0, 1.0)

        assert V == pytest.approx(4.0)
        assert cap.energy_J == pytest.approx(0.006)
        assert cap.last_spilled_J > 0
        assert is_on is True


def test_default_v_max():
    cap = CapacitorModel(0.001, 3.0, 2.0, 0.8)

    V, is_on = cap.step(0.01, 0.0, 1.0)

    assert cap.V_max == pytest.approx(3.0)
    assert V == pytest.approx(3.0)
    assert cap.energy_J == pytest.approx(0.0025)
    assert is_on is True


@pytest.mark.parametrize(
    "V_max",
    [2.9, -1.0, float("inf"), float("nan")],
)
def test_invalid_v_max(V_max):
    with pytest.raises(ValueError):
        CapacitorModel(
            0.001, 3.0, 2.0, 0.8, V_max=V_max
        )


def test_cumulative_energy_conservation_independent():
    cap = CapacitorModel(
        0.001, 3.0, 2.0, 0.5, V_max=4.0
    )

    # Independently calculated reference values.
    # P_h, P_load, dt, stored J, consumed J, spilled J, ON
    cases = [
        (0.004, 0.010, 1.0, 0.0020, 0.0000, 0.000, False),
        (0.008, 0.010, 0.5, 0.0040, 0.0000, 0.000, True),
        (0.010, 0.001, 1.0, 0.0060, 0.0010, 0.002, True),
        (0.002, 0.004, 0.5, 0.0045, 0.0020, 0.000, True),
        (0.002, 0.010, 1.0, 0.0000, 0.0055, 0.000, False),
        (0.004, 0.010, 0.5, 0.0010, 0.0000, 0.000, False),
    ]

    total_harvested = 0.0
    total_consumed = 0.0
    total_spilled = 0.0

    for P_h, P_load, dt, stored, consumed, spilled, on in cases:
        V, is_on = cap.step(P_h, P_load, dt)

        assert cap.energy_J == pytest.approx(stored, abs=1e-12)
        assert cap.last_consumed_J == pytest.approx(consumed, abs=1e-12)
        assert cap.last_spilled_J == pytest.approx(spilled, abs=1e-12)
        assert is_on is on

        assert 2.0 <= V <= 4.0

        stored_from_voltage = 0.0005 * (V**2 - 4.0)
        assert stored_from_voltage == pytest.approx(stored, abs=1e-12)

        total_harvested += 0.5 * P_h * dt
        total_consumed += cap.last_consumed_J
        total_spilled += cap.last_spilled_J

        assert total_harvested == pytest.approx(
            stored_from_voltage + total_consumed + total_spilled,
            abs=1e-12,
        )

    assert total_harvested == pytest.approx(0.0115)
    assert total_consumed == pytest.approx(0.0085)
    assert total_spilled == pytest.approx(0.0020)
    assert cap.energy_J == pytest.approx(0.0010)
