"""Regression tests for the saturation pilot."""

import numpy as np
import pytest

from sim.benchmark_saturation import audit_trace


def test_high_load_does_not_saturate():
    powers = np.full(10000, 200e-6)

    result = audit_trace(powers, 500e-6)

    assert result["max_voltage_V"] < 3.3
    assert result["spilled_J"] == 0
    assert result["saturation_steps"] == 0


def test_low_load_saturates_and_spills():
    powers = np.full(10000, 200e-6)

    result = audit_trace(powers, 50e-6)

    assert result["max_voltage_V"] == pytest.approx(3.3)
    assert result["spill_steps"] > 0

    # Independent reference:
    # 1,563 charging steps, then 8,437 active steps.
    assert result["effective_harvested_J"] == pytest.approx(
        0.0016, abs=1e-12
    )

    assert result["consumed_J"] == pytest.approx(
        0.00042185, abs=1e-12
    )

    assert result["final_stored_J"] == pytest.approx(
        0.0003445, abs=1e-12
    )

    assert result["spilled_J"] == pytest.approx(
        0.00083365, abs=1e-12
    )

    assert abs(result["energy_residual_J"]) < 1e-10


def test_zero_harvest_no_spill():
    powers = np.zeros(1000)

    result = audit_trace(powers, 50e-6)

    assert result["spilled_J"] == 0
    assert result["consumed_J"] == 0
    assert result["max_voltage_V"] == pytest.approx(2.0)
    assert result["on_fraction"] == 0
