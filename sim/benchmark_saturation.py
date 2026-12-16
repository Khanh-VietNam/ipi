"""Paired S02 capacitor saturation and energy-accounting pilot."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
from pathlib import Path

import numpy as np

from sim.capacitor import CapacitorModel
from sim.trace_synth import MarkovTraceGen


C = 100e-6
V_ON = 3.0
V_OFF = 2.0
V_MAX = 3.3
ETA = 0.8

DT = 0.001
DURATION = 60.0
MEAN_DWELL = 10.0
P_MEAN = 100e-6
STATES = 3

STEP_TOL_J = 1e-12
TRACE_TOL_J = 1e-10
VOLTAGE_TOL = 1e-10


def stored_energy(voltage):
    return 0.5 * C * (voltage**2 - V_OFF**2)


def audit_trace(powers, p_load, dt=DT):
    cap = CapacitorModel(
        C, V_ON, V_OFF, ETA, V_max=V_MAX
    )

    initial = stored_energy(cap.V)
    previous = initial

    consumed = 0.0
    spilled = 0.0
    harvested = 0.0

    maximum_voltage = cap.V
    minimum_voltage = cap.V

    saturation_steps = 0
    spill_steps = 0
    on_steps = 0

    max_step_residual = 0.0

    for power in powers:
        power = float(power)

        voltage, is_on = cap.step(
            power, p_load, dt
        )

        effective_input = ETA * power * dt
        actual_consumed = cap.last_consumed_J
        actual_spilled = cap.last_spilled_J

        current = stored_energy(voltage)

        residual = (
            previous + effective_input
            - actual_consumed
            - actual_spilled
            - current
        )

        if abs(residual) > STEP_TOL_J:
            raise RuntimeError("Step energy conservation failed")

        if abs(current - cap.energy_J) > STEP_TOL_J:
            raise RuntimeError("Stored energy mismatch")

        if not (
            V_OFF - VOLTAGE_TOL
            <= voltage
            <= V_MAX + VOLTAGE_TOL
        ):
            raise RuntimeError("Voltage bound violation")

        if not (
            0 <= actual_consumed
            <= p_load * dt + STEP_TOL_J
        ):
            raise RuntimeError("Invalid consumed energy")

        if actual_spilled < 0:
            raise RuntimeError("Negative spilled energy")

        saturated = math.isclose(
            voltage, V_MAX,
            rel_tol=0,
            abs_tol=VOLTAGE_TOL,
        )

        if actual_spilled > 0:
            spill_steps += 1

            if not saturated:
                raise RuntimeError("Spill below V_max")

        saturation_steps += int(saturated)
        on_steps += int(is_on)

        harvested += power * dt
        consumed += actual_consumed
        spilled += actual_spilled

        maximum_voltage = max(
            maximum_voltage, voltage
        )
        minimum_voltage = min(
            minimum_voltage, voltage
        )

        max_step_residual = max(
            max_step_residual, abs(residual)
        )

        previous = current

    effective_total = ETA * harvested

    trace_residual = (
        initial + effective_total
        - consumed - spilled - previous
    )

    if abs(trace_residual) > TRACE_TOL_J:
        raise RuntimeError("Trace energy conservation failed")

    return {
        "steps": len(powers),
        "p_load_W": p_load,
        "raw_harvested_J": harvested,
        "effective_harvested_J": effective_total,
        "initial_stored_J": initial,
        "final_stored_J": previous,
        "consumed_J": consumed,
        "spilled_J": spilled,
        "min_voltage_V": minimum_voltage,
        "max_voltage_V": maximum_voltage,
        "final_voltage_V": cap.V,
        "saturation_steps": saturation_steps,
        "spill_steps": spill_steps,
        "saturation_fraction": saturation_steps / len(powers),
        "on_fraction": on_steps / len(powers),
        "energy_residual_J": trace_residual,
        "max_step_residual_J": max_step_residual,
    }


def summarize(records):
    harvested = sum(
        r["effective_harvested_J"]
        for r in records
    )

    spilled = sum(
        r["spilled_J"] for r in records
    )

    return {
        "num_traces": len(records),
        "total_steps": sum(r["steps"] for r in records),
        "traces_reaching_vmax": sum(
            r["saturation_steps"] > 0 for r in records
        ),
        "traces_with_spill": sum(
            r["spilled_J"] > 0 for r in records
        ),
        "total_saturation_steps": sum(
            r["saturation_steps"] for r in records
        ),
        "total_spill_steps": sum(
            r["spill_steps"] for r in records
        ),
        "max_voltage_V": max(
            r["max_voltage_V"] for r in records
        ),
        "total_effective_harvested_J": harvested,
        "total_consumed_J": sum(
            r["consumed_J"] for r in records
        ),
        "total_final_stored_J": sum(
            r["final_stored_J"] for r in records
        ),
        "total_spilled_J": spilled,
        "spill_fraction": (
            spilled / harvested if harvested else 0.0
        ),
        "mean_on_fraction": float(np.mean([
            r["on_fraction"] for r in records
        ])),
        "max_abs_energy_residual_J": max(
            abs(r["energy_residual_J"])
            for r in records
        ),
        "max_step_residual_J": max(
            r["max_step_residual_J"]
            for r in records
        ),
    }


def write_json(path, content):
    path.write_bytes(
        (json.dumps(content, indent=2) + "\n")
        .encode("utf-8")
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--output-dir", required=True
    )

    args = parser.parse_args()

    git_hash = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    git_dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True,
    ).strip())

    if git_dirty:
        raise RuntimeError("Run from a clean working tree")

    output = Path(args.output_dir)

    if output.exists():
        raise FileExistsError(output)

    seeds = list(range(42, 142))

    control = []
    saturation = []
    trace_manifest = []

    for i, seed in enumerate(seeds):
        generator = MarkovTraceGen(
            STATES, P_MEAN,
            MEAN_DWELL, seed=seed
        )

        trace = generator.sample(
            DURATION, DT
        )

        powers = trace[:, 1]

        trace_hash = hashlib.sha256(
            powers.astype("<f8").tobytes()
        ).hexdigest()

        shared = {
            "trace_id": i,
            "seed": seed,
            "power_trace_sha256": trace_hash,
            "power_state_changes": int(
                np.count_nonzero(np.diff(powers))
            ),
            "mean_harvested_power_W": float(
                powers.mean()
            ),
        }

        control.append({
            **shared,
            **audit_trace(powers, 500e-6),
        })

        saturation.append({
            **shared,
            **audit_trace(powers, 50e-6),
        })

        trace_manifest.append(shared)

        if (i + 1) % 10 == 0:
            print(
                f"Completed {i + 1}/100 paired traces",
                flush=True,
            )

    a = summarize(control)
    b = summarize(saturation)

    if a["traces_reaching_vmax"] != 0:
        raise RuntimeError("Unexpected control saturation")

    if a["total_spilled_J"] != 0:
        raise RuntimeError("Unexpected control spill")

    if b["traces_with_spill"] == 0:
        raise RuntimeError("No saturation spill observed")

    if b["max_abs_energy_residual_J"] > TRACE_TOL_J:
        raise RuntimeError("Invalid cumulative balance")

    summary = {
        "control_500uW": a,
        "saturation_50uW": b,
        "matched_trace_pairs": len(seeds),
        "all_energy_checks_passed": True,
    }

    config = {
        "git_hash": git_hash,
        "git_dirty": git_dirty,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "trace_family": "T2",
        "trace_split": "s02_pilot_dev",
        "hardware_calibrated": False,
        "capacitance_F": C,
        "v_on_V": V_ON,
        "v_off_V": V_OFF,
        "v_max_V": V_MAX,
        "eta": ETA,
        "p_mean_W": P_MEAN,
        "control_load_W": 500e-6,
        "saturation_load_W": 50e-6,
        "mean_dwell_s": MEAN_DWELL,
        "duration_s": DURATION,
        "dt_s": DT,
        "states": STATES,
        "seeds": seeds,
        "step_energy_tolerance_J": STEP_TOL_J,
        "trace_energy_tolerance_J": TRACE_TOL_J,
        "voltage_tolerance_V": VOLTAGE_TOL,
    }

    output.mkdir(parents=True)

    write_json(output / "config.json", config)
    write_json(output / "trace_manifest.json", trace_manifest)
    write_json(output / "control_results.json", control)
    write_json(output / "saturation_results.json", saturation)
    write_json(output / "summary.json", summary)

    print(json.dumps(summary, indent=2))
    print("Energy conservation: PASS")
    print("Matched control and saturation pilot: PASS")


if __name__ == "__main__":
    main()
