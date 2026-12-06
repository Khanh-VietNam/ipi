"""S02 T2 simulator pilot benchmark.

References: Roadmap Sections 7.2, 9.2, 11.3 and 12.
Physical parameters are illustrative, not calibrated.
"""

import argparse
import json
import os
import platform
import subprocess
import time
import tracemalloc
from pathlib import Path

import numpy as np

from sim.capacitor import CapacitorModel
from sim.trace_synth import MarkovTraceGen


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--traces", type=int, default=100)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--states", type=int, default=3)
    parser.add_argument("--p-mean", type=float, default=100e-6)
    parser.add_argument("--p-load", type=float, default=500e-6)
    parser.add_argument("--mean-dwell-s", type=float, default=10.0)
    parser.add_argument("--capacitance", type=float, default=100e-6)
    parser.add_argument("--v-on", type=float, default=3.0)
    parser.add_argument("--v-off", type=float, default=2.0)
    parser.add_argument("--v-max", type=float, default=3.3)
    parser.add_argument("--eta", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    if args.traces <= 0:
        parser.error("traces must be positive")

    if args.seed < 0:
        parser.error("seed must be non-negative")

    return args


def run_simulation(args, seeds):
    records = []
    generation_time = 0.0
    simulation_time = 0.0

    start_total = time.perf_counter()

    for trace_id, seed in enumerate(seeds):
        start = time.perf_counter()

        generator = MarkovTraceGen(
            args.states,
            args.p_mean,
            args.mean_dwell_s,
            seed=seed,
        )

        trace = generator.sample(
            args.duration, args.dt
        )

        generation_time += time.perf_counter() - start

        cap = CapacitorModel(
            args.capacitance,
            args.v_on,
            args.v_off,
            args.eta, V_max=args.v_max,
        )

        power_failures = 0
        power_ups = 0
        on_steps = 0
        previous_on = False

        start = time.perf_counter()

        for power in trace[:, 1]:
            voltage, is_on = cap.step(
                float(power),
                args.p_load,
                args.dt,
            )

            if previous_on and not is_on:
                power_failures += 1

            if not previous_on and is_on:
                power_ups += 1

            if is_on:
                on_steps += 1

            previous_on = is_on

        elapsed = time.perf_counter() - start
        simulation_time += elapsed

        records.append({
            "trace_id": trace_id,
            "trace_family": "T2",
            "trace_split": "s02_pilot_dev",
            "seed": seed,
            "steps": len(trace),
            "duration_s": args.duration,
            "mean_harvested_power_W": float(
                trace[:, 1].mean()
            ),
            "simulation_time_s": elapsed,
            "power_state_changes": int(np.count_nonzero(np.diff(trace[:, 1]))),
            "power_failures": power_failures,
            "power_ups": power_ups,
            "on_fraction": on_steps / len(trace),
            "final_voltage_V": float(voltage),
        })

    total_time = time.perf_counter() - start_total
    total_steps = sum(r["steps"] for r in records)
    simulated_seconds = args.traces * args.duration

    summary = {
        "num_traces": args.traces,
        "duration_per_trace_s": args.duration,
        "total_simulated_seconds": simulated_seconds,
        "total_steps": total_steps,
        "trace_generation_time_s": generation_time,
        "simulation_time_s": simulation_time,
        "end_to_end_time_s": total_time,
        "throughput_trace_seconds_per_second":
            simulated_seconds / simulation_time,
        "end_to_end_throughput":
            simulated_seconds / total_time,
        "simulation_steps_per_second":
            total_steps / simulation_time,
    }

    return summary, records


def write_json(path, content):
    path.write_text(
        json.dumps(content, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    args = parse_args()

    seeds = [
        args.seed + i for i in range(args.traces)
    ]

    git_hash = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    git_status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True,
    ).strip()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)

    config = {
        "parameters": vars(args),
        "git_hash": git_hash,
        "git_dirty": bool(git_status),
        "git_status": git_status.splitlines(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "device": "cpu",
        "trace_family": "T2",
        "trace_split": "s02_pilot_dev",
        "hardware_calibrated": False,
        "seed_protocol": "base_seed_plus_trace_id",
    }

    write_json(output / "config.json", config)

    write_json(output / "trace_manifest.json", {
        "trace_family": "T2",
        "trace_split": "s02_pilot_dev",
        "trace_seeds": seeds,
        "duration_s": args.duration,
        "dt_s": args.dt,
    })

    print("Running timing benchmark...", flush=True)

    summary, records = run_simulation(args, seeds)

    write_json(output / "metrics.json", summary)
    write_json(output / "trace_results.json", records)

    print(json.dumps(summary, indent=2), flush=True)

    # Separate replay to avoid memory profiling overhead
    # contaminating the primary timing measurements.
    print("Running memory profiling replay...", flush=True)

    tracemalloc.start()

    run_simulation(args, seeds)

    current, peak = tracemalloc.get_traced_memory()

    tracemalloc.stop()

    memory = {
        "method": "tracemalloc",
        "current_traced_memory_mib":
            current / 1024**2,
        "peak_traced_memory_mib":
            peak / 1024**2,
        "measured_in_separate_replay": True,
    }

    write_json(output / "memory.json", memory)

    print(json.dumps(memory, indent=2), flush=True)

    print(f"Simulator logs saved to: {output}")


if __name__ == "__main__":
    main()