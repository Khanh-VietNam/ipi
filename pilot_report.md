# S02 Pilot Benchmark Report

**Related issue:** #2 — S02: Novelty assessment and computational pilot

**Experiment date:** 2026-12-05

**Status:** Pilot experiments completed; pending advisor review.

## 1. Objective

This pilot evaluates the computational feasibility of the proposed intermittent TinyML research framework.

Two experiments were conducted:

- Final-exit DS-CNN training using 10% of the Google Speech Commands v0.02 training data for five epochs.

- Synthetic Markov energy trace generation and capacitor simulation using 100 traces of 60 seconds each.

The objective is to measure computational requirements and simulator throughput, rather than establish final classification performance or validate the research hypotheses.

## 2. Experimental Environment

| Component | Configuration |
|---|---|
| Operating system | Windows |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| GPU memory | Approximately 6 GB |
| NVIDIA driver | 561.00 |
| Python | 3.11.9 |
| PyTorch | 2.5.1+cu124 |
| TorchAudio | 2.5.1+cu124 |
| CUDA runtime | 12.4 |
| NumPy | 1.26.4 |
| Training device | CUDA |
| Simulator device | CPU |

## 3. GSC Training Pilot

### 3.1 Configuration

| Parameter | Value |
|---|---:|
| Dataset | Speech Commands v0.02 |
| Dataset split | Train |
| Number of classes | 12 |
| Original training speech samples | 84,843 |
| Training pool including silence | 85,513 |
| Selected training samples | 8,551 |
| Training fraction | Approximately 10% |
| Epochs | 5 |
| Batch size | 64 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Random seed | 42 |
| Backbone | DS-CNN |
| Channels | 64 |
| Depthwise separable blocks | 4 |
| Trainable model parameters | 21,196 |
| Exit configuration | Final exit only |

The label protocol consists of ten target keywords, an unknown class, and a background-noise-based silence class.

A reproducible stratified subset was selected without replacement. The existing S01 dataset loader was not modified.

### 3.2 Training Results

| Epoch | Training loss | Training accuracy (%) | Epoch time (s) | Peak allocated VRAM (MiB) |
|---:|---:|---:|---:|---:|
| 1 | 1.5257 | 60.72 | 101.6616 | 57.4888 |
| 2 | 1.0513 | 65.43 | 7.1539 | 57.4888 |
| 3 | 0.7570 | 75.97 | 6.5969 | 57.4888 |
| 4 | 0.5509 | 83.28 | 6.7683 | 57.4888 |
| 5 | 0.4237 | 87.73 | 6.9501 | 57.4888 |

All five epochs completed successfully, processing 8,551 samples per epoch.

### 3.3 Computational Measurements

| Metric | Result |
|---|---:|
| Total measured epoch time | 129.1309 s |
| Mean epoch time | 25.8262 s |
| Mean epoch time, epochs 2–5 | 6.8673 s |
| Peak allocated GPU memory | 57.4888 MiB |
| Mean inference latency per batch | 0.6892 ms |
| Inference batch size | 64 |
| Inference timing repetitions | 10 |

Training loss decreased throughout the pilot, while training accuracy increased.

The first epoch was substantially slower than subsequent epochs. CUDA initialization and filesystem caching are possible contributing factors, but their individual effects were not isolated.

Inference timing excludes dataset loading and MFCC feature extraction.

### 3.4 Reproducibility

- Branch: `s02-training-pilot`

- Git commit: `4d8c207`

- Random seed: 42

- Dataset split: train

- Energy trace split: not applicable

- Training mode: final-exit classification

The complete commit hash and experimental configuration are recorded in `config.json`.

The run reported a dirty Git working tree. The pre-run Git status showed untracked virtual-environment and Python cache directories, with no reported modifications to tracked source files.

## 4. Simulator Pilot

### 4.1 Configuration

The simulator combines the synthetic Markov trace generator and discrete-time capacitor energy model.

| Parameter | Value |
|---|---:|
| Trace family | T2 — Synthetic Markov |
| Trace split | s02_pilot_dev |
| Number of traces | 100 |
| Duration per trace | 60 s |
| Simulation time step | 0.001 s |
| Total simulated duration | 6,000 s |
| Total simulation steps | 6,000,000 |
| Markov states | 3 |
| Mean harvested power | 100 µW |
| Active load power | 500 µW |
| Burstiness | 0.9 |
| Capacitance | 100 µF |
| Turn-on voltage | 3.0 V |
| Turn-off voltage | 2.0 V |
| Harvesting efficiency | 0.8 |
| Base seed | 42 |
| Trace seeds | 42–141 |

The physical parameters are illustrative pilot settings, not hardware-calibrated values. The trace split is reserved for pilot development and is not a final evaluation split.

### 4.2 Benchmark Results

| Metric | Result |
|---|---:|
| Trace generation time | 1.01434 s |
| Capacitor simulation time | 4.37280 s |
| End-to-end execution time | 5.39859 s |
| Simulator throughput | 1,372.12 simulated s/s |
| End-to-end throughput | 1,111.40 simulated s/s |
| Simulation steps per second | 1,372,119.87 |
| Peak traced memory | 3.94996 MiB |

All 100 synthetic traces completed successfully.

Simulator throughput is calculated as the total simulated duration divided by capacitor simulation time.

End-to-end throughput additionally includes trace generation and other overhead inside the timed benchmark loop.

Memory profiling was conducted in a separate replay using Python tracemalloc to avoid contaminating the primary timing measurements.

### 4.3 Reproducibility

- Branch: `s02-simulator-pilot`

- Git commit: `ac36680`

- Base seed: 42

- Trace family: T2

- Trace split: s02_pilot_dev

- Execution device: CPU

The complete commit hash and simulation parameters are recorded in the simulator configuration log.

## 5. Software Validation

| Validation | Result |
|---|---|
| CapacitorModel GitHub CI | 61 passed, 1 skipped |
| MarkovTraceGen GitHub CI | 76 passed, 1 skipped |
| DS-CNN GitHub CI | 65 passed, 1 skipped |
| Training pipeline GitHub CI | 71 passed, 1 skipped |
| Local DS-CNN and training tests | 25 passed |
| Local GSC tests with real data | 14 passed |
| Local capacitor and Markov tests | 45 passed |

The initial local full-suite test run reported 70 passed, one failed, and one skipped.

The failure was in the existing S01 EnHANTs preprocessing test, consistent with platform-dependent newline handling in the SHA-256 assertion on Windows.

The skipped GSC test was subsequently executed successfully after configuring the real dataset path.

No S01 source-code changes were introduced to address the Windows-specific failure in this pilot.

## 6. Experimental Evidence

### Training logs

Directory: `pilot_logs/s02_gsc12_seed42/`

- config.json

- train_subset.json

- metrics.jsonl

- inference.json

The trained checkpoint is retained locally as checkpoint.pt.

### Simulator logs

Directory: `pilot_logs/s02_simulator_seed42/`

- config.json

- trace_manifest.json

- metrics.json

- trace_results.json

- memory.json

The logs record the experimental parameters, seeds, commit identifiers, timing results, and relevant dataset or trace splits.

## 7. Limitations

- Training accuracy is not validation or test accuracy.

- The unknown class contains 5,407 of the 8,551 selected training samples, approximately 63.23% of the subset.

- The silence sampling and unknown-class mapping are pilot-specific protocol decisions.

- Classification results are not directly comparable with balanced or standardized GSC evaluation protocols.

- GPU memory measurements represent peak PyTorch-allocated memory, not total GPU memory usage.

- Simulator memory measurements represent traced allocations rather than full process RAM or peak RSS.

- Physical energy parameters have not been calibrated against real hardware.

- The simulator currently benchmarks trace generation and capacitor dynamics, not the complete intermittent neural inference system.

- Both experiments use a single pilot configuration. Statistical confidence intervals and multi-seed performance comparisons are not established.

## 8. Conclusion

The S02 computational pilots completed successfully on the available laptop.

The DS-CNN training pilot processed approximately 10% of the GSC training pool for five epochs, with peak allocated GPU memory of approximately 57.49 MiB.

The simulator processed 100 synthetic energy traces of 60 seconds each and achieved a measured capacitor simulation throughput of approximately 1,372 simulated seconds per wall-clock second.

These results provide preliminary evidence of computational feasibility for further simulator development and larger experiments.

They do not establish hardware-level validity, final classification performance, research novelty, or confirmation of RQ1–RQ3 and H1–H3.

Further work includes hardware parameter calibration, standardized dataset evaluation, complete intermittent inference simulation, and advisor review.

## 9. Data Provenance and Privacy

Original experimental logs and the training checkpoint are retained locally.

Local user-directory paths in the repository copies of the logs have been anonymized for privacy. Experimental measurements, seeds, and commit hashes remain unchanged.

Full training commit:
4d8c207f5f8a8af2089a1907db61e0ed7597022b

Full simulator commit:
ac366801695bf78ed7d365cda4c204a9bb9fa55f

The simulator was executed on an Intel CPU with 12 logical processors.

The simulator configuration also recorded a dirty Git working tree containing untracked directories. No modifications to tracked files were reported.