# S02 Pilot Benchmark Report

**Related issue:** #2 — S02: Novelty assessment and computational pilot

**Experiment dates:** 2026-12-05 and 2026-12-06

**Status:** Initial and revised computational pilots completed; pending advisor review.

**Reading note:** Sections 1-9 preserve the initial experiment of 2026-12-05. Section 10 documents the revised pilot of 2026-12-06 and supersedes the initial protocol for subsequent S02 development.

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

## 10. Revised Pilot - 2026-12-06

### 10.1 Revision Scope

The revised pilot addresses advisor feedback concerning physical
Markov dwell times, bounded capacitor voltage, backbone identification,
class imbalance, independent evaluation splits, training-stage
profiling, and experimental provenance.

The original experiment is retained for historical comparison.
The revised results are computational feasibility measurements,
not final research outcomes.

### 10.2 Revised Markov Trace Generator

The original per-step burstiness parameter was replaced by a
mean dwell time expressed in physical seconds.

The revised transition formulation accounts for the simulation
time step. This avoids interpreting a fixed per-step probability
as a fixed physical dwell time.

Three mean dwell settings were evaluated: 3, 10, and 30 seconds.

Each setting contains 100 traces of 60 seconds, with a time step
of 0.001 seconds and seeds 42-141.

The synthetic power levels and transition model are illustrative,
not fitted to measured energy-harvesting traces.

| Mean dwell (s) | Expected transitions, approx. | Observed mean transitions |
|---:|---:|---:|
| 3 | 20 | 19.61 |
| 10 | 6 | 5.93 |
| 30 | 2 | 2.10 |

The observed transition counts are consistent with the intended
physical dwell scales. Transition counts refer to harvested-power
state changes, not device power failures.

### 10.3 Bounded Capacitor Model

The revised capacitor model introduces an explicit maximum voltage
and accounts for curtailed load consumption and spilled energy.

Model assumptions include constant harvesting efficiency, no leakage,
and an idealized shutdown boundary at V_off.

| Parameter | Value |
|---|---:|
| Capacitance | 100 uF |
| Turn-on voltage | 3.0 V |
| Turn-off voltage | 2.0 V |
| Maximum voltage | 3.3 V |
| Harvesting efficiency | 0.8 |
| Mean harvested power | 100 uW |
| Maximum synthetic harvested power | 200 uW |
| Active load power | 500 uW |
| Number of Markov states | 3 |
| Time step | 0.001 s |
| Trace family | T2 |
| Trace split | s02_pilot_dev |
| Hardware calibrated | No |

The 3.3 V maximum is an illustrative pilot assumption and must not
be interpreted as a measured hardware parameter.

Independent unit tests cover voltage saturation, curtailed load,
and cumulative energy conservation.

### 10.4 Simulator Energy Results

A total of 300 trace runs were performed using the revised Markov
generator with the original capacitor model, followed by 300
matched runs using the bounded capacitor model.

The same seeds and other simulation parameters were retained.

| Mean dwell (s) | On fraction min | On fraction mean | On fraction max | Mean state changes | Mean power failures |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.050850 | 0.154537 | 0.231417 | 19.61 | 13.70 |
| 10 | 0.024533 | 0.150453 | 0.294500 | 5.93 | 13.21 |
| 30 | 0.000000 | 0.142671 | 0.318933 | 2.10 | 12.65 |

The reported aggregate results are identical before and after
integration of the bounded capacitor model.

A seed-matched comparison of the logged per-trace fields found
zero differences across all 300 pairs, excluding simulation
execution time.

The maximum final capacitor voltages were 2.981543 V, 2.986637 V,
and 2.979396 V, respectively.

These are final voltages, not trajectory-wide voltage maxima.

The unchanged energy results are consistent with the selected
operating regime: even the maximum harvested power after efficiency
losses is below the active load power.

Consequently, this pilot does not exercise the voltage saturation
regime. Saturation behavior is instead verified by dedicated
capacitor unit tests.

The wider on-fraction range at longer dwell times demonstrates
that the revised generator produces meaningful variation at the
selected physical time scales.

### 10.5 Simulator Computational Performance

The following measurements are from the bounded capacitor pilot.

| Mean dwell (s) | Generation (s) | Simulation (s) | End-to-end (s) | Simulator throughput (s/s) | End-to-end throughput (s/s) |
|---:|---:|---:|---:|---:|---:|
| 3 | 1.0871 | 6.2368 | 7.3759 | 962.03 | 813.46 |
| 10 | 1.0696 | 6.1298 | 7.2504 | 978.83 | 827.54 |
| 30 | 1.0867 | 6.0703 | 7.2060 | 988.42 | 832.64 |

Each configuration processes 6,000 simulated seconds and
6,000,000 simulation steps.

The combined primary benchmark processes 18,000 simulated seconds
and 18,000,000 steps.

Peak traced memory is approximately 3.95 MiB per configuration,
measured using tracemalloc in a separate replay.

For historical comparison, the original capacitor model with the
revised Markov generator achieved simulator throughputs of
954.85, 680.09, and 843.83 simulated seconds per second.

Timing measurements are single-run observations. They do not
establish a statistically supported speed improvement.

The simulator executes synthetic trace generation and capacitor
dynamics on the CPU. It does not execute neural inference,
activation checkpointing, NVM writes, or exit-policy decisions.

Accordingly, the throughput is a simulator-only computational
capacity measurement, not an estimate of complete intermittent
inference throughput. It is an optimistic reference for a more
complete simulator.

### 10.6 Backbone Identification

The implemented model is described as a DS-CNN-style backbone,
rather than an exact reproduction of the Hello Edge DS-CNN.

It uses a 3x3 initial convolution, 64 channels, four depthwise
separable blocks, and 21,196 trainable parameters for 12 classes.

The initial convolution differs from the 10x4 configuration
reported for the reference DS-CNN architecture.

The revised pilot trains only the final classification exit.

### 10.7 Revised GSC Data Protocol

The original training subset contained approximately 63.23%
unknown-class samples. This limited the interpretation of its
training accuracy.

The revised protocol selects 10% of the available training
samples within each target keyword class, followed by controlled
unknown and background-noise quotas.

The nominal 10% fraction now refers to keyword sampling,
not 10% of the complete dataset adapter.

| Split | Seed | Keywords | Unknown | Silence | Total |
|---|---:|---:|---:|---:|---:|
| Train | 42 | 3072 | 384 | 384 | 3840 |
| Validation | 43 | 3703 | 463 | 121 | 4287 |
| Test | 44 | 4074 | 509 | 121 | 4704 |

The official Speech Commands v0.02 speech split lists are used.

Unknown samples are drawn without replacement from the
non-target keyword pool.

Unknown and silence each represent 10% of the revised
training subset.

The silence label represents background-only audio rather than
literal acoustic silence.

Background audio is segmented into one-second windows with
a 0.5-second stride.

The running_tap.wav recording is reserved for validation,
and exercise_bike.wav is reserved for testing.

The training noise pool excludes both reserved recordings.
No speech file paths or background recording paths are shared
across the three selected splits.

Validation is performed after each epoch. Test evaluation is
performed once after the final epoch.

This remains a custom 12-class pilot protocol and should not
be reported as a standardized GSC benchmark result.

### 10.8 Revised Training and Evaluation Results

The revised pilot uses five epochs, batch size 64, Adam,
learning rate 0.001, and seed 42.

| Epoch | Train loss | Train accuracy (%) | Validation loss | Validation accuracy (%) | Validation balanced accuracy (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.2052 | 25.65 | 2.1069 | 30.88 | 34.22 |
| 2 | 1.7539 | 47.63 | 1.6152 | 53.11 | 56.00 |
| 3 | 1.3637 | 62.89 | 1.2694 | 64.33 | 66.65 |
| 4 | 1.0457 | 73.52 | 1.0187 | 73.69 | 75.69 |
| 5 | 0.8106 | 79.74 | 0.8570 | 78.26 | 80.15 |

Final test results:

| Metric | Result |
|---|---:|
| Test samples | 4704 |
| Test loss | 0.8673 |
| Test accuracy | 77.19% |
| Test balanced accuracy | 78.86% |

Balanced accuracy is the unweighted mean of per-class recall.

| Class | Test recall (%) |
|---|---:|
| yes | 91.17 |
| no | 70.12 |
| up | 82.35 |
| down | 52.46 |
| left | 89.56 |
| right | 91.92 |
| on | 77.78 |
| off | 89.55 |
| stop | 92.70 |
| go | 50.50 |
| unknown | 58.15 |
| silence | 100.00 |

The test confusion matrix and class counts are retained in
test_metrics.json.

The weakest classes include go, down, and unknown.

The silence result is limited by the use of overlapping windows
from a single held-out background recording. It does not
demonstrate generalization to arbitrary background environments.

The original training accuracy of 87.73% and revised test
accuracy of 77.19% are not directly comparable because the
sampling and evaluation protocols differ.

### 10.9 Training Bottleneck Profiling

Training-stage timings use synchronized per-batch wall-clock
measurements on the RTX 4050 Laptop GPU.

The data loader uses zero worker processes and computes MFCC
features on demand, without an MFCC cache.

| Epoch | Total (s) | Data loading (s) | Compute (s) | Data loading (%) | Compute (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 34.9866 | 33.3020 | 1.6027 | 95.18 | 4.58 |
| 2 | 5.6993 | 5.1640 | 0.4797 | 90.61 | 8.42 |
| 3 | 5.7192 | 5.1977 | 0.4694 | 90.88 | 8.21 |
| 4 | 5.7252 | 5.1958 | 0.4760 | 90.75 | 8.31 |
| 5 | 5.6722 | 5.1557 | 0.4666 | 90.89 | 8.23 |

Compute time includes forward propagation, loss computation,
backpropagation, and optimizer updates.

Data loading includes dataset access, WAV loading, on-demand
MFCC processing, and batch collation.

Device transfer and remaining overhead are recorded separately
in metrics.jsonl.

| Metric | Result |
|---|---:|
| Total training epoch time | 57.80 s |
| Total validation time | 64.55 s |
| Final test evaluation time | 42.88 s |
| Peak PyTorch allocated VRAM | 57.49 MiB |
| Mean inference batch latency | 1.3307 ms |
| Inference batch size | 64 |
| Inference repetitions | 10 |

The data pipeline accounts for approximately 90.6-95.2%
of measured training epoch time.

This identifies data loading and preprocessing as the dominant
measured bottleneck. Disk access and MFCC computation have not
been isolated from one another.

The first epoch is substantially slower, but the individual
effects of filesystem caching and initialization have not been
established.

Inference latency excludes dataset loading and MFCC processing.

The revised and original timing measurements are not directly
comparable because subset sizes and instrumentation differ.

### 10.10 Revised Software Validation

| Validation | Result |
|---|---|
| Bounded capacitor tests | 22 passed |
| Trace-related tests | 57 passed |
| Combined simulator tests | 79 passed |
| DS-CNN-style backbone tests | 19 passed |
| Training unit and integration tests | 16 passed |
| Training branch full test suite | 80 passed, 1 failed, 1 skipped |
| Matched simulator trace comparisons | 300 pairs, zero logged differences |

The remaining failure is the existing S01 EnHANTs SHA-256
assertion on Windows. The same failure was reproduced on the
pre-revision capacitor baseline.

A platform-dependent newline mismatch is suspected.
The cause and corrective change are tracked separately.

No S01 production preprocessing changes are included in this
pilot revision.

### 10.11 Reproducibility and Commit Provenance

| Experiment or component | Commit |
|---|---|
| Initial training | 4d8c207 |
| Initial simulator execution | ac36680 |
| Initial simulator report commit | 28f1a50 |
| Markov revision PR | 63aa6ab |
| Capacitor revision PR | 6945dcf |
| Backbone documentation revision | bfd6064 |
| Revised Markov-only benchmark | c242034 |
| Revised bounded simulator benchmark | a1b0077 |
| Revised training | 08bb9cd |

The original simulator execution commit ac36680 precedes
the initial report commit 28f1a50 on the simulator pilot
branch. The report commit is not the execution commit.

Full revised simulator execution commit:

a1b0077b765330a50fa99b930c2e1e425a384374

Full revised training execution commit:

08bb9cd2863b8cafe16f6e6f8ee1b07e1cb2e8dd

The revised simulator and training configurations record clean
Git working trees before execution.

Training uses seed 42 and separate subset seeds 43 and 44
for validation and test.

Simulator configurations use seeds 42-141 independently
for each mean dwell setting.

All synthetic traces belong to the s02_pilot_dev development
split, not a held-out energy-trace evaluation split.

To reproduce the revised simulator, use the recorded execution
commit and run sim.benchmark_pilot with 100 traces, duration
60 seconds, dt 0.001, states 3, mean dwell 3, 10, or 30 seconds,
capacitance 0.0001 F, V_on 3.0 V, V_off 2.0 V, V_max 3.3 V,
eta 0.8, mean harvested power 0.0001 W, load power 0.0005 W,
and base seed 42.

To reproduce revised training, use the recorded training commit,
Speech Commands v0.02, fraction 0.1, epochs 5, batch size 64,
learning rate 0.001, seed 42, channels 64, four blocks,
and the CUDA device.

The exact run configurations and selected subsets are provided
in the associated logs.

### 10.12 Revised Experimental Evidence and Privacy

Evidence directory:

pilot_logs/s02_revision_20261206/

Subdirectories:

- simulator_dwell_only/
- simulator_bounded/
- training_v2/

The directory includes 37 published experimental files and
a provenance.csv manifest covering all 38 original files.

SHA-256 hashes were calculated on the original files before
path redaction.

All 38 original hashes were reverified during preparation
of the repository copies.

The training config.json replaces the local dataset root
with a placeholder. Experimental measurements, seeds,
and execution commit hashes are retained.

The provenance manifest distinguishes original hashes,
published hashes, path-redacted files, and local-only files.

The trained checkpoint is retained locally and is not
included in the published experiment files.

A directory-local .gitattributes file prevents Git newline
conversion from changing the published log bytes.

The historical logs in Sections 1-9 were prepared before
this revised hashing procedure. Their original pre-redaction
hashes have not been verified in this revision.

### 10.13 Limitations and Revised Conclusion

The revised pilot demonstrates computational feasibility
on the available laptop and addresses the identified
software and experimental-protocol concerns.

The revised DS-CNN-style classifier achieves 77.19% test
accuracy and 78.86% balanced test accuracy under the
custom pilot protocol.

Training-stage profiling identifies data loading and MFCC
preprocessing as the dominant measured bottleneck.

The physical-dwell Markov generator produces greater
trace-to-trace variation, while the bounded capacitor
model preserves the logged energy behavior in the
selected non-saturating operating regime.

The simulator remains uncalibrated and does not implement
complete intermittent neural inference.

The results are based on one training seed and single
timing measurements per simulator configuration.

No claim is made regarding hardware energy efficiency,
final classification performance, research novelty,
or confirmation of RQ1-RQ3 and H1-H3.

Further work requires advisor review, literature-based
novelty assessment, hardware calibration, complete
intermittent inference simulation, and held-out
multi-seed evaluation.


### 10.14 Advisor Follow-up: Evaluation and Pilot Limitations

#### Evaluation With and Without Silence

The revised pilot uses a custom quota-based test set of
4,704 samples:

| Category | Samples | Proportion |
|---|---:|---:|
| Target keywords | 4074 | 86.61% |
| Unknown | 509 | 10.82% |
| Silence | 121 | 2.57% |
| Total | 4704 | 100.00% |

The silence class consists of 121 background-only windows
from a single held-out recording, exercise_bike.wav, with
50% overlap between adjacent windows.

These correlated windows do not constitute 121 independent
background recordings. Perfect silence recall therefore
does not establish generalization to diverse background
conditions and increases the reported balanced accuracy.

Metrics recomputed from the saved test confusion matrix:

| Metric | All 12 classes | Excluding true silence samples |
|---|---:|---:|
| Test samples | 4704 | 4583 |
| Correct predictions | 3631 | 3510 |
| Accuracy | 77.19% | 76.59% |
| Balanced accuracy | 78.86% | 76.93% |

Predictions of silence for non-silence samples remain errors.
No predictions were changed and no model was retrained for
this sensitivity analysis.

The quota-based test protocol and custom silence construction
prevent direct comparison with published results evaluated
using the official test list without this sampling protocol.

Source: pilot_logs/s02_revision_20261206/training_v2/test_metrics.json

Source file SHA-256:

bbe0ab0cb0c9e2cedf882434ad3660e64fb1239433a49bb8682b441911e45131

The original experimental execution commit remains 08bb9cd.
These metrics are a post-hoc analysis of the existing run.

#### V_max Saturation Limitation

The original bounded simulator pilot uses:

- Mean harvested input power: 100 uW.
- Maximum harvested input power: 200 uW.
- Harvesting efficiency: 0.8.
- Maximum effective harvested power: 160 uW.
- Load power: 500 uW.
- V_on: 3.0 V.
- V_max: 3.3 V.

Since the maximum effective harvested power is below the
load power, the capacitor discharges whenever the load
is active.

The capacitor starts supplying the load near V_on, and the
energy harvested within one simulation step is insufficient
to bridge the gap to V_max.

Consequently, the original pilot configuration does not
exercise capacitor saturation at V_max.

The identical logged results across 300 matched trace pairs
are expected for this non-saturating operating regime.
They do not constitute experimental validation of the
V_max clipping or energy-spill implementation.

Evidence for saturation behavior currently comes from the
dedicated capacitor unit tests.

A separate low-load experiment using P_load = 50 uW,
including explicit spilled-energy logging, is required
to exercise saturation in the simulator pilot.

#### Trace Duration Limitation

For a 60-second trace and mean dwell time of 30 seconds,
the expected number of state changes is approximately two.

The observed mean is 2.10 changes per trace.

The broad on_fraction range of 0.000000 to 0.318933
partly reflects short observation windows dominated by
one or a few harvested-power states.

This variation should not be interpreted as sufficient
evidence of policy robustness across long-term energy
conditions.

For S03 policy evaluation, trace duration should be at
least approximately ten times the mean dwell time.

For example:

| Mean dwell time | Minimum proposed trace duration |
|---:|---:|
| 3 s | 30 s |
| 10 s | 100 s |
| 30 s | 300 s |

The existing 60-second pilot is retained as a development
experiment and is not a held-out policy evaluation.

### 10.15 Persistent MFCC Cache Experiment

#### Implementation and Protocol

PR #36 adds a persistent split-aware MFCC cache.

MFCC features are computed once for each selected sample
and saved as float32 NumPy arrays. Training, validation
and test use separate read-only memory-mapped caches.

Cache identity incorporates selected records, audio
content hashes, preprocessing source hashes, sample
rate, target length and library versions.

Cache contents are checked using SHA-256 before reuse.

All 21 training unit and integration tests passed,
including feature equality, cache reuse, corruption
detection and cached training.

The same GSC subset manifests, labels, seed 42,
five epochs, batch size 64, learning rate 0.001,
64 channels and four blocks were retained.

All three subset manifests match the historical
uncached baseline exactly:

- Train: 3,840 samples.
- Validation: 4,287 samples.
- Test: 4,704 samples.

The GPU remains NVIDIA RTX 4050 Laptop GPU.

#### Training and Evaluation Results

| Metric | No cache | Cache build | Cache reuse |
|---|---:|---:|---:|
| Epoch 1 (s) | 34.9866 | 1.0435 | 0.5831 |
| Mean epochs 2-5 (s) | 5.7040 | 0.2768 | 0.3030 |
| Total training epochs (s) | 57.8026 | 2.1505 | 1.7953 |
| Total data loading (s) | 54.0151 | 0.1282 | 0.1317 |
| Total compute (s) | 3.4943 | 1.9094 | 1.5411 |
| Total validation (s) | 64.5472 | 0.6114 | 0.5572 |
| Final test (s) | 42.8768 | 0.1296 | 0.1305 |
| Test accuracy | 77.1896% | 77.1896% | 77.1896% |
| Test balanced accuracy | 78.8561% | 78.8561% | 78.8561% |
| Accuracy excluding silence | 76.5874% | 76.5874% | 76.5874% |
| Balanced accuracy excluding silence | 76.9339% | 76.9339% | 76.9339% |
| Peak allocated VRAM (MiB) | 57.49 | 57.49 | 57.49 |

Both cached runs reproduce the baseline test confusion
matrix and final classification metrics.

This demonstrates preserved aggregate classification
results for this seed, not equivalence across all seeds
or individual predictions.

#### Cache Preparation and Storage Cost

| Metric | Cache build | Cache reuse |
|---|---:|---:|
| Cache construction time (s) | 10.2034 | 0.0000 |
| Total cache preparation (s) | 91.7731 | 6.4924 |
| Complete process wall time (s) | 105.4067 | 16.7439 |
| Feature and label arrays (MiB) | 24.0824 | 24.0824 |

Cache preparation includes input hashing, cache
construction where needed, and integrity validation.

The construction time is included in preparation time
and must not be added to it again.

All three caches were reused without recomputing MFCC.
All six cached feature and label files passed SHA-256
verification.

#### Interpretation and Limitations

The measured training-epoch speedups relative to the
historical uncached baseline are
26.88x after cache construction and
32.20x when reusing the cache.

The measured reduction in aggregate training data-loading
time is 99.76% for cache reuse.

These speedups exclude cache preparation and process
initialization.

No complete process wall time was recorded for the
historical uncached baseline. Therefore, an end-to-end
speedup against that baseline is not established.

Each configuration was measured once. Filesystem cache
conditions were not controlled and the separate effects
of disk I/O, MFCC extraction and initialization have
not been isolated.

No multi-exit training or research hypothesis validation
is claimed by this experiment.

#### Reproducibility and Evidence

Historical uncached execution commit:

08bb9cd2863b8cafe16f6e6f8ee1b07e1cb2e8dd

Cached experiment execution commit:

36d9403d2bccd139a8b228764c9225af200f1312

The historical training SHA is retained in the local
backup branch created before commit-history cleanup.
Historical execution hashes are not replaced by the
newly rewritten commit hashes.

Evidence directory:

pilot_logs/s02_mfcc_cache_seed42/

The directory contains 15 public evidence files.
The provenance manifest covers all 17 original files,
including two checkpoints retained locally.

Original SHA-256 hashes were verified before redaction.
Only local path fields in the two config files were
redacted. The cache arrays remain local.

### 10.16 Paired Low-Load Capacitor Saturation Experiment

#### Purpose and Configuration

This experiment addresses the saturation limitation
identified in Section 10.14 using a separate benchmark,
sim.benchmark_saturation, and the existing bounded
capacitor model.

| Parameter | Control | Saturation |
|---|---:|---:|
| Load power (uW) | 500 | 50 |
| Mean harvested power (uW) | 100 | 100 |
| Maximum effective harvest (uW) | 160 | 160 |
| Capacitance (uF) | 100 | 100 |
| V_on (V) | 3.0 | 3.0 |
| V_off (V) | 2.0 | 2.0 |
| V_max (V) | 3.3 | 3.3 |
| Harvesting efficiency | 0.8 | 0.8 |
| Mean dwell time (s) | 10 | 10 |
| Trace duration (s) | 60 | 60 |
| Time step (s) | 0.001 | 0.001 |
| Number of traces | 100 | 100 |
| Seeds | 42-141 | 42-141 |

Both configurations use identical T2 power traces,
identified by SHA-256 hashes of the sampled power arrays.

#### Results

| Metric | Control 500 uW | Saturation 50 uW |
|---|---:|---:|
| Simulated steps | 6000000 | 6000000 |
| Traces reaching V_max | 0 | 100 |
| Traces with spill | 0 | 100 |
| Saturation steps | 0 | 2966496 |
| Spill steps | 0 | 2966496 |
| Maximum voltage (V) | 3.00053329 | 3.30000000 |
| Effective harvest (mJ) | 462.68256000 | 462.68256000 |
| Consumed energy (mJ) | 451.05868000 | 219.24601000 |
| Final stored energy (mJ) | 11.62388000 | 23.70755000 |
| Spilled energy (mJ) | 0.00000000 | 219.72900000 |
| Spill fraction | 0.0000% | 47.4902% |
| Mean on_fraction | 0.150453 | 0.730847 |
| Maximum absolute trace residual (J) | 9.580878e-15 | 1.434161e-14 |
| Maximum step residual (J) | 3.252607e-19 | 3.252607e-19 |

Energy totals are aggregated across 100 simulator
runs per load configuration.

The control does not reach V_max or spill energy.
All 100 low-load traces reach V_max and spill energy.

The low-load configuration spends
49.44% of its simulated steps at V_max.

Spill fraction is relative to effective harvested
energy after applying eta.

#### Energy Conservation and Validation

Stored energy is independently calculated from
voltage relative to V_off.

At every step and over each complete trace:

Initial stored energy + effective harvested energy
= final stored energy + consumed energy + spilled energy.

Absolute tolerances are 1e-12 J per step and
1e-10 J per trace.

All 12 million simulated steps passed the checks.
All 200 cumulative trace energy balances were
independently recomputed from the saved logs.

All 25 capacitor and saturation regression tests passed,
including a constant-power analytical reference test.

#### Interpretation and Limitations

This experiment exercises V_max clipping and energy
spill that were inactive in the original high-load pilot.

It validates simulator behavior under the tested
conditions, not hardware behavior.

The increase in on_fraction results from lower load
power and does not demonstrate a policy improvement.

The parameters remain illustrative and uncalibrated.
No neural inference energy-efficiency or research
hypothesis validation is claimed.

The 60-second traces are development traces, not
held-out policy evaluation traces.

The recommendation of approximately ten mean dwell
times remains applicable to S03.

#### Reproducibility

Execution commit: 7dd681f97eee8a7359665eb1b0b257f49ff83ea1

Run from the repository root:

    python -m sim.benchmark_saturation --output-dir OUTPUT_DIR

Trace split: s02_pilot_dev.

Evidence directory: pilot_logs/s02_saturation_seed42/

All five original logs were verified using SHA-256.
Published logs preserve the original bytes.
The relative-path provenance manifest records their hashes.
