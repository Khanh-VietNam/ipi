# Compute Inventory: Hardware and Software Environment

_Last local hardware and software check: 2026-11-29_

_Last inventory update: 2026-12-02_

## 1. Local Hardware

| Component | Specification | Verification |
|---|---|---|
| CPU | Intel(R) Core(TM) 5 210H | Verified |
| CPU cores | 8 | Verified |
| Logical processors | 12 | Verified |
| Discrete GPU | NVIDIA GeForce RTX 4050 Laptop GPU | Verified |
| GPU memory | 6141 MiB (approximately 6 GiB) | Verified |
| Integrated GPU | Intel(R) Graphics | Previously verified |
| System RAM | 15.61 GiB reported by Windows | Verified |
| Operating system | Windows 11 Home Single Language | Verified |
| Windows version | 10.0.26300 | Verified |
| Windows build | 26300 | Verified |

## 2. GPU Drivers and CUDA

| Component | Version / Status |
|---|---|
| NVIDIA driver | 561.00 |
| NVIDIA-SMI | 561.00 |
| NVIDIA Windows driver | 32.0.15.6100 (previously recorded) |
| Intel graphics driver | 32.0.101.7076 (previously recorded) |
| Driver-supported CUDA version | 12.6 |
| GPU driver model | WDDM |
| CUDA Toolkit | Not verified |
| CUDA compiler (nvcc) | Not verified |

The CUDA version displayed by NVIDIA-SMI indicates
driver compatibility and does not confirm that the
CUDA Toolkit is installed.

## 3. Local Python Environment

| Component | Version / Status |
|---|---|
| Python | 3.13.14 |
| Python Launcher (py) | Not available in PATH |
| PyTorch | Not installed in the tested interpreter |
| TorchAudio | Not installed in the tested interpreter |
| NumPy | Not installed in the tested interpreter |
| Pytest | Not installed in the tested interpreter |
| CUDA-enabled PyTorch installation | PENDING |
| PyTorch CUDA runtime verification | PENDING |
| PyTorch GPU availability | PENDING |

Package availability was checked using the Python
interpreter invoked in Windows PowerShell on 2026-11-29.

The NVIDIA GPU is detected successfully.

GPU acceleration through PyTorch remains untested.
CUDA-enabled PyTorch setup and GPU execution
verification will be performed when research experiments begin,
as instructed by the advisor on 2026-12-02.

## 4. GitHub Actions CI Environment

Previously recorded CI configuration:

| Component | Version / Status |
|---|---|
| Runner | Ubuntu |
| Python | 3.11 |
| PyTorch | 2.5.1 (CPU) |
| TorchAudio | 2.5.1 (CPU) |
| NumPy | 1.26.4 |
| Pytest | Exact version not recorded |
| Execution device | CPU |

### 4.1 Previous Verification

Previously reported test result (2026-11-23):

- Passed: 40
- Skipped: 1
- Failed: 0

CI evidence:

https://github.com/stevenhuynh87/baokhanh-TinyML/actions/runs/45164199546

Previous real Speech Commands v0.02 verification:

https://github.com/stevenhuynh87/baokhanh-TinyML/actions/runs/45056285634

### 4.2 Latest Verification (2026-11-30)

Branch: `s01-gsc-verification`

Commit: `178b463`

Pull request: #30

Pytest results:

| Metric | Result |
|---|---|
| Passed | 46 |
| Skipped | 1 |
| Failed | 0 |
| Workflow status | Success |

Pytest evidence:

https://github.com/stevenhuynh87/baokhanh-TinyML/actions/runs/46405047421/job/141801120518?pr=30

Real Speech Commands v0.02 verification:

| Metric | Result |
|---|---|
| Passed | 14 |
| Skipped | 0 |
| Failed | 0 |
| Workflow status | Success |

Official dataset split verification:

| Split | Actual | Expected | Status |
|---|---:|---:|---|
| Train | 84843 | 84843 | PASS |
| Validation | 9981 | 9981 | PASS |
| Test | 11005 | 11005 | PASS |

Real dataset verification evidence:

https://github.com/stevenhuynh87/baokhanh-TinyML/actions/runs/46405721396

These results were obtained on the GSC verification
branch, not through local GPU execution.

Local GPU execution and CPU-based CI are separate
environments and must be evaluated independently.

## 5. Verification Commands

### CPU

```powershell
Get-CimInstance Win32_Processor |
Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
```

### System RAM

```powershell
Get-CimInstance Win32_ComputerSystem |
Select-Object @{Name="RAM_GiB";Expression={[math]::Round($_.TotalPhysicalMemory/1GB,2)}}
```

### Windows

```powershell
Get-CimInstance Win32_OperatingSystem |
Select-Object Caption, Version, BuildNumber
```

### GPU, Driver and CUDA

```powershell
nvidia-smi
```

### Python

```powershell
python --version
```

### Python Packages

```powershell
python -m pip show torch torchaudio numpy pytest
```

### PyTorch GPU Availability

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU available:', torch.cuda.is_available())"
```

### CUDA Toolkit

```powershell
nvcc --version
```

The PyTorch and CUDA Toolkit verification commands
are provided for subsequent environment checks.
Successful execution has not yet been confirmed.

## 6. University Computing Resources

**Status: CLOSED — NOT REQUIRED**

According to the advisor's feedback on 2026-12-02,
university GPU resources are not required for this research.
Development and planned GPU experiments will use the personal laptop.
Automated testing will continue through GitHub Actions.

**Không dùng GPU trường, dùng GPU cá nhân.**

| Item | Specification / Status |
|---|---|
| University GPU | NOT USED |
| University computing inventory | NOT REQUIRED |
| University GPU access and permissions | NOT REQUIRED |
| Personal GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| Personal GPU memory | 6141 MiB (approximately 6 GiB) |
| CUDA-enabled PyTorch execution | PENDING — when experiments begin |

University hardware has not been accessed or verified.
No university hardware specifications are assumed.
The university computing resource verification task is closed
following the advisor's instruction.

### 6.1 Personal GPU Constraints and Experiment Plan

The available GPU memory of approximately 6 GiB is a real
resource constraint for local experiments. Model size and batch
size must be selected according to the available GPU memory.

When research experiments begin, record the following:

| Item | Current status |
|---|---|
| PyTorch version | PENDING |
| PyTorch CUDA runtime version | PENDING |
| GPU availability and successful execution | PENDING |
| Model size (parameter count and model storage size) | PENDING — to be measured |
| Successfully tested batch size | PENDING — to be measured |
| Peak GPU memory usage | PENDING — to be measured |

No model size, batch size or GPU experiment result is claimed
before actual execution and measurement.

## 7. Remaining Tasks

### Local Computing Environment (When Experiments Begin)

- [ ] Set up an isolated Python environment for research.
- [ ] Install compatible PyTorch and TorchAudio versions.
- [ ] Install and verify CUDA-enabled PyTorch.
- [ ] Verify PyTorch GPU availability and execution.
- [ ] Record exact package versions and CUDA runtime version for reproducibility.
- [ ] Confirm CUDA Toolkit availability if required.
- [ ] Record the model size and batch size successfully tested on the personal GPU.
- [ ] Record peak GPU memory usage and respect the approximately 6 GiB VRAM limit.

### University Computing Environment

- [x] Close the university GPU verification task following the advisor's instruction on 2026-12-02: university GPU resources will not be used.

Local CUDA-enabled PyTorch setup and experimental measurements
remain pending until research experiments begin.

## 8. Summary

The personal laptop CPU, GPU, memory, operating
system, NVIDIA driver and driver-supported CUDA
version have been recorded.

The local machine has an NVIDIA RTX 4050 Laptop GPU
with approximately 6 GiB of GPU memory. This is the
GPU selected for planned local research experiments.

The CPU-based GitHub Actions tests and real Speech
Commands v0.02 verification completed successfully
on commit `178b463` in PR #30.

Local GPU-enabled PyTorch execution remains pending
until research experiments begin. Model size, batch size
and peak GPU memory usage will be recorded from actual runs.

Following the advisor's instruction on 2026-12-02,
university GPU resources will not be used and university
computing resource verification is no longer required.

| Environment | Status |
|---|---|
| Local hardware inventory | VERIFIED |
| NVIDIA GPU detection | VERIFIED |
| CPU-based GitHub Actions CI | VERIFIED |
| Real GSC dataset verification | PASS |
| Local Python environment setup | PENDING — when experiments begin |
| Local PyTorch CUDA execution | PENDING — when experiments begin |
| Model size and batch size | PENDING — actual experimental measurements |
| Peak GPU memory usage | PENDING — actual experimental measurements |
| University computing inventory | CLOSED — NOT REQUIRED |
| University GPU access | NOT REQUIRED |

The inventory will be updated with verified software versions
and actual experimental measurements when GPU experiments begin.
