# Compute Inventory: Hardware and Software Environment

_Last local hardware and software check: 2026-11-29_

_Last inventory update: 2026-11-30_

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
verification are deferred to a subsequent sprint.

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

**Status: PENDING**

As of 2026-11-30, development is being conducted
using a personal laptop, with automated testing
performed through GitHub Actions.

University computing resources have not yet been
accessed or verified.

| Item | Specification / Status |
|---|---|
| University CPU model | PENDING |
| CPU core count | PENDING |
| System RAM | PENDING |
| GPU model | PENDING |
| Number of GPUs | PENDING |
| VRAM per GPU | PENDING |
| Total available GPU memory | PENDING |
| Operating system | PENDING |
| GPU driver and CUDA version | PENDING |
| Access method | PENDING |
| GPU access permission | PENDING |
| Shared GPU usage policy | PENDING |
| GPU availability and scheduling | PENDING |

### 6.1 Verification Plan

After university computing access is available:

1. Confirm the GPU access procedure with the advisor
   or laboratory administrator.
2. Confirm account permissions and shared GPU policies.
3. Record GPU model, GPU count, VRAM and driver details
   using `nvidia-smi`.
4. Record CPU, RAM and operating system information.
5. Verify Python, PyTorch and CUDA compatibility.
6. Record available computing resources before
   planning large-scale research experiments.

No unverified university hardware specifications
are assumed in this inventory.

## 7. Remaining Tasks

### Local Computing Environment

- [ ] Set up an isolated Python environment for research.
- [ ] Install compatible PyTorch and TorchAudio versions.
- [ ] Install and verify CUDA-enabled PyTorch.
- [ ] Verify PyTorch GPU availability and execution.
- [ ] Record exact package versions for reproducibility.
- [ ] Confirm CUDA Toolkit availability if required.

### University Computing Environment

- [ ] Confirm university GPU access procedure.
- [ ] Obtain or confirm computing access permission.
- [ ] Verify university CPU, RAM and GPU specifications.
- [ ] Record GPU count and VRAM per GPU.
- [ ] Confirm shared GPU usage and scheduling policies.
- [ ] Update the inventory with verified information.

Local CUDA-enabled PyTorch setup remains pending
and is deferred to a subsequent sprint.

## 8. Summary

The personal laptop CPU, GPU, memory, operating
system, NVIDIA driver and driver-supported CUDA
version have been recorded.

The local machine has an NVIDIA RTX 4050 Laptop GPU
with approximately 6 GiB of GPU memory.

The CPU-based GitHub Actions tests and real Speech
Commands v0.02 verification completed successfully
on commit `178b463` in PR #30.

Local GPU-enabled PyTorch execution remains pending.

University computing resources and access policies
remain pending verification.

| Environment | Status |
|---|---|
| Local hardware inventory | VERIFIED |
| NVIDIA GPU detection | VERIFIED |
| CPU-based GitHub Actions CI | VERIFIED |
| Real GSC dataset verification | PASS |
| Local Python environment setup | PENDING |
| Local PyTorch CUDA execution | PENDING |
| University computing inventory | PENDING |
| University GPU access | PENDING |

The inventory will be updated when additional
computing resources become accessible and verified.
