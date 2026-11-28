# Compute Inventory: Hardware and Software Environment

_Last checked: 2026-11-29 (Windows local machine)_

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
| PyTorch | Not installed |
| TorchAudio | Not installed |
| NumPy | Not installed |
| Pytest | Not installed |
| PyTorch CUDA runtime | Not verified |
| PyTorch GPU availability | Not verified |

Package availability was checked using the Python
interpreter invoked in Windows PowerShell.

The NVIDIA GPU is detected successfully.
GPU acceleration through PyTorch remains untested.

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

Previously reported test result (2026-11-23):

- Passed: 40
- Skipped: 1
- Failed: 0

CI evidence:

https://github.com/stevenhuynh87/baokhanh-TinyML/actions/runs/45164199546

Real Speech Commands v0.02 verification:

https://github.com/stevenhuynh87/baokhanh-TinyML/actions/runs/45056285634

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

## 6. Remaining Tasks

- Set up an isolated Python environment for research.
- Install compatible PyTorch and TorchAudio versions.
- Verify the PyTorch CUDA runtime and GPU availability.
- Record exact package versions for reproducibility.
- Confirm CUDA Toolkit availability if required.

## 7. Summary

The local CPU, GPU, memory, operating system,
NVIDIA driver and driver-supported CUDA version
have been recorded.

The local machine has an NVIDIA RTX 4050 Laptop GPU
with approximately 6 GiB of GPU memory.

Local GPU-enabled PyTorch execution remains pending.

**Status:** Hardware inventory verified.
Local software environment setup pending.
