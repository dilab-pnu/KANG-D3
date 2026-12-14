<p align="center">
  <img src="docs/logo.png" width="112" alt="KANG-D3 Icon">
</p>

<h1 align="center">KANG-D3</h1>

<p align="center">
  <strong>Kernel-Accelerated, N-linear GPU DFT-D3 for LAMMPS and Python</strong>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.24855088"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24855088.svg" alt="DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--2.0-1E7A56.svg" alt="GPL-2.0 License"></a>
  <img src="https://img.shields.io/badge/Version-0.1.2-356996.svg" alt="Version 0.1.2">
  <img src="https://img.shields.io/badge/CUDA-11.8%2B%20%7C%2012.8-2B8C9E.svg" alt="CUDA 11.8+ | 12.8">
  <img src="https://img.shields.io/badge/Interfaces-LAMMPS%20%7C%20Python%20%7C%20ASE%20%7C%20C-356996.svg" alt="LAMMPS | Python | ASE | C">
</p>

- **K**ernel-**A**ccelerated: full real-space DFT-D3 evaluation in dedicated CUDA kernels with live dual-anchor autotuning
- **N**-linear **G**PU: neighbor-list-free spatial cell traversal keeping two-body GPU memory below 697 MiB (`mixed`) / 879 MiB (`fp64`) past one million atoms
- **Version**: `v0.1.2` (GNU GPL-2.0)

## Table of contents

- [How it works](#how-it-works)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
  - [Quick setup for conda environments (no root needed)](#quick-setup-for-conda-environments-no-root-needed)
  - [GPU architecture (`CMAKE_CUDA_ARCHITECTURES` / `CUDAARCHS`)](#gpu-architecture-cmake_cuda_architectures--cudaarchs)
  - [1. Python & ASE (`pip`, quickest start)](#1-python--ase-pip-quickest-start)
  - [2. LAMMPS from scratch (standalone `d3/kang`)](#2-lammps-from-scratch-standalone-d3kang)
  - [3. LAMMPS with an MLIP (MACE / Symmetrix-XL / Kokkos ML-IAP / SevenNet)](#3-lammps-with-an-mlip-mace--symmetrix-xl--kokkos-ml-iap--sevennet)
  - [4. Standalone C library (`libkangd3.so`)](#4-standalone-c-library-libkangd3so)
  - [Verification](#verification)
  - [Troubleshooting](#troubleshooting)
- [Usage](#usage)
- [Optimization](#optimization)
- [Accuracy](#accuracy)
- [Performance](#performance)
- [Python and C library](#python-and-c-library)
- [Development](#development)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)

## How it works

![KANG-D3 architecture, autotuning, and cross-GPU scaling](docs/fig1_architecture.png)

1. **Host spatial binning**: atoms are wrapped into the periodic box, sorted into uniform cubic cells (`order`, `cxyz`, `cell_start`), and stored with cell-relative coordinates so no `O(N N_neigh)` pair list is materialized.
2. **Pass 1 (`r_cut,CN`)**: evaluates fractional coordination numbers and normalizes Gaussian $C_6$ interpolation weights in `fp64`, factorizing $C_6^{ij} = \sum_a p_a(i) G_a(j, Z_i)$ into compact per-atom arrays so no per-pair exponentials or $C_6$ tables are stored.
3. **Pass 2 (`r_cut,2`)**: evaluates two-body energy, forces, virial, and $\partial E/\partial\mathrm{CN}$ on the fly across overlapping cells.
4. **Optional ATM pass (`three_body yes` / `atm=True`)**: evaluates three-body Axilrod-Teller-Muto (ATM) triplets in 128-thread shared-memory tiles using a bounded per-resident-block neighbor scratch buffer (capped at 2 GiB).
5. **Pass 3 (`r_cut,CN`)**: accumulates coordination-number chain-rule forces and virials.

Each atom is processed by 1 to 512 GPU threads (`tpa`) that reduce partial sums in `fp64` via deterministic, atomics-free binary trees (registers at `tpa = 1`, warp shuffles at `tpa = 2–32`, shared memory at `tpa = 64–512`).

## Features

- **Damping**: zero (`original`), Becke-Johnson (`bj`), modified zero / BJ (`zerom`, `bjm`; Smith et al., *J. Phys. Chem. Lett.* **7**, 2197, 2016)
- **Functionals**: all zero/BJ functionals from [dftd3-lib](https://github.com/dftbplus/dftd3-lib) plus the 8 D3M functionals (**PBE-D3(BJ) was benchmarked**)
- **Outputs**: two-body energy, forces, global and per-atom virial, per-atom energy, and forces-only mode (`energy=False` in Python; automatic on non-thermo LAMMPS steps)
- **Three-body ATM**: optional Axilrod-Teller-Muto dispersion (`three_body yes` / `atm=True`)
- **Boundary conditions**: orthogonal and triclinic boxes, periodic or non-periodic along each axis, and unit cells smaller than the cutoff

## Requirements

| Requirement | Notes / tested versions |
|---|---|
| OS | Linux (or Windows via WSL2) |
| NVIDIA GPU | compute capability >= 7.0 (tested on RTX A6000 `86`, RTX 4090 `89`, RTX PRO 6000 Blackwell `120`) |
| CUDA Toolkit (`nvcc`) | 12.8 / 13.0 (11.8+ supported) |
| C++17 compiler & CMake | GCC >= 9 (tested: GCC 12.1.1), CMake >= 3.18 |
| Python (for `kangd3` / ASE) | Python >= 3.9, `numpy >= 1.20` (`ase >= 3.22` optional) |
| LAMMPS (for `pair_style d3/kang`) | CMake build (`stable 30 Sep 2026` tested), `units metal`, `-D PKG_MOLECULE=ON` for `atom_style molecular` data files |

## Installation

Choose [Python & ASE](#1-python--ase-pip-quickest-start) or [LAMMPS](#2-lammps-from-scratch-standalone-d3kang).

**Typical install time**: compiling `libkangd3.so` and installing the Python package (`pip install .`) takes ~1–2 minutes on an 8-core workstation; building LAMMPS from scratch with `d3/kang` takes ~5–15 minutes depending on enabled packages and core count.

### Quick setup for conda environments (no root needed)

```bash
conda create -n kangd3 -c conda-forge python=3.11 numpy cmake ninja cxx-compiler ase -y
conda activate kangd3

# On HPC clusters, load your CUDA module or set CUDA_HOME:
module load cuda/12.8   # or: export CUDA_HOME=/usr/local/cuda; export PATH=$CUDA_HOME/bin:$PATH
nvcc --version
```

### GPU architecture (`CMAKE_CUDA_ARCHITECTURES` / `CUDAARCHS`)

When an NVIDIA GPU is attached, **KANG-D3 auto-detects the compute capability via `nvidia-smi`** during `pip install`, `cmake`, and `install.sh` builds. On GPU-less login nodes, pass `CUDAARCHS=<arch>` (or `-D CMAKE_CUDA_ARCHITECTURES=<arch>`):

| GPU family | Compute capability | Value |
|---|---|---|
| Volta (V100) | 7.0 | `70` |
| Turing (T4, RTX 2080 Ti) | 7.5 | `75` |
| Ampere (A100, A40) | 8.0 | `80` |
| Ampere (RTX 3090, RTX A6000) | 8.6 | `86` |
| Ada (RTX 4090, L40S) | 8.9 | `89` |
| Hopper (H100, H200) | 9.0 | `90` |
| Blackwell (B100/B200, RTX 50xx / PRO 6000) | 10.0 / 12.0 | `100` / `120` |

Multiple architectures can be combined in one binary, e.g. `"80;86;89;90"`.

### 1. Python & ASE (`pip`, quickest start)

```bash
git clone https://github.com/dilab-pnu/KANG-D3.git
cd KANG-D3
pip install .              # compiles libkangd3.so and installs kangd3 (add ".[ase]" for ASE)
```

Or directly from GitHub:

```bash
pip install "git+https://github.com/dilab-pnu/KANG-D3.git"
```

- **Cluster login node (no GPU attached)**: `CUDAARCHS=89 pip install --no-build-isolation ".[ase]"`
- **Editable install**: `pip install --no-build-isolation -e ".[ase]"`

### 2. LAMMPS from scratch (standalone `d3/kang`)

```bash
git clone --depth 1 https://github.com/lammps/lammps.git
git clone https://github.com/dilab-pnu/KANG-D3.git

bash KANG-D3/install.sh lammps     # copies src/* into lammps/src/ and updates lammps/cmake/CMakeLists.txt

cd lammps
cmake -S cmake -B build \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_CUDA_ARCHITECTURES=89 \
  -D PKG_MOLECULE=ON \
  -D BUILD_MPI=ON
cmake --build build -j 8
./build/lmp -h | grep d3/kang
```

Re-running `bash KANG-D3/install.sh /path/to/lammps` updates only changed files. Pass `KANGD3_FMAD=false` to disable `--fmad=true` on `pair_d3_kang.cu`.

### 3. LAMMPS with an MLIP (MACE / Symmetrix-XL / Kokkos ML-IAP / SevenNet)

Patch the LAMMPS source tree before running your MLIP/Kokkos build (`bash KANG-D3/install.sh /path/to/lammps`), build with `-D CMAKE_CUDA_ARCHITECTURES=<arch>` and `-D CMAKE_CXX_STANDARD=17` (or `20`), and combine via `pair_style hybrid/overlay` (see [examples/in.mlip_plus_d3.lmp](examples/in.mlip_plus_d3.lmp)).

### 4. Standalone C library (`libkangd3.so`)

```bash
cmake -S lib -B build-lib -D CMAKE_CUDA_ARCHITECTURES=89
cmake --build build-lib -j          # copies libkangd3.so into python/kangd3/
export PYTHONPATH=$PWD/python
```

### Verification

**Typical demo run time**: the Python water check below and `examples/in.d3_only.lmp` each finish in `< 1 s` on a single NVIDIA GPU (e.g. RTX 4090); the full validation suite (`python/tests/test_kangd3.py`) completes in ~10–30 s.

```bash
python3 -c '
import numpy as np
from kangd3 import D3
d3 = D3(damping="bj", functional="pbe", device="gpu")
r = d3.compute([8, 1, 1], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], pbc=False)
print("E (eV):", round(r["energy"], 6), "F max:", round(float(np.abs(r["forces"]).max()), 6))
'
```

Run the unit-test suite (`cpu` runs on host without a GPU):

```bash
pip install dftd3
python3 python/tests/test_kangd3.py cpu
python3 python/tests/test_kangd3.py gpu
```

Check LAMMPS with the bundled example:

```bash
cd examples
/path/to/lammps/build/lmp -in in.d3_only.lmp
```

### Troubleshooting

- **`nvcc not found` / `Could not find CUDAToolkit`**: load your CUDA module or set `CUDA_HOME` and add `$CUDA_HOME/bin` to `PATH`.
- **`could not auto-detect an NVIDIA GPU`**: pass `CUDAARCHS=<arch>` (for `pip install`) or `-D CMAKE_CUDA_ARCHITECTURES=<arch>` (for `cmake`).
- **`unsupported GNU version` from `nvcc`**: pass `CMAKE_ARGS="-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12"`.
- **`Unrecognized atom style 'molecular'`**: rebuild LAMMPS with `-D PKG_MOLECULE=ON`.
- **`libkangd3.so not found`**: run `pip install --no-build-isolation .` (or set `KANGD3_LIB=/path/to/libkangd3.so`).
- **`pair_style hybrid/overlay` fails with `zero`**: use `original` (not `zero`) for Grimme zero damping.

## Usage

```
pair_style d3/kang damping functional [keyword value ...]
pair_coeff * * element1 element2 ...      # one element per atom type
```

| Argument | Values | Default |
|---|---|---|
| `damping` | `bj`, `original` (zero), `bjm`, `zerom` | |
| `functional` | e.g. `pbe`, `pbe0`, `b3lyp`, `revpbe`, ... (lower case) | |
| `cutoff` | dispersion cutoff, Å | 50.2 (VASP `VDW_RADIUS`) |
| `cn_cutoff` | coordination-number cutoff, Å | 20.0 (VASP `VDW_CNRADIUS`) |
| `precision` | `fp32` (invokes **mixed** precision: cell-relative `fp32` pair math with `fp64` $C_6$ weights and `fp64` atomics-free reductions) or `fp64` (full double precision) | `fp32` (`mixed`) |
| `timing` | `yes` prints a per-stage GPU timing summary at the end | `no` |

Canonical benchmark unit cells are bundled in [examples/](examples/):

| File | Atoms | Cell (Å) | Types |
|---|---|---|---|
| `al_alkane.data` | 440 | 11.455 × 14.881 × 160.0 (124.3 Å vacuum) | 1 Al, 2 C, 3 H |
| `water.data` | 255 | 13.66 cube | 1 O, 2 H (85 H2O) |
| `hea.data` | 256 | 14.4 cube | 1 Cr, 2 Mn, 3 Fe, 4 Co, 5 Ni (`Cr52Mn51Fe51Co51Ni51`) |

## Optimization

All optimizations are enabled by default.

| Keyword | Values | Default |
|---|---|---|
| `kernel` | `auto` (tune threads per atom), `block` (128), `thread` (1) | `auto` |
| `threads_per_atom` | fixed value `1, 2, 4, ..., 512`; overrides `kernel` | |
| `cell` | cell width, Å | tuned with `kernel auto`, else `0.5 × max(cn_cutoff, 0.421637 × cutoff)` |
| `prune` | `yes`, `no`, `auto`: skip out-of-range cells (exact) | `auto` |
| `retune` | `yes`, `no`: re-tune on atom/offset shift (>10%) or timing drift (>15% after 500 calls) | `yes` |
| `math` | `fast`, `strict`: rational BJ polynomial without `sqrt` | `fast` |
| `three_body` | `yes`, `no`: enable three-body ATM term ($s_9 = 1$) | `no` |
| `rcut3` | ATM cutoff in Å (at most `cn_cutoff`) | `min(21.1670904, cn_cutoff)` |

### Cross-GPU autotuner parity

Evaluated against both the 60-point in-space oracle (`wfac` in `{0.25, 0.40, 0.50}`, `tpa` in `1..512`, `prune` off/on) and an expanded 80-point oracle (adding out-of-space `wfac = 0.20`) across all three structures (`results/v0.1.2/suite_e_oracle_*.tsv`):

| GPU (Architecture) | `mixed` (`T1–T7`, 21 cases) med / max | `fp64` (`T1–T5`, 15 cases) in-space / 80-pt max | `VdwMinBlocks` multi-cell speedup (`auto` / controlled) |
|---|---|---|---|
| RTX 4090 (Ada `sm_89`) | `1.002×` / `1.018×` (21/21 exact `tpa`) | `1.096×` / `1.128×` (med `1.012×` / `1.017×`) | `0.98–1.42×` / `1.25–1.50×` |
| RTX A6000 (Ampere `sm_86`) | `1.003×` / `1.068×` (20/21 exact `tpa`) | `1.040×` / `1.120×` (med `1.010×` / `1.033×`) | `0.86–1.18×` / `0.97–1.40×` |
| RTX PRO 6000 BW (Blackwell `sm_120`) | `1.001×` / `1.031×` (20/21 exact `tpa`) | `1.028×` / `1.142×` (med `1.014×` / `1.017×`) | `1.13–1.61×` / `1.27–1.71×` |

## Accuracy

- **Unit tests (`test/run_tests.py`, `python/tests/test_kangd3.py`)**: CPU `fp64` build matches [simple-dftd3](https://github.com/dftd3/simple-dftd3) to `4e-15` (energy), `4e-12` (forces), and `3e-12` (virial) with matched Bohr-to-Å constants.
- **System-scale parity (`results/v0.1.2/suite_b_d3cmp.tsv`, `suite_c_python_atm.tsv`)** at `cutoff = 50.2021628` Å, `cn_cutoff = 21.1670904` Å:
  - **Two-body `mixed` vs. `fp64`** (`T1–T8`, up to 1,048,576 atoms): `<= 7.49e-8` eV/atom (energy), `<= 1.08e-7` eV/Å (max componentwise force).
  - **Two-body `fp64` vs. `simple-dftd3`** (`T1–T4`, 12 cases): `<= 1.63e-9` eV/atom, `<= 1.41e-8` eV/Å *(difference reflects `AU_TO_ANG = 0.52917726` vs. CODATA `0.52917721090449243`)*.
  - **Three-body ATM `mixed` vs. `fp64`** (`T1–T4`, all 12 cases): `<= 4.89e-8` eV/atom, `<= 1.11e-7` eV/Å (`fp64` vs. `simple-dftd3`: `<= 1.06e-8` eV/atom, `<= 1.26e-8` eV/Å).

## Performance

All `v0.1.2` benchmarks ([contrib/bench_v010/](contrib/bench_v010/), raw tables in [results/v0.1.2/](results/v0.1.2/), with unaffected `T2–T8`/Suite D rows from [results/v0.1.1/](results/v0.1.1/) and unchanged third-party baselines from [results/v0.1.0/](results/v0.1.0/)) evaluate PBE-D3(BJ) (`cutoff = 50.2021628` Å, `cn_cutoff = 21.1670904` Å) on an NVIDIA RTX 4090 (24 GB).

### Two-body throughput & GPU memory (`T1–T8`, up to 1.05M atoms)

![Benchmark systems and LAMMPS two-body throughput](docs/fig2_lammps.png)

![Peak GPU memory and maximum system reach](docs/fig3_memory_reach.png)

| Method & precision | Interface | `T8` (`al_alkane` / `water` / `hea`, ms) | Max atoms (`<= 1 s` / completed) | Peak VRAM (MiB) |
|---|---|---|---|---|
| **KANG-D3 (`mixed`)** | LAMMPS | **204 / 377 / 432** | **1,048,576** | **397–697** |
| **KANG-D3 (`fp64`)** | LAMMPS | 3,054 / 6,580 / 6,170 | 131,072 / 1,048,576 | 397–879 |
| SevenNet GPU (`mixed`) | LAMMPS | error (`T5`) | 16,384 | 523–2,059 |
| MarcD3 Kokkos (`fp32`) | LAMMPS | OOM (`T6–T7`) | 112,640 | 515–12,401 |
| **KANG-D3 (`mixed`)** | Python | **236 / 435 / 490** | **1,048,576** | **397–697** |
| LASP-D3 (`fp32`) | Python | 15,999 / 61,059 / 80,164 | 16,384 / 1,048,576 | 439–517 |
| Symmetrix-XL v0.2.0 (`fp32`) | Python | OOM (`T4–T5`) | 15,840 | 957–21,969 |

### Three-body ATM (`T1–T6`) & coupled MACE-MPA-0 300 K NVE MD (`T1–T6`)

![Three-body ATM scaling and r_cut,3 sensitivity](docs/fig5_atm.png)

![MACE-MPA-0 coupling overhead](docs/fig6_mace.png)

- **Three-body ATM (`r_cut,3 = 21.17` Å, `T1–T6`)**: completes `T6` (112,640–131,072 atoms) in `2.10–5.26 s/step` (LAMMPS) and `2.89–7.05 s/call` (Python) within `437–607 MiB` VRAM (`107–253×` faster than `LASP-D3 ATM fp32`, `60–77×` faster in `fp64` than 6-thread `simple-dftd3`); single-anchor ATM autotuning allows all three systems to complete through `T4` (`15,840–16,384` atoms) in `fp64`.
- **Coupled MACE-MPA-0 MD (`Symmetrix v0.1.2`, `fp32`, 300 K NVE, `T1–T6`)**: adding two-body `mixed` `d3/kang` adds `+11.9% to +13.9%` step time at `T6` (`+11.9% to +33.5%` across `T1–T6`) and `0–70 MiB` VRAM on top of the `8.7–11.1 GiB` MLIP footprint; adding `2B + ATM` takes `2.25–5.29 s/step` at `T6` (`7.0–14.2×` total multiplier vs. MACE alone).

## Python and C library

```python
from kangd3 import D3, KangD3Calculator

d3 = D3(damping="bj", functional="pbe")              # same keywords as the pair style
r = d3.compute(numbers, positions, cell, pbc=True)   # Angstrom in
r["energy"], r["forces"], r["stress"]                # eV, eV/A, eV/A^3 (ASE order)

# Optional: forces-only two-body evaluation, or enable three-body ATM
f_only = d3.compute(numbers, positions, cell, pbc=True, energy=False)
d3_atm = D3(damping="bj", functional="pbe", atm=True, rcut3=20.0)

atoms.calc = KangD3Calculator(functional="pbe")      # ASE calculator (pass atm=True if needed)
```

The C API is declared in [lib/kangd3.h](lib/kangd3.h).

## Development

### Tests

```bash
pip install dftd3 numpy
cd test && python3 run_tests.py
```

### Repository layout

```
src/                  LAMMPS pair style (pair_d3_kang.*), CUDA engine (d3_kang_gpu.cuh), core (d3_kang_core.h), parameter tables
lib/                  standalone C API shared library (libkangd3.so) and CMakeLists.txt
python/               Python package kangd3 (ctypes, ASE calculator) and tests
pyproject.toml        PEP 517 metadata for pip install (v0.1.2)
setup.py              CMake-driven setuptools extension builder
install.sh            patch a LAMMPS source tree with pair_style d3/kang
docs/                 architecture and v0.1.2 benchmark figures
examples/             LAMMPS inputs and canonical benchmark unit cells (al_alkane.data, water.data, hea.data)
test/                 CPU and GPU unit tests against simple-dftd3
tools/                parameter generators and validation helpers
results/v0.1.2/       raw v0.1.2 benchmark TSV tables (Suites A-E; v0.1.0 and v0.1.1 preserved under results/)
contrib/bench_v010/   unified benchmark reproduction scripts (v0.1.0–v0.1.2)
contrib/slurm/        example SLURM build and validation scripts
```

## Limitations

- Single MPI rank and single GPU (no multi-GPU domain decomposition).
- Optional three-body ATM term (`three_body yes` / `atm=True`); no higher-order many-body dispersion terms.
- `units metal` only in LAMMPS.
- Non-periodic boundaries in LAMMPS, Python, and the C API automatically enclose atom coordinates along non-periodic box directions (including triclinic cells).

## Citation

See [CITATION.cff](CITATION.cff). Zenodo concept DOI (all versions, resolving to latest release `v0.1.2`): https://doi.org/10.5281/zenodo.24855088 (initial `v0.1.0`: https://doi.org/10.5281/zenodo.24855089). Please also cite the DFT-D3 papers:
S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**, 154104 (2010);
S. Grimme, S. Ehrlich, L. Goerigk, *J. Comput. Chem.* **32**, 1456 (2011).

## License

GNU General Public License, version 2 ([LICENSE](LICENSE)), the license of LAMMPS.
Authors: Huiyeol Lee (polar2251@pusan.ac.kr), Un Hwan Lee, and Joonhee Kang (Pusan National University).
