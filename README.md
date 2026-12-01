# KANG-D3

**Kernel-Accelerated, N-linear GPU DFT-D3 for LAMMPS and Python**

- **K**ernel-**A**ccelerated: whole calculation in dedicated CUDA kernels; kernel variant and threads per atom chosen by timing
- **N**-linear **G**PU: work and two-body GPU memory grow linearly with the number of atoms N

[한국어 README](README.ko.md)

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

![Data flow of one call](docs/workflow.png)

Data flow of one call. The figure draws steps 2 and 3 below as one box (pass 1).

1. Host: atoms are wrapped into the box, binned into cells and sorted by cell; the list of
   neighboring cell offsets is built once per call from interval bounds (exact for triclinic
   boxes and boxes smaller than the cutoff). The cell list is traversed on the fly, so no pair
   table and no neighbor list is kept in memory.
2. GPU pass 1: coordination numbers.
3. GPU pass 2: per atom, the Gaussian C6 interpolation weights over the reference CNs are
   normalized (in double). Because the weight of a reference pair is a product of one factor
   per atom, C6<sub>ij</sub> = Σ<sub>a</sub> p<sub>a</sub>(i) G<sub>a</sub>(j, type<sub>i</sub>)
   with per-atom vectors p and G. No C6 table per pair is needed, and per pair only a short
   dot product remains (no exponentials per pair).
4. GPU pass 3: two-body energy, forces, virial and dE/dCN.
5. Optional GPU three-body pass (`three_body yes` in LAMMPS, `atm=True` in Python): tiled shared-memory
   Axilrod-Teller-Muto (ATM) triplet dispersion and CN-chain derivatives, also without atomics.
6. GPU pass 4: forces and virial from the CN dependence of C6.

Each atom is handled by a group of 1 to 512 GPU threads that split its neighboring cells and
reduce in shared memory in a fixed order. Each ordered pair is visited from both atoms, so every
atom writes only its own results; no atomic operations are needed, and for a given group size the
results are deterministic.

## Features

- Damping: zero, Becke-Johnson, modified zero / BJ (Smith et al., *J. Phys. Chem. Lett.* 2016, 7, 2197)
- Functionals from Grimme's [dftd3-lib](https://github.com/dftbplus/dftd3-lib): all for zero and BJ, the 8 of the D3M paper for modified. **Only PBE was benchmarked.**
- Two-body energy, forces, virial (global and per atom), per-atom energy, plus optional forces-only mode (`energy=False` in Python)
- Optional three-body Axilrod-Teller-Muto (ATM) term (`three_body yes` / `atm=True`)
- Orthogonal and triclinic boxes, periodic or non-periodic along each axis, boxes smaller than the cutoff

## Requirements

| Requirement | Notes / tested versions |
|---|---|
| OS | Linux (or Windows via WSL2) |
| NVIDIA GPU | compute capability >= 7.0 (Volta or newer; tested on RTX A6000 `86`, RTX 4090 `89`, RTX PRO 6000 Blackwell `120`) |
| CUDA Toolkit (`nvcc`) | 12.8 / 13.0 (11.8+ supported) |
| C++17 compiler & CMake | GCC >= 9 (tested: GCC 12.1.1), CMake >= 3.18 |
| Python (for `kangd3` / ASE) | Python >= 3.8, `numpy >= 1.20` (`ase >= 3.22` optional) |
| LAMMPS (for `pair_style d3/kang`) | CMake build (`stable 30 Sep 2026` tested), `units metal`, `-D PKG_MOLECULE=ON` if reading `atom_style molecular` data files |

## Installation

Choose the option you need: [Python & ASE](#1-python--ase-pip-quickest-start) or [LAMMPS](#2-lammps-from-scratch-standalone-d3kang).

### Quick setup for conda environments (no root needed)

If your system lacks CMake >= 3.18 or a recent C++ compiler, create a self-contained user environment first and make sure `nvcc` is on `PATH`:

```bash
conda create -n kangd3 -c conda-forge python=3.11 numpy cmake ninja cxx-compiler ase -y
conda activate kangd3

# On HPC clusters, load your CUDA module or set CUDA_HOME:
module load cuda/12.8   # or: export CUDA_HOME=/usr/local/cuda; export PATH=$CUDA_HOME/bin:$PATH
nvcc --version
```

### GPU architecture (`CMAKE_CUDA_ARCHITECTURES` / `CUDAARCHS`)

On machines with an NVIDIA GPU attached, **KANG-D3 auto-detects the compute capability via `nvidia-smi`** during `pip install`, `cmake`, and `install.sh` builds.

On **GPU-less login nodes**, `nvidia-smi` cannot detect a GPU, so specify the target compute architecture explicitly using `CUDAARCHS=<arch>` (or `KANGD3_CUDA_ARCH=<arch>`, or `-D CMAKE_CUDA_ARCHITECTURES=<arch>`):

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv   # e.g. 8.9 -> 89
```

| GPU family | Compute capability | Value to pass |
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

On a machine with an NVIDIA GPU and `nvcc`:

```bash
git clone https://github.com/polar2251/KANG-D3.git
cd KANG-D3
pip install .              # compiles libkangd3.so and installs kangd3 (add ".[ase]" for ASE)
```

Or install directly from GitHub without cloning manually:

```bash
pip install "git+https://github.com/polar2251/KANG-D3.git"
```

Common variations:

- **Cluster login node (no GPU attached)**: set `CUDAARCHS` and pass `--no-build-isolation` if using an existing conda environment:
  ```bash
  CUDAARCHS=89 pip install --no-build-isolation ".[ase]"
  ```
- **Editable install for development**:
  ```bash
  pip install --no-build-isolation -e ".[ase]"
  ```

### 2. LAMMPS from scratch (standalone `d3/kang`)

```bash
git clone --depth 1 https://github.com/lammps/lammps.git
git clone https://github.com/polar2251/KANG-D3.git

bash KANG-D3/install.sh lammps     # copies src/* into lammps/src/ and updates lammps/cmake/CMakeLists.txt

cd lammps
cmake -S cmake -B build \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_CUDA_ARCHITECTURES=89 \
  -D PKG_MOLECULE=ON \
  -D BUILD_MPI=ON                  # omit or set OFF if building without MPI
cmake --build build -j 8
./build/lmp -h | grep d3/kang      # confirms d3/kang is compiled in
```

`install.sh` copies `src/*` into `lammps/src/`, backs up `lammps/cmake/CMakeLists.txt` to `CMakeLists.txt.bak_kangd3`, and handles three CMake layouts automatically:

- **Plain LAMMPS**: appends a `# KANG-D3 pair d3/kang` block enabling CUDA and adding `pair_d3_kang.cu`.
- **SevenNet GPU D3 present (`# SevenNet GPU D3`)**: adds `pair_d3_kang.cu` after the SevenNet block without duplicating CUDA setup.
- **Patched `file(GLOB ... *.cu)` tree**: skips redundant CMake edits (`src/*.cu` is already compiled).

Re-running `bash KANG-D3/install.sh /path/to/lammps` updates only changed files. Pass `KANGD3_FMAD=false bash KANG-D3/install.sh ...` to disable `--fmad=true` on `pair_d3_kang.cu`.

### 3. LAMMPS with an MLIP (MACE / Symmetrix-XL / Kokkos ML-IAP / SevenNet)

Patch the LAMMPS source tree **before** running your MLIP/Kokkos build:

```bash
bash KANG-D3/install.sh /path/to/lammps
```

Then configure and build LAMMPS with your usual MLIP CMake flags (passing `-D CMAKE_CUDA_ARCHITECTURES=<arch>` and `-D CMAKE_CXX_STANDARD=17` or `20`). In LAMMPS input scripts, combine them via `pair_style hybrid/overlay` (see [examples/in.mlip_plus_d3.lmp](examples/in.mlip_plus_d3.lmp)).

### 4. Standalone C library (`libkangd3.so`)

If you prefer building without `pip` (for C/C++ integration or `PYTHONPATH` usage):

```bash
cmake -S lib -B build-lib -D CMAKE_CUDA_ARCHITECTURES=89   # omit arch flag if nvidia-smi is available
cmake --build build-lib -j                                # copies libkangd3.so into python/kangd3/
export PYTHONPATH=$PWD/python
```

To install the header (`lib/kangd3.h`) and shared library system-wide or into a prefix:

```bash
cmake --install build-lib --prefix /your/install/prefix
```

### Verification

Check Python (`pip`-installed or with `PYTHONPATH=$PWD/python`):

```bash
python3 -c '
import numpy as np
from kangd3 import D3
d3 = D3(damping="bj", functional="pbe", device="gpu")
r = d3.compute([8, 1, 1], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], pbc=False)
print("E (eV):", r["energy"], "F max:", np.abs(r["forces"]).max())
'
```

Run the full validation suite (`cpu` runs on host without a GPU; `gpu` tests all kernel variants and `threads_per_atom` settings):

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

- **`nvcc not found` / `Could not find CUDAToolkit`**: load your CUDA module or set `export CUDA_HOME=/path/to/cuda` and `export PATH=$CUDA_HOME/bin:$PATH`.
- **`could not auto-detect an NVIDIA GPU`**: you are building on a CPU-only login node; pass `CUDAARCHS=89` (for `pip install`) or `-D CMAKE_CUDA_ARCHITECTURES=89` (for `cmake`), replacing `89` with your target GPU architecture.
- **`unsupported GNU version` from `nvcc`**: pass a compatible host compiler via `CMAKE_ARGS="-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12"` (or `-D CMAKE_CUDA_HOST_COMPILER=...` to `cmake`).
- **`Unrecognized atom style 'molecular'` on `examples/*.lmp`**: rebuild LAMMPS with `-D PKG_MOLECULE=ON`.
- **`libkangd3.so not found`**: run `pip install --no-build-isolation .` (or `cmake --build build-lib -j`), or point `export KANGD3_LIB=/path/to/libkangd3.so`.
- **`pair_style hybrid/overlay` fails with `zero`**: use `original` (not `zero`) for Grimme zero damping.

## Usage

```
pair_style d3/kang damping functional [keyword value ...]
pair_coeff * * element1 element2 ...      # one element per atom type
```

| argument | values | default |
|---|---|---|
| `damping` | `bj`, `original` (zero), `bjm`, `zerom` (modified) | |
| `functional` | e.g. `pbe`, `pbe0`, `b3lyp`, `revpbe`, ... (lower case) | |
| `cutoff` | dispersion cutoff, Å | 50.2 (VASP `VDW_RADIUS`) |
| `cn_cutoff` | coordination-number cutoff, Å | 20.0 (VASP `VDW_CNRADIUS`) |
| `precision` | `fp32` (strictly mixed precision: C6 interpolation weights and sums in double) or `fp64` | `fp32` |
| `timing` | `yes` prints a per-stage GPU timing summary at the end | `no` |

The damping is called `original` rather than `zero` because `zero` is a LAMMPS pair style
name and would split the argument list of `pair_style hybrid`.

See [examples/](examples/). It holds three smallest cells of the benchmark structures (replicate them for larger systems):

| File | Atoms | Cell (Å) | Types |
|---|---|---|---|
| `slab_pe.data` | 440 | 11.455 × 14.881 × 160 | 1 Al, 2 C, 3 H (Al(111) 6 layers = molecule 0, fixed in MD; amorphous polyethylene on top) |
| `water85.data` | 255 | 13.66 cube | 1 O, 2 H (85 H2O, 0.997 g/cc) |
| `hea_fcc_n4_256.data` | 256 | 14.4 cube | 1 Cr, 2 Mn, 3 Fe, 4 Co, 5 Ni (fcc, a = 3.60 Å) |

## Optimization

All optimizations are on by default. Recommended: leave them all on.
Switch them off only for tests or benchmarks.

| keyword | values | default |
|---|---|---|
| `kernel` | `auto` (tune threads per atom), `block` (128), `thread` (1) | `auto` |
| `threads_per_atom` | fixed value, 1, 2, 4, ..., 512; overrides `kernel` | |
| `cell` | cell width, Å | tuned with `kernel auto`, else 0.5 × `cn_cutoff` |
| `prune` | `yes`, `no`, `auto`: skip cells out of range (same results) | `auto` |
| `retune` | `yes`, `no`: measure again when the speed drifts | `yes` |
| `math` | `fast`, `strict`: BJ term without sqrt (last digits of fp32) | `fast` |
| `three_body` | `yes`, `no`: add the three-body (Axilrod-Teller-Muto) term, s9 = 1 | `no` |
| `rcut3` | ATM cutoff in Angstrom, at most `cn_cutoff` | `min(21.1670904, cn_cutoff)` = 20.0 |

### Automatic tuning

`kernel auto` times candidates on the first calls and keeps the fastest.

| setting | candidates |
|---|---|
| threads per atom (and kernel variant) | GPU-filling value and ÷4 … ×1 (1 to 512) |
| cell width | 0.5, 0.4, 0.25 × `cn_cutoff` |
| pruning of out-of-range cells | on, off |
| measure again | time per call drifts by more than 15 % |

- 4 calls per candidate, the first is not counted (about 21 to 36 calls after warm-up)
- Early calls use different thread counts; results differ in the last bits of fp32
- Drift: moving average against its value after call 50, checked from call 500
- `kernel block|thread` or `threads_per_atom` switches the tuning off
- The choice is printed at the end of the run

Best threads per atom found:

| atoms | threads per atom |
|---|---|
| 108 | 512 |
| 1,000 to 4,000 | 64 to 128 |
| 16,000 to 50,000 | 2 to 4 |
| above 60,000 | 1 |

Cross-architecture sweeps on NVIDIA RTX A6000 (`sm_86`) and RTX PRO 6000 Blackwell (`sm_120`) confirmed that the autotuning candidate set and single-precision occupancy caps tuned on RTX 4090 (`sm_89`) remain near-optimal without architecture-specific retuning (Supporting Information S8; raw tables in [results/multigpu_autotune_20261130/](results/multigpu_autotune_20261130/)).

## Accuracy

- CPU build of the same kernels against [simple-dftd3](https://github.com/dftd3/simple-dftd3)
  (fp64, same constants): relative errors `4e-15` (energy), `4e-12` (forces), `3e-12` (virial);
  periodic, slab, triclinic and large boxes (`test/run_tests.py`).
- GPU `fp64` across all tested periodic cells (`slab_pe`, `water85`, `hea`): matches `simple-dftd3`
  within `1.63e-09` eV/atom (energy) and `1.41e-08` eV/Å (max force difference).
- Default mixed precision (`precision fp32`) up to 1,048,576 atoms: matches `KANG-D3 fp64`
  within `7.49e-08` eV/atom (energy) and `1.23e-07` eV/Å (max force difference) for two-body,
  and within `1.10e-07` eV/Å with ATM enabled (`rcut3 = 21.1670904` Å).

## Performance

![Performance of KANG-D3](docs/performance.png)

Benchmarked on one NVIDIA RTX 4090 (24 GB) with PBE-D3(BJ), `cutoff = 50.2021628` Å, and `cn_cutoff = 21.1670904` Å
(raw summaries in [results/two_body_20261126/](results/two_body_20261126/) and [results/atm_20261126/](results/atm_20261126/)).

- **(a) LAMMPS two-body (CrMnFeCoNi HEA)**: mixed-precision `d3/kang` runs at **216.04 ms/step** (`slab_pe`, 1,013,760 atoms),
  **386.12 ms/step** (`water85`, 1,044,480 atoms), and **440.03 ms/step** (`hea`, 1,048,576 atoms). Across common sizes, it is
  **2.85–40.0x** faster than SevenNet GPU `d3` (which exhausts neighbor allocations above ~16k atoms), **13.7–491.3x** faster than
  MarcD3 Kokkos single (which OOMs at `k=32` slab / `k=8` bulk), and in `fp64` **45.5–270.9x** faster than 6-MPI CPU `dispersion/d3`.
- **(b) LAMMPS + MACE-MPA-0 (`slab_pe`)**: adding mixed-precision two-body `d3/kang` adds **19.2–41.6%** to the MACE-MPA-0
  (Symmetrix-XL 0.1.2 fp32) step time across all tested cells; enabling optional three-body ATM reaches 112,640–131,072 atoms
  within 517–553 MiB (`32.7–155.9x` two-body D3 step time).
- **(c) Python interfaces (HEA)**: mixed-precision `kangd3` evaluates 1,048,576 atoms in **507.40 ms/call** (`249.37` ms on 1.01M slab,
  `440.74` ms on 1.04M water). Across common sizes it is **11.4–364.3x** faster than LASP-D3 (**57.7–163.7x** in LASP-D3's cell-list
  regime >= 150.6 Å), **2.82–9.96x** faster than Symmetrix-XL `D3Correction` (fp32), and in `fp64` **19.8–573.8x** faster than
  6-thread CPU `simple-dftd3`.
- **Peak GPU memory (LAMMPS, minus 1 MiB idle)**: `397–697 MiB` in mixed precision and `397–779 MiB` in `fp64` up to 1.05M atoms.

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

The C API is in `lib/kangd3.h`. `python/tests/test_kangd3.py` checks the library against
simple-dftd3 and finite differences (`cpu` runs the same code on the host, no GPU needed).

## Development

### Tests

```bash
pip install dftd3 numpy
cd test && python3 run_tests.py
```

### Repository layout

```
src/             pair style (pair_d3_kang.*), CUDA engine (d3_kang_gpu.cuh), LAMMPS-independent core
                 (d3_kang_core.h), parameter tables
lib/             standalone shared library with a C API (libkangd3.so) and CMakeLists.txt
python/          Python package kangd3 (ctypes, ASE calculator) and tests
pyproject.toml   PEP 517 metadata for pip install
setup.py         CMake-driven setuptools extension builder for pip install
install.sh       install into a LAMMPS source tree
docs/            figures used in this README
examples/        LAMMPS inputs and the three benchmark structures
test/            CPU tests against simple-dftd3
tools/           parameter generators (from dftd3-lib), README plotters, report scripts
results/         summary tables and plots for two-body and ATM benchmarks
contrib/slurm/   example build / validation / benchmark scripts for a SLURM cluster (not needed to install)
contrib/compare/ comparison scripts with other D3 implementations from Python
```

## Limitations

- One MPI rank and one GPU (no domain decomposition).
- Three-body (ATM) term is optional (`three_body yes` / `atm=True`); no higher-order terms.
- `units metal` only in LAMMPS.
- Atoms are assumed to lie inside the box in non-periodic directions (true for LAMMPS `f`, `s`, `m`).

## Citation

See [CITATION.cff](CITATION.cff). Please also cite the DFT-D3 papers:
S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**, 154104 (2010);
S. Grimme, S. Ehrlich, L. Goerigk, *J. Comput. Chem.* **32**, 1456 (2011).

## License

GNU General Public License, version 2 ([LICENSE](LICENSE)), the license of LAMMPS.
Author: Huiyeol Lee (Pusan National University), polar2251@pusan.ac.kr
