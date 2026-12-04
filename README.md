# KANG-D3

**Kernel-Accelerated, N-linear GPU DFT-D3 for LAMMPS and Python**

- **K**ernel-**A**ccelerated: whole calculation in dedicated CUDA kernels; kernel variant and threads per atom chosen by timing
- **N**-linear **G**PU: work and two-body GPU memory grow linearly with the number of atoms N
- **Version**: `0.1.0` (release-preparation branch; unified `v0.1.0` Suites A–E tables/plots pending completion)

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
| Python (for `kangd3` / ASE) | Python >= 3.9, `numpy >= 1.20` (`ase >= 3.22` optional) |
| LAMMPS (for `pair_style d3/kang`) | CMake build (`stable 30 Sep 2026` tested), `units metal`, `-D PKG_MOLECULE=ON` if reading `atom_style molecular` data files |

## Installation

Choose the option you need: [Python & ASE](#1-python--ase-pip-quickest-start) or [LAMMPS](#2-lammps-from-scratch-standalone-d3kang).

**Typical install time**: compiling the standalone C++/CUDA library and Python package (`pip install .` or `cmake --build build-lib -j`) takes roughly 1–2 minutes on an 8-core workstation; building LAMMPS from scratch with `d3/kang` takes roughly 5–15 minutes depending on enabled packages and CPU core count.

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

**Typical demo run time**: the Python water check below and the bundled `examples/in.d3_only.lmp` demo each finish in under 1 second on a single NVIDIA GPU (e.g. RTX 4090), and the full validation suite (`python/tests/test_kangd3.py`) completes in roughly 10–30 seconds.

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

See [examples/](examples/). It holds the three smallest unit cells of the benchmark structures (replicate them for larger systems):

| File | Atoms | Cell (Å) | Types |
|---|---|---|---|
| `al_alkane.data` | 440 | 11.455 × 14.881 × 160 | 1 Al, 2 C, 3 H (Al(111) 6 layers = molecule 0, fixed in MD; disordered alkane chains on top) |
| `water.data` | 255 | 13.66 cube | 1 O, 2 H (85 H2O, 0.997 g/cc) |
| `hea.data` | 256 | 14.4 cube | 1 Cr, 2 Mn, 3 Fe, 4 Co, 5 Ni (fcc, a = 3.60 Å) |

## Optimization

All optimizations are on by default. Recommended: leave them all on.
Switch them off only for tests or benchmarks.

| keyword | values | default |
|---|---|---|
| `kernel` | `auto` (tune threads per atom), `block` (128), `thread` (1) | `auto` |
| `threads_per_atom` | fixed value, 1, 2, 4, ..., 512; overrides `kernel` | |
| `cell` | cell width, Å | tuned with `kernel auto`, else `0.5 × max(cn_cutoff, 0.421637 × cutoff)` |
| `prune` | `yes`, `no`, `auto`: skip cells out of range (same results) | `auto` |
| `retune` | `yes`, `no`: measure again when the speed drifts | `yes` |
| `math` | `fast`, `strict`: BJ term without sqrt (last digits of fp32) | `fast` |
| `three_body` | `yes`, `no`: add the three-body (Axilrod-Teller-Muto) term, s9 = 1 | `no` |
| `rcut3` | ATM cutoff in Angstrom, at most `cn_cutoff` | `min(21.1670904, cn_cutoff)` = 20.0 |

### Automatic tuning

`kernel auto` uses dual-anchor step expansion on the first live calls and keeps the fastest configuration.

| setting | candidates |
|---|---|
| threads per atom (`tpa`) and kernel variant | anchors `b_low` (from occupancy-limited resident threads `sms * resident`) and `b_high` (hardware SM capacity `sms * max_threads_per_sm`): `{b_low/2, b_low, 2*b_low}` when `b_high <= 2*b_low`, or `{b_low/4, b_low/2, b_low, b_high, 2*b_high}` when `b_high > 2*b_low` (e.g. `fp64`), then outward `2x` / `1/2x` steps while improving by >= 2% |
| cell width | `0.5, 0.4, 0.25 × max(cn_cutoff, 0.421637 × cutoff)` (`21.1670904 / 50.2021628`) |
| pruning of out-of-range cells | on, off (keeps `off` if >= 2% faster) |
| measure again | > 10% atom/offset change, or > 15% EMA drift after call 500 |

- 4 calls per candidate, discarding the first after a 40 ms GPU warm-up (typically 33 to 90 calls in multi-cell systems, up to ~153 calls on sub-millisecond unit cells in `fp32`)
- Early calls use different thread counts; results differ in the last bits of fp32
- Drift: moving average against its value after call 50, checked from call 500
- `kernel block|thread` or `threads_per_atom` switches the tuning off
- The choice is printed at the end of the run

Best threads per atom found:

| atoms | threads per atom |
|---|---|
| 255–440 | 128–512 |
| 1,760–7,040 | 16–128 |
| 16,320–55,296 | 2–8 |
| above 100,000 | 1 |

Developed and refined against RTX 4090 (`sm_89`) sweeps, the `v0.1.0` dual-anchor autotuner achieves pooled median auto/oracle step-time ratios of `1.000×` (`fp32`, max `1.027×`) and `1.017×` (`fp64`, max `1.127×`) on RTX 4090, and transfers cleanly without architecture-specific retuning to NVIDIA RTX A6000 (`sm_86`, `fp32` median `1.004×` / max `1.071×`, `fp64` median `1.020×` / max `1.121×`) and RTX PRO 6000 Blackwell (`sm_120`, `fp32` median `1.000×` / max `1.057×`, `fp64` median `1.014×` / max `1.137×`) alongside launch-bound verification across both cross-architecture GPUs (Supplementary Note 8).

## Accuracy

- CPU build of the same kernels against [simple-dftd3](https://github.com/dftd3/simple-dftd3)
  (fp64, same constants): relative errors `4e-15` (energy), `4e-12` (forces), `3e-12` (virial);
  periodic, slab, triclinic and large boxes (`test/run_tests.py`).
- Python / C API validation suite (`python/tests/test_kangd3.py`): verifies GPU kernels (`fp32` mixed precision and `fp64`),
  damping variants (`bj`, `original`, `bjm`, `zerom`), forces-only mode, ATM three-body terms, and argument validation
  against `simple-dftd3` and finite differences.
- Full `v0.1.0` system-scale parity tables across `al_alkane.data`, `water.data`, and `hea.data` (`T1–T8`, `cutoff = 50.2021628` Å,
  `cn_cutoff = 21.1670904` Å) will be added once unified Suites B and C complete.

## Performance

The `v0.1.0` unified benchmark suite ([contrib/bench_v010/](contrib/bench_v010/)) evaluates all three canonical structures
(`al_alkane.data`, `water.data`, `hea.data`) on a matched eight-tier atom-count ladder (`T1–T8`, ~255 to ~1.05M atoms) with
single-provenance `v0.1.0` binaries and SHA-256 manifests (`cutoff = 50.2021628` Å, `cn_cutoff = 21.1670904` Å, PBE-D3(BJ)):

- **Suite A (`suite_a_lammps_2body.py`)**: LAMMPS two-body throughput and GPU memory across `T1–T8` on RTX 4090 (`d3/kang` mixed/`fp64`, SevenNet GPU, MarcD3 Kokkos, 6-MPI CPU `dispersion/d3`).
- **Suite B (`suite_b_python_2body.py`)**: Python two-body timing, GPU memory, and accuracy across `T1–T8` (`kangd3`, LASP-D3, Symmetrix-XL, ALCHEMI, `torch-dftd`, `simple-dftd3`).
- **Suite C (`suite_c_atm.py`)**: Three-body ATM scaling (`T1–T6`) and `rcut3` sweep (`8`, `12`, `16`, `21.17` Å) in LAMMPS and Python.
- **Suite D (`suite_d_mace.py`)**: 300 K NVE coupling overhead with MACE-MPA-0 (`Symmetrix-XL 0.1.2`) across `T1–T6`.
- **Suite E (`suite_e_crossgpu.py`)**: Symmetric cross-GPU autotuner vs. exhaustive oracle parity (`fp32` `T1–T7`, `fp64` `T1–T5` across all three structures) and `VdwMinBlocks` ablation on RTX 4090, RTX A6000, and PRO 6000 BW.

Throughput tables and summary figures will be published in `results/` and `docs/` once the `v0.1.0` suite finishes.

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
src/               pair style (pair_d3_kang.*), CUDA engine (d3_kang_gpu.cuh), LAMMPS-independent core
                   (d3_kang_core.h), parameter tables
lib/               standalone shared library with a C API (libkangd3.so) and CMakeLists.txt
python/            Python package kangd3 (ctypes, ASE calculator) and tests
pyproject.toml     PEP 517 metadata for pip install (v0.1.0)
setup.py           CMake-driven setuptools extension builder for pip install
install.sh         install into a LAMMPS source tree
docs/              architecture figures (workflow.png)
examples/          LAMMPS inputs and canonical benchmark structures (al_alkane.data, water.data, hea.data)
test/              CPU and GPU unit tests against simple-dftd3
tools/             parameter generators (from dftd3-lib), parameter checks, validation summaries
results/           reserved for unified v0.1.0 benchmark outputs
contrib/bench_v010/ unified v0.1.0 benchmark suite (Suites A-E across T1-T8)
contrib/slurm/     SLURM helper scripts for building and validating KANG-D3 (not needed to install)
```

## Limitations

- One MPI rank and one GPU (no domain decomposition).
- Three-body (ATM) term is optional (`three_body yes` / `atm=True`); no higher-order terms.
- `units metal` only in LAMMPS.
- LAMMPS non-periodic boundaries and the Python wrapper automatically enclose atom coordinates; direct C API callers must pass a box enclosing non-periodic atoms.

## Citation

See [CITATION.cff](CITATION.cff). Please also cite the DFT-D3 papers:
S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**, 154104 (2010);
S. Grimme, S. Ehrlich, L. Goerigk, *J. Comput. Chem.* **32**, 1456 (2011).

## License

GNU General Public License, version 2 ([LICENSE](LICENSE)), the license of LAMMPS.
Authors: Huiyeol Lee (polar2251@pusan.ac.kr), Unhwan Lee, and Joonhee Kang (Pusan National University).
