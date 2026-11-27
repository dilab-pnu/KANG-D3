# KANG-D3

**Kernel-Accelerated, N-linear GPU DFT-D3 for LAMMPS**

- **K**ernel-**A**ccelerated: whole calculation in dedicated CUDA kernels; kernel variant and threads per atom chosen by timing
- **N**-linear **G**PU: work and GPU memory grow linearly with the number of atoms N

[한국어 README](README.ko.md)

## Table of contents

- [How it works](#how-it-works)
- [Features](#features)
- [Requirements and installation](#requirements-and-installation)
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
5. GPU pass 4: forces and virial from the CN dependence of C6.

Each atom is handled by a group of 1 to 512 GPU threads that split its neighboring cells and
reduce in shared memory in a fixed order. Each ordered pair is visited from both atoms, so every
atom writes only its own results; no atomic operations are needed, and for a given group size the
results are deterministic.

## Features

- Damping: zero, Becke-Johnson, modified zero / BJ (Smith et al., J. Phys. Chem. Lett. 2016, 7, 2197)
- Functionals from Grimme's [dftd3-lib](https://github.com/dftbplus/dftd3-lib): all for zero and BJ, the 8 of the D3M paper for modified. **Only PBE was tested.**
- Energy, forces, virial (global and per atom), per-atom energy
- Orthogonal and triclinic boxes, periodic or not, boxes smaller than the cutoff

## Requirements and installation

### Requirements

| requirement | compatible |
|---|---|
| NVIDIA GPU | compute capability 8.0 or higher |
| CUDA toolkit (`nvcc`) | 12.8, 13.0 |
| C++17 compiler, CMake 3.18 or newer | GCC 12.1.1 |
| LAMMPS built with CMake, `units metal` | stable 30 Sep 2026 |
| `ase` (optional, for the ASE calculator) | |

- All timings and measurements in this README: one NVIDIA RTX 4090

### Installation

```bash
git clone https://github.com/polar2251/KANG-D3.git
bash KANG-D3/install.sh /path/to/lammps        # the directory that contains src/ and cmake/

cd /path/to/lammps
cmake -S cmake -B build -D CMAKE_CUDA_ARCHITECTURES=<your GPU architecture, e.g. 89>
cmake --build build -j
build/lmp -h | grep d3/kang
```

`install.sh` copies the sources into `lammps/src/` and appends a block to `cmake/CMakeLists.txt`
that enables CUDA and adds `pair_d3_kang.cu` to the `lammps` target (backup: `CMakeLists.txt.bak_kangd3`).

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

## Accuracy

- CPU build of the same kernels against [simple-dftd3](https://github.com/dftd3/simple-dftd3)
  (fp64, same constants): relative errors 4e-15 (energy), 4e-12 (forces), 3e-12 (virial);
  periodic, slab, triclinic and large boxes (`test/run_tests.py`).
- In LAMMPS against SevenNet's GPU `pair_style d3` (1,002 atoms, Al slab + hydrocarbons):
  D3 alone, max force difference 6.7e-8 eV/Å; with [MACE](https://github.com/ACEsuit/mace) (Symmetrix-XL), energy difference
  2e-8 eV/atom, max force difference 1.2e-6 eV/Å, and identical NVE energy drift over 500 steps
  at 1 fs.

## Performance

![Performance of d3/kang](docs/performance.png)

All single precision (fp32); `dispersion/d3` (CPU) exists in double precision only.

- (a) D3 part only, LAMMPS: time per step, high-entropy alloy
- (b) Whole step with MACE, LAMMPS: time per step, Al slab + hydrocarbons
- (c) Python libraries: time per call, Al slab + hydrocarbons. LASP-D3 uses its cell list only when every box height is at least 150.6 Å, so only the two 160 Å groups use it; the other groups use the 60 Å slab and are summed over all pairs.

GPU memory of D3 alone: SevenNet `d3` 1.9 GB at 16,032 atoms (fails from 25,050 atoms on);
`d3/kang` about 0.4 GB from 1,002 to 100,200 atoms, most of it the CUDA context
(about 200 bytes per atom on top).

## Python and C library

The same CUDA code is available outside LAMMPS:

```bash
cmake -S lib -B build-lib -D CMAKE_CUDA_ARCHITECTURES=<your GPU architecture>
cmake --build build-lib -j            # libkangd3.so, also copied into python/kangd3/
export PYTHONPATH=$PWD/python
```

```python
from kangd3 import D3, KangD3Calculator
d3 = D3(damping="bj", functional="pbe")              # same keywords as the pair style
r = d3.compute(numbers, positions, cell, pbc=True)   # Angstrom in
r["energy"], r["forces"], r["stress"]                # eV, eV/A, eV/A^3 (ASE order)

atoms.calc = KangD3Calculator(functional="pbe")      # ASE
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
src/            pair style (pair_d3_kang.*), CUDA engine (d3_kang_gpu.cuh), LAMMPS-independent core
                (d3_kang_core.h), parameter tables
lib/            standalone shared library with a C API (libkangd3.so)
python/         Python package kangd3 (ctypes, ASE calculator) and its tests
install.sh      install into a LAMMPS source tree
docs/           figures used in this README
examples/       LAMMPS inputs and the three benchmark structures
test/           CPU tests against simple-dftd3
tools/          parameter generators (from dftd3-lib), report scripts
contrib/slurm/  example build / validation / benchmark scripts for a SLURM cluster (not needed to install);
                 written for the author's cluster, site settings in site.sh
contrib/compare/ comparison with other D3 implementations from Python
```

## Limitations

- One MPI rank and one GPU (no domain decomposition).
- Three-body (ATM) term is optional (`three_body yes`); no higher-order terms.
- `units metal` only.
- Atoms are assumed to lie inside the box in non-periodic directions (true for LAMMPS `f`, `s`, `m`).

## Citation

See [CITATION.cff](CITATION.cff). Please also cite the DFT-D3 papers:
S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**, 154104 (2010);
S. Grimme, S. Ehrlich, L. Goerigk, *J. Comput. Chem.* **32**, 1456 (2011).

## License

GNU General Public License, version 2 ([LICENSE](LICENSE)), the license of LAMMPS.
Author: Huiyeol Lee (Pusan National University), polar2251@pusan.ac.kr
