<p align="center">
  <img src="docs/logo.png" width="112" alt="KANG-D3 Icon">
</p>

<h1 align="center">KANG-D3</h1>

<p align="center">
  <strong>Kernel-Accelerated, N-linear GPU DFT-D3 for LAMMPS and Python</strong><br>
  Real-space two-body and three-body (ATM) DFT-D3 on a single NVIDIA GPU without persistent pair lists, holding two-body VRAM below 697 MiB (<code>mixed</code>) and 879 MiB (<code>fp64</code>) past one million atoms.
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.24855088"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24855088.svg" alt="DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--2.0-1E7A56.svg" alt="GPL-2.0 License"></a>
  <img src="https://img.shields.io/badge/Version-0.1.3-356996.svg" alt="Version 0.1.3">
  <img src="https://img.shields.io/badge/CUDA-11.8%2B%20%7C%2012.8-2B8C9E.svg" alt="CUDA 11.8+ | 12.8">
  <img src="https://img.shields.io/badge/Interfaces-LAMMPS%20%7C%20Python%20%7C%20ASE%20%7C%20C-356996.svg" alt="LAMMPS | Python | ASE | C">
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> &middot;
  <a href="#installation">Installation</a> &middot;
  <a href="#usage">Usage</a> &middot;
  <a href="#optimization">Optimization</a> &middot;
  <a href="#accuracy">Accuracy</a> &middot;
  <a href="#performance">Performance</a> &middot;
  <a href="#citation">Citation</a>
</p>

---

## How it works

<p align="center">
  <img src="docs/cell_index.png" width="640" alt="A pair list stores 19k–53k neighbors per atom; the KANG-D3 cell index stays within 697 MiB (mixed precision) at 1.05M atoms">
</p>

1. Host spatial binning wraps atoms into the periodic box, sorts them into uniform parallelepiped cells (`order`, `cxyz`, `cell_start`), and stores cell-relative coordinates so no $O(N N_{\text{neigh}})$ pair list is materialized.
2. Pass 1 (`r_cut,CN`) evaluates fractional coordination numbers and normalizes Gaussian $C_6$ interpolation weights in `fp64`, factorizing $C_6^{ij} = \sum_a p_a(i) G_a(j, Z_i)$ into compact per-atom arrays so no per-pair exponentials or $C_6$ tables are stored.
3. Pass 2 (`r_cut,2`) evaluates two-body energy, forces, virial, and $\partial E/\partial\mathrm{CN}$ on the fly across overlapping cells.
4. An optional ATM pass (`three_body yes` / `atm=True`) evaluates three-body Axilrod-Teller-Muto triplets in 128-thread shared-memory tiles using a per-resident-block neighbor buffer capped at 2 GiB.
5. Pass 3 (`r_cut,CN`) accumulates coordination-number chain-rule forces and virials.

Each atom is processed by 1 to 512 GPU threads (`tpa`) that reduce partial sums in `fp64` via deterministic, atomics-free binary trees (registers at `tpa = 1`, warp shuffles at `tpa = 2–32`, shared memory at `tpa = 64–512`).

Supported features:
- Damping: zero (`original`), Becke-Johnson (`bj`), and modified zero/BJ (`zerom`, `bjm`; Smith et al., *J. Phys. Chem. Lett.* **7**, 2197, 2016)
- Functionals: all zero/BJ functionals from [dftd3-lib](https://github.com/dftbplus/dftd3-lib) plus the 8 D3M functionals (**PBE-D3(BJ) was benchmarked**)
- Outputs: two-body energy, forces, global and per-atom virial, per-atom energy, forces-only mode (`energy=False` in Python; automatic on non-thermo LAMMPS steps), and optional three-body ATM (`three_body yes` / `atm=True`)
- Geometries: orthogonal and triclinic boxes (including LAMMPS general-triclinic inputs, which LAMMPS transforms internally into its restricted-triclinic frame), periodic or non-periodic along each axis, and unit cells smaller than the cutoff

## Requirements

- Linux (or Windows via WSL2), NVIDIA GPU with compute capability `>= 7.0` (tested on RTX A6000 `86`, RTX 4090 `89`, RTX PRO 6000 Blackwell `120`)
- CUDA Toolkit (`nvcc` `11.8+`, tested on `12.8` / `13.0`), GCC `>= 9` (tested: `12.1.1`), CMake `>= 3.18`
- Python `>= 3.9` and `numpy >= 1.20` (`ase >= 3.22` optional); LAMMPS CMake build (`stable 30 Sep 2026` tested, `units metal`)

## Installation

When an NVIDIA GPU is attached, `pip install`, `cmake`, and `install.sh` auto-detect the compute capability via `nvidia-smi`. On GPU-less login nodes, set `CUDAARCHS=<arch>` (e.g. `86` for A6000, `89` for RTX 4090, `120` for Blackwell, or `"80;86;89;90"` for multi-arch binaries).

### Python & ASE (`pip`)

```bash
pip install "git+https://github.com/dilab-pnu/KANG-D3.git"
```

Or from a local clone (`~1–2 min` on 8 cores):

```bash
git clone https://github.com/dilab-pnu/KANG-D3.git
cd KANG-D3
pip install .              # add ".[ase]" for ASE support
# Login node without GPU:  CUDAARCHS=89 pip install --no-build-isolation ".[ase]"
```

### LAMMPS (`pair_style d3/kang`)

```bash
git clone --depth 1 https://github.com/lammps/lammps.git
git clone https://github.com/dilab-pnu/KANG-D3.git

bash KANG-D3/install.sh lammps     # copies src/* into lammps/src/ and updates CMakeLists.txt

cd lammps
cmake -S cmake -B build \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_CUDA_ARCHITECTURES=89 \
  -D BUILD_MPI=ON
cmake --build build -j 8
./build/lmp -h | grep d3/kang
```

Re-running `bash KANG-D3/install.sh /path/to/lammps` updates only changed files. Pass `KANGD3_FMAD=false` to disable `--fmad=true` on `pair_d3_kang.cu`. To pair `d3/kang` with an MLIP (MACE, Symmetrix-XL, Kokkos ML-IAP, SevenNet), patch the LAMMPS tree before your MLIP build with `-D CMAKE_CXX_STANDARD=17` (or `20`) and combine via `pair_style hybrid/overlay` (see [examples/in.mlip_plus_d3.lmp](examples/in.mlip_plus_d3.lmp)).

### Standalone C library (`libkangd3.so`)

```bash
cmake -S lib -B build-lib -D CMAKE_CUDA_ARCHITECTURES=89
cmake --build build-lib -j          # copies libkangd3.so into python/kangd3/
export PYTHONPATH=$PWD/python
```

### Testing

```bash
pip install dftd3
python3 python/tests/test_kangd3.py cpu
python3 python/tests/test_kangd3.py gpu
```

For a quick LAMMPS check, run `/path/to/lammps/build/lmp -in in.d3_only.lmp` inside `examples/`.

Common build notes:
- `nvcc not found`: load your CUDA module or add `$CUDA_HOME/bin` to `PATH`.
- `unsupported GNU version`: pass `CMAKE_ARGS="-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12"`.
- `libkangd3.so not found`: run `pip install --no-build-isolation .` or set `KANGD3_LIB=/path/to/libkangd3.so`.
- `pair_style hybrid/overlay` with zero damping: use `original` (not `zero`).

## Usage

### LAMMPS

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
| `precision` | `fp32` (mixed: cell-relative `fp32` pair math with `fp64` $C_6$ weights and `fp64` reductions) or `fp64` | `fp32` (`mixed`) |
| `timing` | `yes` prints a per-stage GPU timing summary at the end | `no` |

### Python, ASE, and C

```python
from kangd3 import D3, KangD3Calculator

d3 = D3(damping="bj", functional="pbe")              # same keywords as the pair style
r = d3.compute(numbers, positions, cell, pbc=True)   # Angstrom in
r["energy"], r["forces"], r["stress"]                # eV, eV/Å, eV/Å³ (ASE order)

# Forces-only evaluation or three-body ATM:
f_only = d3.compute(numbers, positions, cell, pbc=True, energy=False)
d3_atm = D3(damping="bj", functional="pbe", atm=True, rcut3=20.0)

atoms.calc = KangD3Calculator(functional="pbe")      # ASE calculator (pass atm=True if needed)
```

The C API is declared in [lib/kangd3.h](lib/kangd3.h). Canonical benchmark unit cells are bundled in [examples/](examples/) (`al_alkane.data`, 440 atoms; `water.data`, 255 atoms; `hea.data`, 256 atoms).

## Optimization

All optimizations are enabled by default.

| Keyword | Values | Default |
|---|---|---|
| `kernel` | `auto` (tune threads per atom), `block` (128), `thread` (1) | `auto` |
| `threads_per_atom` | fixed value `1, 2, 4, ..., 512`; overrides `kernel` | |
| `cell` | cell width, Å | tuned with `kernel auto`, else `0.5 × max(cn_cutoff, 0.421637 × cutoff)` |
| `prune` | `yes`, `no`, `auto`: skip out-of-range cells (exact) | `auto` |
| `retune` | `yes`, `no`: re-tune on timing drift (>15% after 500 calls); structural shifts (>10% in atom or offset count) always re-tune | `yes` |
| `math` | `fast`, `strict`: rational BJ polynomial without `sqrt` | `fast` |
| `three_body` | `yes`, `no`: enable three-body ATM term ($s_9 = 1$) | `no` |
| `rcut3` | ATM cutoff in Å (at most `cn_cutoff`) | `min(21.1670904, cn_cutoff)` |

### Cross-GPU autotuner parity

Evaluated against both the 60-point in-space oracle (`wfac` in `{0.25, 0.40, 0.50}`, `tpa` in `1..512`, `prune` off/on) and an expanded 80-point oracle (adding out-of-space `wfac = 0.20`) across all three structures ([results/v0.1.2/](results/v0.1.2/)):

| GPU (Architecture) | `mixed` (`T1–T7`, 21 cases) med / max | `fp64` (`T1–T5`, 15 cases) in-space / 80-pt max | `VdwMinBlocks` multi-cell speedup (`auto` / controlled) |
|---|---|---|---|
| RTX 4090 (Ada `sm_89`) | `1.002×` / `1.018×` (21/21 exact `tpa`) | `1.096×` / `1.128×` (med `1.012×` / `1.017×`) | `0.98–1.42×` / `1.25–1.50×` |
| RTX A6000 (Ampere `sm_86`) | `1.003×` / `1.068×` (20/21 exact `tpa`) | `1.040×` / `1.120×` (med `1.010×` / `1.033×`) | `0.86–1.18×` / `0.97–1.40×` |
| RTX PRO 6000 BW (Blackwell `sm_120`) | `1.001×` / `1.031×` (20/21 exact `tpa`) | `1.028×` / `1.142×` (med `1.014×` / `1.017×`) | `1.13–1.61×` / `1.27–1.71×` |

## Accuracy

- Unit tests (`test/run_tests.py` for strict C++/CPU parity; `python/tests/test_kangd3.py` for Python/C/GPU interface checks): CPU `fp64` matches [simple-dftd3](https://github.com/dftd3/simple-dftd3) to `4e-15` (energy), `4e-12` (forces), and `3e-12` (virial) with matched Bohr-to-Å constants.
- System-scale parity (`results/v0.1.2/suite_b_d3cmp.tsv`, `suite_c_python_atm.tsv`) at `cutoff = 50.2021628` Å, `cn_cutoff = 21.1670904` Å:
  - Two-body `mixed` vs. `fp64` (`T1–T8`, up to 1,048,576 atoms): `<= 7.49e-8` eV/atom (energy), `<= 1.08e-7` eV/Å (max componentwise force).
  - Two-body `fp64` vs. `simple-dftd3` (`T1–T4`, 12 cases): `<= 1.63e-9` eV/atom, `<= 1.41e-8` eV/Å (`AU_TO_ANG = 0.52917726` vs. CODATA `0.52917721090449243`).
  - Three-body ATM `mixed` vs. `fp64` (`T1–T4`, all 12 cases): `<= 4.89e-8` eV/atom, `<= 1.11e-7` eV/Å (`fp64` vs. `simple-dftd3`: `<= 1.06e-8` eV/atom, `<= 1.26e-8` eV/Å).

## Performance

All `v0.1.2` benchmarks ([contrib/bench_v010/](contrib/bench_v010/), raw tables in [results/v0.1.2/](results/v0.1.2/)) evaluate PBE-D3(BJ) (`cutoff = 50.2021628` Å, `cn_cutoff = 21.1670904` Å) on an NVIDIA RTX 4090 (24 GiB).

### Two-body throughput & GPU memory (`T1–T8`, up to 1.05M atoms)

<p align="center">
  <img src="docs/speed.png" width="640" alt="LAMMPS two-body time per step on CrMnFeCoNi: KANG-D3 reaches 1.05M atoms at 432 ms per step">
</p>

<p align="center">
  <img src="docs/memory.png" width="640" alt="Peak GPU memory on CrMnFeCoNi: KANG-D3 uses 697 MiB (mixed precision) at 1.05M atoms">
</p>

Both plots show the CrMnFeCoNi alloy (`hea`), the slowest of the three systems for KANG-D3 `mixed` at `T8`, from the `v0.1.2` benchmark set (KANG-D3 `T2–T8` were measured with `v0.1.1`; most other codes were measured in the `v0.1.0` round). LASP-D3 uses less memory at `T8` (517 vs. 697 MiB) but takes 80.2 s per call, against 0.49 s for KANG-D3 in Python. The table covers all three systems.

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

<p align="center">
  <img src="docs/mace.png" width="640" alt="MACE-MPA-0 time per MD step on CrMnFeCoNi, alone and with KANG-D3: two-body D3 adds 13.9% at 131k atoms">
</p>

- Three-body ATM (`r_cut,3 = 21.17` Å, `T1–T6`): completes `T6` (112,640–131,072 atoms) in `2.10–5.26 s/step` (LAMMPS) and `2.89–7.05 s/call` (Python) within `437–607 MiB` VRAM (`107–253×` faster than `LASP-D3 ATM fp32`, `60–77×` faster in `fp64` than 6-thread `simple-dftd3`). Single-anchor ATM autotuning allows all three systems to complete through `T4` (`15,840–16,384` atoms) in `fp64`.
- Coupled MACE-MPA-0 MD (`Symmetrix-XL v0.1.2`, `fp32`, 300 K NVE, `T1–T6`): two-body `mixed` `d3/kang` adds `+11.9% to +13.9%` step time at `T6` (`+11.9% to +33.5%` across `T1–T6`) and `0–70 MiB` VRAM on top of the `8.7–11.1 GiB` MLIP footprint; `2B + ATM` takes `2.25–5.29 s/step` at `T6` (`7.0–14.2×` total multiplier vs. MACE alone).

## Limitations

- Single MPI rank and single GPU (no multi-GPU domain decomposition).
- Optional three-body ATM term only; no higher-order many-body dispersion terms.
- `units metal` only in LAMMPS.

## Citation

See [CITATION.cff](CITATION.cff). Zenodo concept DOI (resolves to latest release `v0.1.3`): https://doi.org/10.5281/zenodo.24855088 (initial `v0.1.0`: https://doi.org/10.5281/zenodo.24855089). Please also cite the DFT-D3 papers:
S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**, 154104 (2010);
S. Grimme, S. Ehrlich, L. Goerigk, *J. Comput. Chem.* **32**, 1456 (2011).

## License

GNU General Public License, version 2 ([LICENSE](LICENSE)), the license of LAMMPS.
Authors: Huiyeol Lee (polar2251@pusan.ac.kr), Un Hwan Lee, and Joonhee Kang (Pusan National University).
