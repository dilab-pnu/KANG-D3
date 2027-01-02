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
  <img src="https://img.shields.io/badge/Version-0.2.0-356996.svg" alt="Version 0.2.0">
  <img src="https://img.shields.io/badge/CUDA-11.8%2B%20%7C%2012.8-2B8C9E.svg" alt="CUDA 11.8+ | 12.8">
  <img src="https://img.shields.io/badge/Interfaces-LAMMPS%20%7C%20Python%20%7C%20PyTorch%20%7C%20ASE%20%7C%20C-356996.svg" alt="LAMMPS | Python | PyTorch | ASE | C">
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

1. Spatial binning wraps atoms into the periodic box, sorts them into uniform parallelepiped cells (`order`, `cxyz`, `cell_start`), and stores cell-relative coordinates so no $O(N N_{\text{neigh}})$ pair list is materialized. Host paths (`D3.compute`, `pair_style d3/kang`) bin on the CPU; zero-copy GPU paths (`D3.compute_torch`, `pair_style d3/kang/kk`) bin directly on the GPU via `cub::DeviceRadixSort` (`CellGridGPU`) without host round-trips, with automatic duplicate-element compression and quantized hysteresis caching for non-periodic vacuum boxes.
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

- Linux (or Windows via WSL2; CPU-only opt-in builds tested on Linux and macOS), NVIDIA GPU with compute capability `>= 7.0` (tested on RTX A6000 `86`, RTX 4090 `89`, RTX PRO 6000 Blackwell `120`)
- CUDA Toolkit (`nvcc` `11.8+`, tested on `12.8` / `13.0`) for default GPU builds, GCC `>= 9` (tested: `12.1.1`) or Apple Clang (macOS CPU-only), CMake `>= 3.18`
- Python `>= 3.9` and `numpy >= 1.20` (`ase >= 3.22` optional; `torch >= 2.0` optional for `D3.compute_torch`); LAMMPS CMake build (`stable 30 Sep 2026` tested, `units metal`, optional `KOKKOS` package for `pair_style d3/kang/kk`)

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

**CPU-only build (explicit opt-in, no CUDA→CPU auto-fallback)**:
Default builds and runtime calls always target CUDA GPUs and fail closed if `nvcc`/GPU is missing. To build without CUDA (e.g. laptops or CPU-only nodes), opt in explicitly at both build time and runtime (pass `--no-cache-dir` when switching between CUDA and CPU-only wheels, since both share the `py3-none-<plat>` wheel tag):

```bash
KANGD3_CPU_ONLY=1 pip install --no-build-isolation --no-cache-dir .
# Check backend compiled into the library: python -c "import kangd3; print(kangd3.has_cuda())"  # False
# Use explicit device="cpu":
python -c "from kangd3 import D3; d3 = D3('bj', 'pbe', device='cpu')"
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

Re-running `bash KANG-D3/install.sh /path/to/lammps` updates only changed files and copies `src/KOKKOS/pair_d3_kang_kokkos.{h,cpp}` automatically when `lammps/src/KOKKOS/` exists (non-Kokkos builds remain unchanged). Pass `KANGD3_FMAD=false` to disable `--fmad=true` on `pair_d3_kang.cu` (maps to `-ffp-contract=off` in CPU-only builds). For an explicit CPU-only LAMMPS build without CUDA, run `KANGD3_CPU_ONLY=1 bash KANG-D3/install.sh lammps` (requires C++17, does not copy `KOKKOS/*`, rejects SevenNet/`*.cu` glob trees) and pass `device cpu` in `pair_style d3/kang ... device cpu` (default remains `device gpu` and fails closed on CPU-only builds). To switch between GPU and CPU-only installs, run `bash KANG-D3/install.sh --uninstall lammps` first. To pair `d3/kang` or `d3/kang/kk` with an MLIP (MACE, `Symmetrix-XL`, Kokkos ML-IAP, SevenNet), patch the LAMMPS tree before your MLIP build with `-D CMAKE_CXX_STANDARD=17` (or `20`) and combine via `pair_style hybrid/overlay` (see [examples/in.mlip_plus_d3.lmp](examples/in.mlip_plus_d3.lmp)).

### Standalone C library (`libkangd3.so`)

```bash
cmake -S lib -B build-lib -D CMAKE_CUDA_ARCHITECTURES=89
cmake --build build-lib -j          # copies libkangd3.so into python/kangd3/
# CPU-only opt-in (no CUDA required):
# cmake -S lib -B build-lib-cpu -D KANGD3_CUDA=OFF && cmake --build build-lib-cpu -j
export PYTHONPATH=$PWD/python
```

### Testing

```bash
pip install dftd3
python3 test/run_tests.py
python3 python/tests/test_kangd3.py cpu
python3 python/tests/test_kangd3.py gpu
LMP_KK=/path/to/kokkos/lmp python3 test/test_kokkos_lammps.py   # optional Kokkos check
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

With LAMMPS Kokkos enabled, `pair_style d3/kang/kk` (invoked directly or via `-k on g 1 -sf kk`) accepts the exact same keywords and keeps coordinates, types, and forces on the GPU (explicit `d3/kang/kk/device` and `d3/kang/kk/host` variants are also registered). For example, coupled with `Symmetrix-XL`:

```
pair_style hybrid/overlay symmetrix/mace/float32/kk ... d3/kang/kk bj pbe precision fp32
pair_coeff * * symmetrix/mace/float32/kk model.json Al C H
pair_coeff * * d3/kang/kk Al C H
```

| Argument | Values | Default |
|---|---|---|
| `damping` | `bj`, `original` (zero), `bjm`, `zerom` | |
| `functional` | e.g. `pbe`, `pbe0`, `b3lyp`, `revpbe`, ... (lower case) | |
| `cutoff` | dispersion cutoff, Å | 50.2 (VASP `VDW_RADIUS`) |
| `cn_cutoff` | coordination-number cutoff, Å | 20.0 (VASP `VDW_CNRADIUS`) |
| `precision` | `fp32` (mixed: cell-relative `fp32` pair math with `fp64` $C_6$ weights and `fp64` reductions) or `fp64` | `fp32` (`mixed`) |
| `device` | `gpu` or `cpu` (OpenMP host execution; required on CPU-only builds, rejected on `d3/kang/kk`) | `gpu` |
| `timing` | `yes` prints a per-stage timing summary at the end | `no` |

### Python, ASE, and C

```python
from kangd3 import D3, KangD3Calculator

d3 = D3(damping="bj", functional="pbe")              # same keywords as the pair style
r = d3.compute(numbers, positions, cell, pbc=True)   # Angstrom in
r["energy"], r["forces"], r["stress"]                # eV, eV/Å, eV/Å³ (ASE order)

# Forces-only evaluation or three-body ATM:
f_only = d3.compute(numbers, positions, cell, pbc=True, energy=False)
d3_atm = D3(damping="bj", functional="pbe", atm=True, rcut3=20.0)

# Zero-copy PyTorch CUDA path (optional torch; requires_grad=False):
d3.set_elements([1, 6, 13])                           # optional for fixed-composition MD
r_gpu = d3.compute_torch(numbers_gpu, positions_gpu, cell, pbc=True,
                         out_forces=f_buf, accumulate=False)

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

In `mixed` mode with `tpa <= 32`, the autotuner tests `VdwMinBlocks` occupancy caps (`8/10` vs. `1` block/SM) at runtime and switches with a `2%` hysteresis threshold. For two-body calls (`atm=False`), the cell-width grid expands monotonically to `wfac = 0.20` only when `0.25` outperforms `{0.50, 0.40}` by at least `2%`, adding zero tuning calls on large `mixed` boxes.

### Cross-GPU autotuner parity (`v0.1.2` baseline)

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

### Zero-copy GPU pipeline & `v0.2.0` benchmarks (RTX 4090)

Evaluated on a single NVIDIA RTX 4090 (`sm_89`, CUDA 12.8, PyTorch `2.11.0+cu128`, `Symmetrix-XL v0.1.2`) against `v0.1.3` (`f94386b`, built with `-fno-gnu-unique`) and frozen `v0.1.2` (`Symmetrix-XL` LAMMPS build) under PBE-D3(BJ) (`cutoff = 50.2021628` Å, `cn_cutoff = 21.1670904` Å; raw data in [results/v0.2.0/](results/v0.2.0/), harness in [contrib/bench_v020/](contrib/bench_v020/)):

- **PyTorch CUDA zero-copy (`D3.compute_torch`, `24/24` cases across `T1, T4, T6, T8`, `rel_dF = 0.000e+00`, `max |dE|/N = 5.884e-15` eV/atom)**: faster than pageable `v0.1.3` `.cpu()`/`.to(cuda)` end-to-end across all 24 cases (`1.038–1.215×` speedup). At `T8` (~1.01M–1.05M atoms), `energy=True` improves by `42.63 ms` on `al_alkane` (`240.90 → 198.02 ms/call`, `1.215×` speedup), `43.32 ms` on `water` (`439.34 → 395.90 ms/call`, `1.109×`), and `45.23 ms` on `hea` (`496.53 → 451.26 ms/call`, `1.100×`); `energy=False` improves by `35.88–37.79 ms/call` (`1.090–1.211×`; all six `T8` 95% CI lower bounds `≥ +34.62 ms`). On the legacy CPU-binned host `D3.compute` path, `21/24` cases stay within time ratio `≤ 1.015×` vs. `v0.1.3` (`FAIL` against the locked `24/24` clause); `water`/`hea T1 E=1` show `+8.0` / `+8.6 µs` (time ratio `1.028×` / `1.030×`) dispatch overhead at ~255 atoms (and `hea T8 E=0` was `1.038×` in the 4-handle run vs. `1.000×` in a clean 2-handle check).
- **LAMMPS Kokkos + `Symmetrix-XL` (`pair_style d3/kang/kk`, `9/9` cases `T1/T4/T6`, `max |dE| = 1.273e-08` eV/atom)**: selects the GPU device path (`upload_s = 0.0` vs. `0.0008` on `d3/kang/kk/host`; hardware `cudaMemcpy` counts not profiled with `nsys`). Relative to same-binary `d3/kang/kk/host` (`225/225` steady-state cycles), D3 coupling overhead drops by `27.9–48.2%` at `T1` (`95% CI > 0%`: `al_alkane +27.92%`, `water +48.18%`, `hea +45.39%`), `6.6–7.7%` at `T4`, and `6.8–11.1%` at `T6` (descriptive `n = 3` range; `12.1–69.9%` vs. frozen `v0.1.2` `d3/kang`). Total step-time ratios (`v0.2.0 / host`) span `0.927–0.992×` with `0 MiB` (`T1/T4`) to `+6–10 MiB` (`T6`) peak VRAM delta.
- **Autotuner (`21/21` cases)**: conditional `wfac = 0.20` lowers `fp64 hea T2` from `20.75` to `18.52 ms/call` (`1.121×` faster; time ratio `0.892×`), closing the interleaved 80-point oracle ratio from `1.127` to `1.006` (`water T1–T3`: `1.052–1.059 → 0.999–1.036`; remaining `5/9` `fp64` rows within `+0.001` of `v0.1.3`, with `+12–24` tuning calls on `8/9` rows). All 12 `mixed` `T5–T7` cases trigger `0` extra `wfac = 0.20` evaluations (time ratio `∈ [0.997, 1.003]`, occupancy-cap selection `vdw_cap = 1`, `+8` tuning calls where `tpa ≤ 32`).
- **Element deduplication (`N = 524,288` Carbon, `5×` duplicate types, bitwise `0.0`)**: compresses `nt_user = 5 → 1`, cutting `G` buffer from `50 → 10 MiB` (`mixed`, `46.00 MiB` measured VRAM saving, `1.035×` faster / time ratio `0.966×`) and `100 → 20 MiB` (`fp64`, `90.00 MiB` measured saving, time ratio `1.000×`).
- **Non-periodic vacuum box quantization (exploratory follow-up)**: the initial `v0.2.0` vacuum-box benchmark check stopped on its `1e-6` eV/Å absolute `mixed` assertion (`max|dF| = 1.804e-04` at `max|F| = 8.30` eV/Å); a follow-up RTX 4090 diagnostic confirmed `v0.2.0` `fp64` matched `v0.1.3` `fp64` to `rel = 1.787e-12` and the shrunk `mixed` box was `2.4×` closer to `fp64` than `v0.1.3` `mixed` (`rel = 2.298e-05` vs. `5.597e-05`). Across exploratory 100-step trajectories (`clip = 0.25` Å, `min_r = 1.981` Å), `offsets_gen` remained `1 → 1` for stationary clusters and safely expanded `1 → 2` on outward drift.
- **Scope**: `v0.2.0` benchmarks cover single-GPU RTX 4090 (`sm_89`) only; RTX A6000 (`sm_86`) verification is deferred.

## Limitations

- Single MPI rank and single GPU (no multi-GPU domain decomposition).
- Optional three-body ATM term only; no higher-order many-body dispersion terms.
- `units metal` only in LAMMPS.

## Citation

See [CITATION.cff](CITATION.cff). Zenodo concept DOI (resolves to the latest release): https://doi.org/10.5281/zenodo.24855088 (initial `v0.1.0`: https://doi.org/10.5281/zenodo.24855089). Please also cite the DFT-D3 papers:
S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**, 154104 (2010);
S. Grimme, S. Ehrlich, L. Goerigk, *J. Comput. Chem.* **32**, 1456 (2011).

## License

GNU General Public License, version 2 ([LICENSE](LICENSE)), the license of LAMMPS.
Authors: Huiyeol Lee (polar2251@pusan.ac.kr), Un Hwan Lee, and Joonhee Kang (Pusan National University).
