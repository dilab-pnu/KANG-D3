# Benchmark Suite (`contrib/bench_v020/`)

Fair RTX 4090 (`sm_89`) benchmark harness comparing KANG-D3 `v0.2.0` against `v0.1.3` (Python/C API, built from exact tag `f94386b` with `-fno-gnu-unique`) and frozen `v0.1.2` (`Symmetrix-XL` LAMMPS build). All suites evaluate PBE-D3(BJ) (`cutoff = 50.2021628` Å, `cn_cutoff = 21.1670904` Å) on `examples/{al_alkane,water,hea}.data` with `timing=False`, alternating ABABAB cycle order, explicit `torch.cuda.synchronize()`, and deterministic paired intervals (`2,000`-draw bootstrap 95% CI for `n ≥ 6`, exact `min..max` range for `n < 6`).

## Files

| File | Purpose |
|---|---|
| `bench_v020_rtx4090.py` | Four-suite GPU runner (`torch`, `kokkos`, `autotuner`, `b5b6`) with `--dry-run`, per-suite manifests, and fail-closed row-width/denominator checks |
| `run_k11_t07_bench.sbatch` | Isolated Slurm batch script for the locked `v0.2.0` RTX 4090 run: builds baseline `libkangd3_v013.so`, verifies zero shared `STB_GNU_UNIQUE` symbols via `nm -D`, enforces the 12-file `k11_t07_locked.sha256` lock, isolates `SYMMETRIX_JIT_CACHE`, runs each suite in its own Python process, and verifies `~/lammps/builds/*` is unmodified on exit |
| `bench_v020_cpu.py` | Multi-core CPU benchmark runner (Suites A, B, and C; OpenMP `simple-dftd3`, LAMMPS `dispersion/d3` MPI, and `d3/kang device cpu`) with physical-core checks, `VmHWM`/`Pss` tracking, sentinel gates, and `--structs` / `--only-kang` filters |
| `run_cpu_bench.sbatch` | Generic Slurm template for `bench_v020_cpu.py` (reads paths from `$KANGD3_SITE` and environment variables; no hardcoded user paths) |

## Suites

| Suite | Scope | Primary Output TSV / JSON |
|---|---|---|
| `torch` | PyTorch CUDA zero-copy `D3.compute_torch` vs. `v0.1.3` host/E2E and `v0.2.0` host (`T1, T4, T6, T8`, `energy ∈ {1,0}`, `R=6`) | `bench_v020_torch.tsv`, `bench_v020_torch_cycles.tsv` |
| `kokkos` | Coupled 300 K NVE `Symmetrix-XL` + `d3/kang/kk` vs. same-binary `d3/kang/kk/host`, `v0.1.2` `d3/kang`, and per-binary MLIP-only floors (`T1, T4, T6`, `R=6[T1/T4]/3[T6]`) | `bench_v020_kokkos_mace.tsv`, `bench_v020_kokkos_cycles.tsv`, `bench_v020_kokkos_device_path_audit.json` |
| `autotuner` | `fp64` `T1–T3` vs. interleaved 80-point oracle (`wfac ∈ {0.20, 0.25, 0.40, 0.50}`) and `mixed` `T5–T7` (`T6 E=0` included) occupancy-cap regression/extra-call check (`R=6`) | `bench_v020_autotuner_b1b2.tsv` |
| `b5b6` | Element deduplication (5× duplicate-type Carbon `524,288` atoms, `mem_get_info` in clean subprocesses + bitwise parity) and 200 Å non-periodic vacuum 100-step displacement trajectories (`tpa=128`) | `bench_v020_b5_dedup.tsv`, `bench_v020_b6_vacuum.tsv` |

## Usage

```bash
# Local schema / case matrix check (no GPU or LAMMPS required)
python3 contrib/bench_v020/bench_v020_rtx4090.py \
  --out-dir /tmp/dry --lib-v013 x --lib-v020 x \
  --lmp-sym-v012 x --lmp-sym-v020 x --model x --jit-args x --dry-run

# Full HPC RTX 4090 run (requires staged 12-file k11_t07_locked.sha256 and repo_v013.tar.gz)
sbatch contrib/bench_v020/run_k11_t07_bench.sbatch
```

## Archive Note

`bench_v020_rtx4090.py` (`5f70faa31b010719e444eedf8ff9e32557d6d935f6679186066594f440ec47ea`) and `run_k11_t07_bench.sbatch` (`61e2a9a9e81679a583f7e91edeff2ee78d48a0ce8f3704a0dbb283c2482acbc8`) are retained verbatim at their Gate-1-locked SHA256 hashes from the `v0.2.0` RTX 4090 run (Slurm `12569`). In that run, `torch` (`24/24`), `kokkos` (`9/9`), `autotuner` (`21/21`), and element deduplication (`2/2`) completed cleanly, while the vacuum-box quantization check stopped at `stable_0p8A` `mixed` on the absolute `1e-6` eV/Å assertion (`bench_v020_rtx4090.py:1076`, `max|dF| = 1.804e-04` at `max|F| = 8.2975` eV/Å). A follow-up RTX 4090 diagnostic (Slurm `12592`) confirmed `v0.2.0` `fp64` matched `v0.1.3` `fp64` to `rel = 1.787e-12` and `v0.2.0` `mixed` was `2.4×` closer to `v0.1.3` `fp64` than `v0.1.3` `mixed`. See [`results/v0.2.0/README.md`](../../results/v0.2.0/README.md).
