# Slurm build and validation scripts

Example SLURM scripts for building and validating `d3/kang` alongside ML-IAP (MACE) and Symmetrix-XL LAMMPS installations. They are not required to install or use KANG-D3 (see the root [README](../../README.md)).

Cluster-specific paths, partitions, modules, and conda environments are configured in [`site.sh`](site.sh). Edit `site.sh`, copy it and set `KANGD3_SITE`, or override individual variables in the environment. Adjust `#SBATCH --partition=` in `validate/submit.sbatch` and `validate/run_unit_tests.sbatch` to match your cluster.

| Path | Purpose |
|---|---|
| `site.sh` | Shared cluster paths, modules, conda envs, and build/archive utilities (`KANGD3_SITE` override) |
| `build/build-cpu.sbatch` | Slurm CPU build driver invoked by `submit_build.sh` for `mliap` and `sym` |
| `build/build-d3only.sh ARCH` | Incremental standalone LAMMPS build (`MOLECULE` + `EXTRA-PAIR` + `d3/kang`) |
| `build/submit_build.sh mliap\|sym\|d3only ARCH` | Submits a CPU build job that patches a copy of an existing LAMMPS tree with `install.sh` |
| `build/build-lib.sh ARCH` | Builds `libkangd3.so` for the Python interface (`python/kangd3`) |
| `build/build-laspd3.sh ARCH` | Clones and builds LASP-D3 (`libd3.so`) for comparison benchmarks |
| `validate/submit.sbatch` | Single-point and NVE MD parity checks (`mliap` or `sym`) |
| `validate/run_unit_tests.sbatch` | Runs CPU unit tests (`test/run_tests.py`); submit with `-p <cpu partition>` |
| `../bench_v010/` | Benchmark suite (`Suites A–E`, `T1–T8`; `v0.1.0`–`v0.1.2`) |
| `../bench_v020/` | `v0.2.0` RTX 4090 and CPU benchmark harness (autotuner, element deduplication, vacuum box, `compute_torch`, `d3/kang/kk`) |

Examples (from the repository root):

```bash
bash contrib/slurm/build/build-d3only.sh sm89
bash contrib/slurm/build/submit_build.sh sym sm89
cd contrib/slurm/validate && sbatch submit.sbatch sym
```
