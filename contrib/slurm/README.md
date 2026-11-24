# SLURM helper scripts

Scripts used to build, validate and benchmark `d3/kang` next to existing ML-IAP (MACE) and
Symmetrix-XL LAMMPS builds on a SLURM cluster. They are examples: every cluster-specific setting
(install locations, partitions, GPU architectures, modules, conda environments, model files) is
in [`site.sh`](site.sh). Edit it, or copy it and point `KANGD3_SITE` at the copy; any variable can
also be set in the environment. They are not needed to install or use `d3/kang` (see the main README).
The `#SBATCH --partition=` lines in the `submit_*.sbatch` files name the partitions of the cluster
they were written on; change them to your own.

| directory | what it does |
|---|---|
| `build/` | `build-d3only.sh ARCH`: quick base-LAMMPS build with d3/kang only, incremental (about a minute after a change); `submit_build.sh mliap|sym ARCH`: copies an existing LAMMPS source tree into a new folder, runs `install.sh` on the copy and builds it on a CPU node |
| `validate/` | `sbatch submit.sbatch mliap|sym [data]`: single points and NVE MD of d3/kang (fp32, fp64) against a reference (SevenNet `pair_style d3` if the build has it, otherwise d3/kang fp64); summary in `results/` |
| `build/build-lib.sh ARCH` | builds libkangd3.so for Python (python/kangd3) |
| `build/build-laspd3.sh ARCH` | clones and builds LASP-D3 (libd3.so) for the comparison |
| `bench/submit_compare.sbatch` | compares KANG-D3 with other D3 codes from Python (contrib/compare) |
| `bench/` | `sbatch submit_bench.sbatch [sym]`: speed and GPU memory against system size, D3 alone or with MACE |

Examples (run from the repository root):

```bash
bash contrib/slurm/build/build-d3only.sh sm89          # quick D3-only build; re-run after git pull (incremental)
bash contrib/slurm/build/submit_build.sh sym sm89
cd contrib/slurm/validate && sbatch submit.sbatch sym
cd ../bench && sbatch submit_bench.sbatch && sbatch submit_bench.sbatch sym
```
