# Benchmark Suite (`contrib/bench_v010/`)

Scripts used to generate the benchmark tables archived in [`results/v0.1.2/`](../../results/v0.1.2/) (and prior `v0.1.0`/`v0.1.1` releases).
All suites evaluate PBE-D3(BJ) (`cutoff = 50.2021628` Å, `cn_cutoff = 21.1670904` Å) on the three canonical unit cells in [`examples/`](../../examples/) (`al_alkane.data`, `water.data`, `hea.data`) replicated across tiers `T1–T8` (255 to 1,048,576 atoms).

## Suites

| Script | Scope | Output TSV(s) |
|---|---|---|
| `suite_a_lammps_2body.py` | Two-body LAMMPS throughput & VRAM (`T1–T8`) | `suite_a_{al_alkane,water,hea}.tsv` |
| `suite_b_python_2body.py` | Two-body Python throughput, VRAM & force parity (`T1–T8`) | `suite_b_d3cmp.tsv`, `suite_b_symx.tsv` |
| `suite_c_atm.py` | Three-body ATM scaling (`T1–T6`) & `rcut3` sweep (`T1`) | `suite_c_lammps_atm.tsv`, `suite_c_python_atm.tsv`, `suite_c_rcut3.tsv` |
| `suite_d_mace.py` | Coupled 300 K NVE MACE-MPA-0 + `d3/kang` (`T1–T6`) | `suite_d_mace.tsv` |
| `suite_e_crossgpu.py` | Cross-GPU 80-point oracle parity & `VdwMinBlocks` ablation | `suite_e_oracle_<gpu>.tsv`, `suite_e_minblocks_<gpu>.tsv` |

## Usage

Configure cluster paths and environments in `contrib/slurm/site.sh` (or via environment variables such as `KANGD3_BENCH_BASE`, `KANGD3_LMP`, `KANGD3_LIB`, `LASPD3_LIB`, `LASPD3_LIB_FP64`, `KANGD3_MACE_MODEL`), build the benchmark binaries with `build_v010.sbatch`, and submit the corresponding `run_suite_{a..e}.sbatch` scripts. Each script writes a SHA-256 provenance `manifest.json` alongside its TSV output.
