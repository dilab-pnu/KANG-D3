# KANG-D3 ATM 최종 벤치마크 요약 (2026-11-26)

- **환경**: NVIDIA GeForce RTX 4090 (24 GB, driver 580.105.08), CUDA 12.8
- **조건**: PBE-D3(BJ), dispersion cutoff = 50.2021628 A, CN cutoff = 21.1670904 A, ATM on (s9 = 1, rcut3 = 21.1670904 A)
- **LAMMPS ATM 잡**: `9909` (`slab_pe`), `9910` (`water85`), `9908` (`hea`) — `d3only-atm2-sm89` (`develop` @ `4f19db3`)
- **Python ATM 잡**: KANG-D3(`kangd3`, `kangd3_fp64`)는 `9911`, LASP-D3/simple-dftd3는 `9882`, `torch_dftd` OOM 기록은 `9880`

## LAMMPS ATM 최대 완료 규모 (RTX 4090)

| 구조 | 변형 | 최대 k | 원자 수 | steady ms/step | peak - idle MiB |
|---|---|---:|---:|---:|---:|
| slab_pe | kang-fp32-atm | 16 | 112,640 | 3544.83 | 517 |
| slab_pe | kang-fp64-atm | 4 | 7,040 | 5481.05 | 549 |
| water85 | kang-fp32-atm | 8 | 130,560 | 8834.85 | 553 |
| water85 | kang-fp64-atm | 2 | 2,040 | 4054.41 | 609 |
| hea | kang-fp32-atm | 8 | 131,072 | 9206.50 | 547 |
| hea | kang-fp64-atm | 2 | 2,048 | 3061.37 | 581 |

## Python ATM 비교 요약

| 구조 | 구현 | 최대 완료 셀 (원자 수) | ms/call (k=1) | 최대 dF (eV/A) |
|---|---|---|---:|---:|
| slab_pe | kangd3 | n16 (112,640) | 19.24 | 7.62e-08 |
| slab_pe | kangd3_fp64 | n4 (7,040) | 393.98 | 0.00e+00 |
| slab_pe | lasp_d3 | n4 (7,040) | 1872.29 | 2.55e-05 |
| slab_pe | lasp_d3_fp64 | n3 (3,960) | 5284.09 | 2.55e-05 |
| slab_pe | simple_dftd3 | n2 (1,760) | 20697.19 | 3.30e-09 |
| water85 | kangd3 | w8 (130,560) | 31.16 | 4.10e-08 |
| water85 | kangd3_fp64 | w2 (2,040) | 555.33 | 0.00e+00 |
| water85 | lasp_d3 | w3 (6,885) | 3187.95 | 3.39e-06 |
| water85 | lasp_d3_fp64 | w2 (2,040) | 8085.47 | 3.15e-07 |
| water85 | simple_dftd3 | w1 (255) | 26352.52 | 3.51e-09 |
| hea | kangd3 | h8 (131,072) | 32.03 | 1.10e-07 |
| hea | kangd3_fp64 | h3 (6,912) | 403.00 | 0.00e+00 |
| hea | lasp_d3 | h3 (6,912) | 2875.89 | 3.73e-05 |
| hea | lasp_d3_fp64 | h2 (2,048) | 7170.80 | 6.40e-07 |
| hea | simple_dftd3 | h1 (256) | 20984.13 | 1.26e-08 |

- 생성된 행 수: `lammps_atm.tsv`=28, `python_atm.tsv`=102, `rcut3.tsv`=36, `failures.tsv`=25
