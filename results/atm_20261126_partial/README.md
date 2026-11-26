# ATM(3체항) 벤치마크 중간 스냅샷 (2026-11-26)

- **수집 시각**: `2026-11-26 15:28:54 KST` (`2026-11-26T06:28:54Z`)
- **잡 상태**:
  - `9880` (`py_atm_smoke.sbatch`, RTX 4090 `n028`): `n1`, `w1` 완료 및 `h1` `kangd3_fp64`/`kangd3` 완료 후 10분 walltime 제한으로 종료 (`torch_dftd`는 `n1`에서 CUDA OOM, 23,649 MiB).
  - `9881` (`lmp_atm.sbatch`, RTX 4090 `n028`): `RUNNING` (경과 1:48:58). `slab_pe` 완료(`fp64`는 `k=6` 900s 타임아웃 이후 `k=8,12,16` `SKIP`), `water85` `fp32` `k=1..4` 완료(`k=6` 진행 중).
  - `9882` (`py_atm.sbatch`, RTX 4090 `n025`): `RUNNING` (경과 1:16:41). `slab_pe` `n1..n4`(`lasp_d3`까지) 완료 (`n3` `simple_dftd3` 900s 타임아웃).

## 공통 실행 조건

- **장치 / 빌드**: RTX 4090 (`sm89`, `-p gpu`), LAMMPS `d3only-atm-sm89` (`bench/atm-3body` @ `4d588ca`), Python `libkangd3.so` (`feature_atm`), `lasp_d3` / `lasp_d3_fp64`, `simple_dftd3` (`OMP_NUM_THREADS=6`).
- **이론 / 컷오프**: D3(BJ) PBE, 분산 50.2021628 Å, CN 21.1670904 Å, ATM(`three_body yes`) 21.1670904 Å (`rcut3`).
- **LAMMPS**: 정적 좌표(`STATIC=1`), 60-step 워밍업(`kernel auto` 튜닝 포함) 후 20-step Loop time 기준 `ms/step`, 최대 3회 중앙값 (1회 경과 >300 s이면 1회).
- **Python (`compare_d3.py`)**: 튜닝 완료까지 워밍업 후 `--repeat 5` 중앙값. `dE/atom`과 `max dF` 기준은 `kangd3_fp64`.

## 1. LAMMPS ATM 중간 결과 (`lmp-atm-9881`)

| 구조 | 변형 | k | 원자 수 | 완료 회수 | 중앙값 (ms/step) | 범위 (min–max) | GPU Peak (MiB) | 비고 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `slab_pe` | `kang-fp32-atm` | 1 | 440 | 3 | 42.744 | 42.736–42.819 | 436 | 정상 |
| `slab_pe` | `kang-fp32-atm` | 2 | 1,760 | 3 | 164.713 | 164.331–165.115 | 486 | 정상 |
| `slab_pe` | `kang-fp32-atm` | 3 | 3,960 | 3 | 372.513 | 371.900–374.509 | 486 | 정상 |
| `slab_pe` | `kang-fp32-atm` | 4 | 7,040 | 3 | 644.165 | 643.885–644.580 | 486 | 정상 |
| `slab_pe` | `kang-fp32-atm` | 6 | 15,840 | 3 | 1,436.005 | 1,435.660–1,436.550 | 488 | 정상 |
| `slab_pe` | `kang-fp32-atm` | 8 | 28,160 | 3 | 2,497.020 | 2,494.565–2,498.240 | 492 | 정상 |
| `slab_pe` | `kang-fp32-atm` | 12 | 63,360 | 1 | 5,250.700 | - | 502 | >300s 단회 |
| `slab_pe` | `kang-fp32-atm` | 16 | 112,640 | 1 | 9,211.000 | - | 518 | >300s 단회 |
| `slab_pe` | `kang-fp64-atm` | 1 | 440 | 3 | 403.619 | 403.618–403.646 | 462 | 정상 |
| `slab_pe` | `kang-fp64-atm` | 2 | 1,760 | 3 | 1,502.090 | 1,501.960–1,506.220 | 548 | 정상 |
| `slab_pe` | `kang-fp64-atm` | 3 | 3,960 | 3 | 3,380.310 | 3,377.445–3,380.925 | 548 | 정상 |
| `slab_pe` | `kang-fp64-atm` | 4 | 7,040 | 1 | 5,840.500 | - | 550 | >300s 단회 |
| `slab_pe` | `kang-fp64-atm` | 6 | 15,840 | 1* | (14,426.067) | - | 556 | warmup 후 900s `exit=124`; `k>=8` `SKIP` |
| `water85` | `kang-fp32-atm` | 1 | 255 | 3 | 61.378 | 61.371–61.392 | 430 | 정상 |
| `water85` | `kang-fp32-atm` | 2 | 2,040 | 3 | 460.394 | 460.277–460.450 | 522 | 정상 |
| `water85` | `kang-fp32-atm` | 3 | 6,885 | 3 | 1,536.340 | 1,536.185–1,536.610 | 522 | 정상 |
| `water85` | `kang-fp32-atm` | 4 | 16,320 | 1 | 3,580.050 | - | 524 | >300s 단회 |

세부 raw 로그 파싱 결과: `lmp-atm-9881/status.tsv`, `lmp-atm-9881/lammps_loop.tsv`, `lmp-atm-9881/tuner.txt`.

## 2. Python 비교 중간 결과 (`py-atm-9882`, `py-atm-smoke-9880`)

### `slab_pe` `n1–n4` (`py-atm-9882`, `progress_slab_pe.txt`)

| 셀 | 원자 수 | 구현 | ms/call | GPU MiB | dE/atom (eV) | max dF (eV/Å) | 비고 |
|---|---:|---|---:|---:|---:|---:|---|
| `n1` | 440 | `kangd3` (fp32) | 44.33 | 435 | 1.19e-08 | 7.32e-08 | vs `kangd3_fp64` 418.06 ms |
| `n1` | 440 | `lasp_d3` | 1,872.29 | 439 | 2.41e-06 | 2.55e-05 | vs `lasp_d3_fp64` 5,284.09 ms |
| `n1` | 440 | `simple_dftd3` | 20,697.19 | 0 | 2.91e-09 | 3.30e-09 | CPU 6T 참고용 |
| `n2` | 1,760 | `kangd3` (fp32) | 170.21 | 485 | 5.44e-09 | 7.07e-08 | vs `kangd3_fp64` 1,561.37 ms |
| `n2` | 1,760 | `lasp_d3` | 5,916.44 | 439 | 4.37e-06 | 7.13e-06 | vs `lasp_d3_fp64` 19,547.70 ms |
| `n2` | 1,760 | `simple_dftd3` | 89,199.43 | 0 | 2.91e-09 | 3.30e-09 | CPU 6T 참고용 |
| `n3` | 3,960 | `kangd3` (fp32) | 384.73 | 485 | 6.88e-09 | 7.27e-08 | vs `kangd3_fp64` 3,488.95 ms |
| `n3` | 3,960 | `lasp_d3` | 20,009.20 | 439 | 5.51e-06 | 8.45e-06 | vs `lasp_d3_fp64` 68,770.47 ms (`simple_dftd3` timeout) |
| `n4` | 7,040 | `kangd3` (fp32) | 665.63 | 485 | 8.31e-09 | 7.52e-08 | vs `kangd3_fp64` 6,037.35 ms |
| `n4` | 7,040 | `lasp_d3` | 49,407.98 | 439 | 5.60e-06 | 8.53e-06 | `lasp_d3_fp64` 진행 중 |

### 소형 3구조 스모크 (`py-atm-smoke-9880`, `progress_smoke.txt`)

- `w1` (255원자): `kangd3` 61.44 ms (`dF_max=3.74e-08`), `kangd3_fp64` 570.48 ms, `lasp_d3` 3,081.39 ms (`3.20e-07`), `lasp_d3_fp64` 7,815.07 ms, `simple_dftd3` 27,193.55 ms.
- `h1` (256원자): `kangd3` 46.83 ms (`dF_max=9.93e-08`), `kangd3_fp64` 413.58 ms.
- `torch_dftd`: `n1`에서 CUDA OOM (`23,649 MiB`, 23.52 GiB 한도 초과).

## 3. 처리량 진단 및 최적화 가설 (`feat/atm-kernel-perf`)

- 현재 `kangd3` fp32 ATM은 `slab_pe` `k=4..16`에서 원자당 ~`82–94 µs`(`~1.6e10` triples/s 수준)로 `fp64` 대비 `~9.0–9.4×` 빠르나 RTX 4090 FP32 이론 성능(`~64×` vs FP64) 대비 낮다.
- 주요 병목 원인 후보(`src/d3_kang_core.h`, `src/d3_kang_gpu.cuh`):
  1. `atm_triple`가 매 삼체항마다 `double *acc`에 배정밀도 상수(`0.5`, `2.0`, `1.0/3.0`)로 직접 누산하여 RTX 4090에서 FP64 파이프라인(`1/64` 처리량)을 유발함.
  2. `atm_triple_term`이 매 삼체항마다 `d3_cbrt(r0prod)`를 계산함 (`cbrt(r0ab)` 사전 테이블로 치환 가능).
  3. 매 삼체항마다 전역 메모리 `v.G[B.j ...]`를 반복 참조함 (프로파일링 결과에 따라 타일 내 `p` 캐싱 검토).
- 위 최적화는 후속 브랜치 `feat/atm-kernel-perf`에서 프로파일링 및 커널 개선으로 검증한다.
