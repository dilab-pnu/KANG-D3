# KANG-D3 ATM 벤치마크 플랜 (다른 AI 전달용)

작성: 2026-11-25. 저장소 `polar2251/KANG-D3`, 브랜치 `develop`(caff66d)에서 시작한다.
용어: **저장소**=GitHub, **로컬**=PC(`C:\Users\yeol\Desktop\my_work\1_KANG_D3\1_KANG-D3_git`), **서버**=`ssh hpc`.

## 0. 목표

pair_style `d3/kang`(GPU DFT-D3)에 추가한 ATM(3체) 항의 **속도·메모리·규모**를 측정한다. 정확도는 이미 끝났다(§2).

## 1. 지켜야 할 규칙 (사용자 지시)

- 응답·문서: 한국어, 짧게(표·불릿). 에너지는 **eV**(kJ/mol 쓰지 않는다).
- **최종 비교 벤치마크(A6000, maxq, Python 비교 등)는 맨 마지막.** 지금은 동작 확인용만 먼저.
- `sbatch --time`은 예상의 **2~4배**로 넉넉하게. (TIMEOUT으로 재실행한 적이 있다.)
- 서버: 로그인 노드에서 무거운 일 금지(`sbatch`). **큰 복사·tar·백업은 마스터(로그인) 노드에서**, 잡 안에서 하지 않는다(`cp -a`가 1시간 40분 멈춘 적 있음).
- 삭제·덮어쓰기·대량 제출은 사용자에게 먼저 확인.
- 커밋: 작성자 `Huiyeol Lee`, 커밋 한 번에만 `-c user.name="Huiyeol Lee" -c user.email=polar2251@users.noreply.github.com`. 커밋 메시지·PR 본문에 **Claude 표기 금지**(`Co-Authored-By`, "Generated with Claude Code" 등).
- 브랜치 → PR로 올린다. 머지는 사용자가 말했을 때만.
- ATM 비교는 **RTX 4090(`gpu` 파티션, sm89) 기준**으로만(사용자 결정). 다른 GPU는 마지막에 선택.
- `examples/_structures.png`는 커밋하지 않는다. `results/*.txt`는 gitignore.

## 2. 이미 된 것 (다시 하지 않는다)

| 항목 | 결과 | 위치 |
|---|---|---|
| ATM 정확도 vs simple-dftd3(fp64, 기준) / LASP-D3 | KANG fp32: 힘 ≤1e-7 eV/Å, 압력 ≤2e-3 bar. LASP fp32: 힘 ≤2.6e-5 eV/Å | `results/atm_compare.json/.png`, `contrib/compare/compare_atm.py`, `plot_atm.py` |
| ATM 속도 (4090, E+F+응력 1회) | KANG fp32 ATM 켬 50~66 ms, LASP 1.9~3.2 s, simple-dftd3(CPU) 21~26 s | `results/atm_time.json`, `contrib/compare/time_atm.py` |
| 후보 선정·torch-dftd 제외 이유 | torch-dftd는 삼체 조합을 전부 메모리에 올려 4090(24 GB)에서 OOM | `contrib/compare/ATM_candidates.md` |
| ATM 이웃 수 계산 오버헤드 | 건너뛰어도 1.2~1.7 % 절감 → 개선하지 않기로 함 | (기록만) |

주의: 위 속도 표에서 KANG·LASP는 fp32, simple-dftd3는 fp64 CPU(2스레드)라 **정밀도·장치가 같지 않다**. simple-dftd3는 참고용.

## 3. 구조와 크기 사다리

구조(`examples/`, 서버 `~/1_KANG_D3/develop/examples/`):

| 이름 | 원자 | 셀 | 복제 |
|---|---|---|---|
| `slab_pe.data` | 440 (Al 6층 + 폴리에틸렌, 타입 1 Al/2 C/3 H) | 11.455 × 14.881 × 160 Å | k×k×1 |
| `water85.data` | 255 (O/H) | 13.66 Å 정육면체 | k×k×k |
| `hea_fcc_n4_256.data` | 256 (Cr Mn Fe Co Ni) | 14.4 Å 정육면체 | k×k×k |

사다리 k = 1 2 3 4 6 8 12 16 24 32 48 64 (모든 스크립트 공통).
- `bench_sym.sh`(MACE+D3): slab 1–16, hea/water 1–8 (~10만 원자까지).
- `bench_d3.sh`(D3만): slab 1–48, hea/water 1–16 (~100만 원자까지).
- `bench_maxatoms.sh`(HEA n×n×n): NS = 16 24 32 48 64 96.
- `bench_maxatoms_sym.sh`(slab n×n×1): NS = 16 24 32 48 64.

컷오프(전 코드 동일): 분산 50.2021628 Å, CN 21.1670904 Å, ATM 21.1670904 Å.
pair_style 옵션: `d3/kang bj pbe cutoff 50.2021628 cn_cutoff 21.1670904 three_body yes rcut3 21.1670904 [timing yes]`.
(`rcut3` 기본값은 min(21.1670904, cn_cutoff), cn_cutoff를 넘을 수 없다.)

## 4. 서버 환경

- GPU 파티션: `gpu`(4090, sm89), `a6000`(sm86), `bw300`/`bw600`(sm120). 스크립트는 파티션에서 ARCH를 자동 결정(`contrib/slurm/site.sh`).
- **ATM이 들어 있는 LAMMPS 빌드(sm89만):**
  - D3만: `~/lammps/builds/d3only-atm-sm89/install/bin/lmp`
  - Symmetrix 0.1.2 + ATM: `~/lammps/builds/sym-0.1.2-atm-sm89/lammps-install/bin/lmp`  (**기준선**)
  - Symmetrix 0.2.0 + ATM: `~/lammps/builds/sym-0.2.0-sm89/lammps-install/bin/lmp` (RTX 4090 LAMMPS MACE+KANG ATM 검증 잡 9833 완료. ASE 내장 D3Correction은 별도 검증 대상)
  - sm86/sm120 빌드에는 ATM이 없다(필요하면 새로 빌드).
- 스크립트의 빌드 선택: `LMP_BIN=<위 경로>` 환경변수로 덮어쓴다. 0.2.0은 `KANGD3_SYM_VER=0.2.0`도 가능.
- Python 비교 환경: conda `d3cmp`(dftd3), `mace`. 라이브러리 `python/kangd3/libkangd3.so`. LASP-D3: `~/lammps/external/LASP-D3/libd3.so`(fp32), double 빌드 `~/lammps/external/LASP-D3_fp64/libd3.so`(`LASPD3_DOUBLE=1`).
- 체크아웃: `~/1_KANG_D3/develop`(develop). 새 작업은 별도 worktree/브랜치. 서버 브랜치는 남겨 둔다.
- 노드 주의: **n008은 빌드가 멈춘 적이 있다**(원인 미확인). 의심되면 `--exclude=n008`.
- 서버에서 `sleep` 폴링 대신 `squeue`/`sacct` 확인, 끝날 때까지는 until 루프로 기다린다.

## 5. 벤치마크 항목 (이 순서)

**먼저 필요한 스크립트 수정(저장소 변경, 브랜치 `bench/atm-timing` 등):**
`bench_d3.sh`, `bench_sym.sh`, `bench_maxatoms*.sh`에 환경변수 `ATM=1`을 추가해서 `d3args`에 `three_body yes rcut3 ${RCUT3:-21.1670904}`를 붙이고, 결과 파일명/`info.txt`에 `atm=on|off`, `rcut3`를 기록한다. 기본값은 `ATM=0`(기존 동작 유지). `report_bench.py`는 태그 `n<k>_<variant>` 형식을 파싱하므로 **태그 형식을 바꾸지 말 것**(구조·ATM 정보는 info.txt와 결과 파일명에).

| # | 항목 | 어떻게 | 확인할 것 |
|---|---|---|---|
| B1 | 동작 확인(짧게) | 0.1.2+ATM 빌드로 `bench_d3.sh` STRUCT=slab SIZES="1 2" ATM=0/1 | ATM 켠 LAMMPS 실행이 에러 없이 돈다, 에너지가 단일점 결과와 맞다 |
| B2 | D3만, 크기별 | `bench_d3.sh` 3구조 × ATM 끔/켬 × kang thread/block/auto | ms/step, ATM 켬/끔 비율, 규모 의존(원자당 이웃 수 때문에 컷오프 안 이웃 약 2300~4000개) |
| B3 | MACE+D3 | `bench_sym.sh` 3구조 × (MLIP만, +d3, +d3/kang ATM 끔, +d3/kang ATM 켬) | ATM이 전체 시간에서 차지하는 비율 |
| B4 | 최대 원자수 | `bench_maxatoms.sh`, `bench_maxatoms_sym.sh` ATM=1 | 메모리(ATM 리스트 상한 2 GiB 때문에 블록 수가 줄어든다), 실패 지점 |
| B5 | rcut3 의존 | RCUT3 = 8 12 16 21.1670904, slab·water·hea 각 1 cell | 시간 vs rcut3, (정확도는 `D3CMP_RATM` 환경변수로 `compare_atm.py` 재사용) |
| B6 | 정밀도 맞춘 비교 | `time_atm.py`에 KANG fp64, LASP double 추가해 같은 정밀도끼리 | fp64 vs fp64, fp32 vs fp32 표. simple-dftd3는 CPU 참고용 표기 |
| B7 | Symmetrix 0.2.0 | B3를 0.2.0 빌드로 반복 | 0.1.2 대비 시간·에너지 차이, JIT 오류 여부 |
| B8 | (마지막) 다른 GPU | `a6000`/`bw300`: ATM 빌드를 새로 만든 뒤 B2·B3 | 사용자가 요청할 때만 |

공통 설정: `NSTEPS` 20(기본), 정적 원자(`STATIC=1` 기본), `TLIMIT` 1200 s/실행 → 큰 ATM 구성은 올려서 쓴다. `--time`은 예상의 2~4배. ATM 켠 100만 원자 규모는 호출당 분 단위일 수 있으니 B2의 ATM 켬 사다리는 **먼저 작은 크기로 시간을 재고** 상한을 정한다(처음부터 100만 원자로 가지 않는다).

## 6. 결과 기록

- 각 스크립트가 `results/bench_{d3,sym}_<struct>_<ARCH>_<JOB>.txt`를 만든다(gitignore). 의미 있는 요약은 표로 정리해 `results/*.json` 또는 `docs`에 커밋.
- 보고 형식: 표 + 한 줄 해석. 측정하지 않은 것은 "미확인"으로 적는다. 추정과 실측을 구분한다.
- 비교 상대·정밀도·장치·컷오프를 항상 표에 적는다(같은 조건이 아니면 "참고용").

## 7. 하지 말 것

- torch-dftd 등 수정해서 쓰기(수정 없이 쓸 수 없으면 제외로 기록).
- 기준선을 0.2.0으로 바꾸기(기준선은 0.1.2, 0.2.0은 B7에서만 비교).
- ATM drift(MD 중 에너지 보존) 측정: MACE 모델 특성이라 사용자가 제외했다.
- 사용자 확인 없이 머지, 푸시된 이력 재작성, 서버 파일 삭제.


## 8. 실행 및 판정 기준

- B1은 D3 전용 sm89 ATM 바이너리, slab, auto 커널(`VARIANTS=3`), 정적 좌표, k=1·2에서 ATM 끔/켬을 각각 실행한다. 각 실행의 종료 코드, 원자 수, 유한한 step 0 PE(eV)를 확인한다. 같은 구조·컷오프의 단일점과 비교하고 복제 셀은 셀 수로 나눈다. 소스 커밋과 바이너리 경로를 함께 기록한다.
- B2부터 동일한 크기·커널·정밀도의 켬/끔을 짝짓는다. 초기화와 run 0을 제외한 Loop time으로 ms/step을 구한다. B3의 Symmetrix 입력은 NVE이므로 정적 B2와 구분한다.
- B4의 마지막 성공 크기와 첫 실패 크기, 시간 제한, CUDA 메모리 오류, 기타 실행 오류를 따로 기록한다. GPU 메모리는 샘플링 관측값이다.

### B1 실측 (2026-11-25)

RTX 4090, D3 전용 fp32 auto, 정적 slab, 2 steps. 바이너리 `~/lammps/builds/d3only-atm-sm89/install/bin/lmp`. 분산/CN/ATM 컷오프는 각각 50.2021628/21.1670904/21.1670904 Å.

| 원자 수 | ATM 끔 PE (eV), 잡 9829 | ATM 켬 PE (eV), 잡 9830 |
|---:|---:|---:|
| 440 | -52.244482 | -50.502092 |
| 1760 | -208.97793 | -202.00837 |

네 실행 모두 rc=0. 440원자 ATM 기여는 +1.742390 eV. 기존 simple-dftd3 CPU fp64 단일점은 +1.742388 eV (서버 `~/1_KANG_D3/feature_atm/atm_compare_codata.txt`). 1760원자 PE를 4로 나누면 두 설정 모두 440원자 PE와 0.000001 eV 이내로 일치한다.

## 9. 논문용 벤치마크 확정안 (2026-11-26)

이 절은 앞 절의 개발용 사다리 및 기본값보다 논문 측정에서 우선한다. 기존 논문의 기여는 장거리 2체 D3의 셀 순회, 메모리 사용량 및 커널 튜닝이다. 그림 4–6과 표 2의 2체 기준을 재측정하고 표 3·그림 7에서 MACE 결합 효과를 갱신한다. ATM은 동일 좌표에서 측정하는 확장 항목이다.

| 비교 | 대상과 측정값 |
|---|---|
| LAMMPS 2체 | RTX 4090에서 KANG auto, SevenNet, MarcD3 Kokkos half list. CPU dispersion/d3는 6 MPI rank 참고값. mix32와 fp64를 표시하고 ms/step과 idle 차감 peak MiB를 기록한다. |
| Python 단일점 | KANG, LASP, torch-dftd, NVIDIA ALCHEMI 직접합. 정확도 기준은 CPU fp64 simple-dftd3. E/F/응력 출력을 맞춰 동기화된 ms/호출을 보고하고 기존 E/F 표와 출력 차이를 명시한다. FourierD3는 정확도 대비 속도 별도 비교. |
| MACE | 0.1.2 LAMMPS 비교를 유지한다. 주 MACE 및 KANG 비교는 0.1.2에서 수행한다. 내장 D3Correction만 0.2.0 ASE에서 측정하며, 보정 추가 비용을 위해 같은 0.2.0 ASE의 MACE 단독 대조군도 측정한다. 좌표 갱신·skin·그래프 재구축 횟수와 KANG 측까지 포함한 전체 스텝 시간을 기록한다. 내장 실공간 D3는 2체까지 지원한다. |
| ATM | KANG과 LASP의 끔/켬을 같은 장치·출력·명목 정밀도끼리 측정하고 혼합 누산 및 LASP double 재빌드를 명시한다. E/F/응력의 2체, 전체, 차분을 simple-dftd3와 대조한다. torch-dftd OOM은 관측 조건을 병기한다. |
| GPUMD (SI) | HEA 108원자와 32,000원자를 첫 시험점으로 한다. 5개 원소를 지원하는 동일 NEP에서 고정 좌표 D3 on/off 차분과 MACE+KANG의 대응 차분을 ms/step으로 비교한다. 같은 좌표 단일점에서 차분 E/F/virial을 먼저 검증한다. 엔진 전체 시간비와 백분율은 엔진 간 순위에 사용하지 않는다. |

- PBE-D3(BJ), 분산 50.2021628 Å, CN 21.1670904 Å, ATM 사용 시 21.1670904 Å. 표준 조건 불일치(예: CN 처리)는 별도 표기한다. rcut3 민감도는 8, 12, 16, 21.1670904 Å로 별도 측정한다.
- 기존 논문 재측정에는 SI S3 원본을 쓴다. HEA는 data/structures의 각 n별 독립 파일을 그대로 읽고 SIZES=1로 둔다. 물은 81원자 및 648원자 기준 셀, slab은 최종 1,002원자·60 Å 기준 셀이다. 기존 SI의 동일 좌표 160 Å slab 절차와 원본 로그를 대조한다. 주기경계를 가로지른 slab은 진공 확장 전에 연속된 좌표로 복원해야 한다.
- 추가 구조는 440원자·160 Å slab, 255원자 water, 256원자 HEA로 표시한다. LASP 셀 리스트는 세 방향 수직 높이 모두 150.6064884 Å 이상에서 사용한다. 440원자 slab은 k=12와 16, 원고의 24.3 Å slab은 z=160 Å일 때 k=7부터 셀 리스트 조건을 충족한다. 실제 셀과 분기, 실패 이유를 기록한다.
- 정적 D3는 원고 기준 측정 100 step, 일반 워밍업 20 step, KANG 60 step 이후 튜닝 종료 여부 확인, 단계 timing off. 독립 3회 중앙값과 범위를 기록한다. 원고 SI의 고비용 단회 예외는 각 행에 반복 수를 표시한다. 진단용 timing on은 별도 실행한다. MACE MD는 같은 초기 좌표·속도, 300 K NVE, 1 fs.
- RTX 4090 한 장에서 같은 크기끼리 비교하고 2체와 ATM의 한계는 각각 찾는다. 입력 SHA256, 버전·빌드·GPU, 실패 코드, 마지막 성공·첫 실패와 실제 원자 수를 저장한다. 시간 제한과 OOM을 구분한다. 공통 조건별 가장 빠른 외부 구현과 가장 큰 규모까지 성공한 구현을 본문에 반영한다.
- 순서: 구조와 소규모 정확도 확인 → 예비 측정 → 2체 재측정 → ATM 및 MACE → 최대 규모 → 외부 최종 비교. 대량 제출은 별도 확인 후 진행한다.
- 첫 D3 시험은 bench_d3.sh에서 STRUCT=hea, DATA=<hea_fcc_n3_108.data 절대 경로>, SIZES=1, VARIANTS=3, STATIC=1, ATM=0 또는 1, WARMUP=60, NSTEPS=100, TIMING=no로 구성한다. D3-only sm89 ATM 바이너리를 LMP_BIN으로 지정한다. GPUMD NEP 모델 선정, 0.2.0 sm89 내장 D3 실행, 원고 slab 좌표 이력 검증은 예비 시험에서 확인한다.

### 서버 이전 후 재개 (2026-11-26)

- 서버 기준 develop은 860f1e3. LAMMPS 설치는 ~/lammps/builds/, LASP-D3·GPUMD는 ~/lammps/external/, Symmetrix 0.2.0 소스·venv는 ~/lammps/src/ 아래에 있다. MarcD3 빌드는 marcd3-double-sm89 및 marcd3-single-sm89이다.
- RTX 4090 잡 9833에서 Symmetrix 0.2.0 LAMMPS + KANG ATM 검증 완료. 같은 버전의 ASE 내장 D3Correction은 별도 시험한다.
- GPUMD v5.9.1 네이티브 실행 파일은 ~/lammps/external/build-sym-gpumd-5.9.1-sm89/source/src/gpumd이다. 잡 9834의 layout-9834-off/on에서 NEP89, HEA 108원자, 분산/CN 12/6 Å 결과가 이전 전 잡 9832의 thermo.out과 각각 바이트 단위로 일치했다.
- GPUMD 소형 셀 경로의 원자당 이웃 상한은 10,000이다. 50.2021628 Å에서 본 HEA의 이웃은 45,442개이므로 해당 경로의 50 Å 측정은 제외한다. SI에서 GPUMD를 비교할 때는 양쪽 12/6 Å의 별도 표를 사용하고 표준 컷오프 속도비에 합산하지 않는다.


### Symmetrix 버전 결정 (RTX 4090, 잡 9836)

주 MD 비교는 0.1.2, 내장 D3와 그 자체 대조군은 0.2.0으로 고정한다. slab_pe 440원자, MACE-MPA-0 medium float32, NVE 1 fs, 초기 300 K와 같은 seed, 60 step 뒤 연속 100-step 세 구간 중앙값이다.

| 모드 | 0.1.2 / 0.2.0 ms/step | 360 step 총에너지 변화 0.1.2 / 0.2.0 (eV) |
|---|---|---|
| MACE 단독 | 2.053 / 3.945 | +0.139584 / +0.139581 |
| + KANG 2체 | 2.879 / 4.780 | +0.139505 / +0.139500 |
| + KANG 2체 및 ATM | 48.897 / 50.834 | +0.139591 / +0.139588 |

로그 및 실행 스크립트: ~/1_KANG_D3/feature_atm/atm_sym_runs/version-9836. 짧은 slab 시험에서 에너지 차이는 유사하지만 MACE 단독 및 2체가 느려 기존 기준선을 유지한다. 서로 다른 버전 전체 시간비를 D3 구현 속도비로 해석하지 않는다.
