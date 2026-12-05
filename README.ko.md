# KANG-D3

**LAMMPS 및 Python을 위한 커널 가속 선형 확장 GPU DFT-D3 엔진**

- **K**ernel-**A**ccelerated: 전용 CUDA 커널과 실시간 이중 앵커 오토튜닝으로 실공간 DFT-D3 전체 계산 가속
- **N**-linear **G**PU: 이웃 리스트 없는 공간 셀 순회로 백만 원자 초과 2체 계산에서도 GPU 메모리 697 MiB(`mixed`) / 879 MiB(`fp64`) 이내 유지
- **버전**: `v0.1.0` (GNU GPL-2.0)

[English README](README.md)

## 목차

- [작동 원리](#작동-원리)
- [지원 기능](#지원-기능)
- [요구 사항](#요구-사항)
- [설치](#설치)
  - [conda 환경 빠른 준비 (루트 권한 불필요)](#conda-환경-빠른-준비-루트-권한-불필요)
  - [GPU 아키텍처 (`CMAKE_CUDA_ARCHITECTURES` / `CUDAARCHS`)](#gpu-아키텍처-cmake_cuda_architectures--cudaarchs)
  - [1. Python & ASE (`pip`, 가장 빠른 시작)](#1-python--ase-pip-가장-빠른-시작)
  - [2. LAMMPS 단독 빌드 (`d3/kang`)](#2-lammps-단독-빌드-d3kang)
  - [3. MLIP 연동 LAMMPS 빌드 (MACE / Symmetrix-XL / Kokkos ML-IAP / SevenNet)](#3-mlip-연동-lammps-빌드-mace--symmetrix-xl--kokkos-ml-iap--sevennet)
  - [4. 독립 C 라이브러리 (`libkangd3.so`)](#4-독립-c-라이브러리-libkangd3so)
  - [설치 검증](#설치-검증)
  - [문제 해결](#문제-해결)
- [사용법](#사용법)
- [최적화 옵션](#최적화-옵션)
- [정확도](#정확도)
- [성능](#성능)
- [Python 및 C 라이브러리](#python-및-c-라이브러리)
- [개발 및 저장소 구조](#개발-및-저장소-구조)
- [제한 사항](#제한-사항)
- [인용](#인용)
- [라이선스](#라이선스)

## 작동 원리

![KANG-D3 아키텍처, 오토튜닝 및 다종 GPU 확장성](docs/fig1_architecture.png)

1. **호스트 공간 셀 분할**: 원자를 주기 박스로 감싼 뒤 균일 입방 셀(`order`, `cxyz`, `cell_start`)로 정렬하고 셀 상대 좌표를 저장하여 `O(N N_neigh)` 쌍 리스트를 만들지 않습니다.
2. **Pass 1 (`r_cut,CN`)**: 분수 배위수 계산 및 가우시안 $C_6$ 보간 가중치 정규화를 `fp64`로 수행하고, $C_6^{ij} = \sum_a p_a(i) G_a(j, Z_i)$로 인수분해해 쌍별 지수 연산과 쌍 테이블을 제거합니다.
3. **Pass 2 (`r_cut,2`)**: 겹치는 셀을 즉시 순회하며 2체 에너지, 힘, 비리얼, $\partial E/\partial\mathrm{CN}$을 계산합니다.
4. **선택적 3체 ATM 패스 (`three_body yes` / `atm=True`)**: 상주 블록당 상한이 제한된 이웃 스크래치 버퍼(2 GiB 상한)와 128스레드 공유 메모리 타일로 3체 Axilrod-Teller-Muto(ATM) 항을 계산합니다.
5. **Pass 3 (`r_cut,CN`)**: 배위수 연쇄 법칙 힘과 비리얼을 누적합니다.

각 원자는 1~512개 GPU 스레드(`tpa`)가 분담하며, 부동소수점 아토믹 연산 없는 결정론적 `fp64` 이진 트리(`tpa = 1` 레지스터, `tpa = 2–32` 워프 셔플, `tpa = 64–512` 공유 메모리)로 부분합을 리덕션합니다.

## 지원 기능

- **감쇠 함수**: zero(`original`), Becke-Johnson(`bj`), 수정 zero/BJ(`zerom`, `bjm`; Smith et al., *J. Phys. Chem. Lett.* **7**, 2197, 2016)
- **범함수**: [dftd3-lib](https://github.com/dftbplus/dftd3-lib)의 전체 zero/BJ 범함수 및 D3M 8종 (**벤치마크는 PBE-D3(BJ) 기준**)
- **출력**: 2체 에너지, 힘, 전역·원자별 비리얼, 원자별 에너지 및 힘 전용 모드(Python `energy=False`, LAMMPS 비열역학 스텝 자동 적용)
- **3체 ATM**: 선택적 3체 Axilrod-Teller-Muto 분산 보정 (`three_body yes` / `atm=True`)
- **경계 조건**: 직교·삼사정계 박스, 축별 주기/비주기 경계, 절단 거리보다 작은 단위 셀 지원

## 요구 사항

| 항목 | 비고 / 검증 버전 |
|---|---|
| OS | Linux (또는 Windows WSL2) |
| NVIDIA GPU | Compute Capability >= 7.0 (RTX A6000 `86`, RTX 4090 `89`, RTX PRO 6000 Blackwell `120` 검증) |
| CUDA Toolkit (`nvcc`) | 12.8 / 13.0 (11.8+ 지원) |
| C++17 컴파일러 및 CMake | GCC >= 9 (GCC 12.1.1 검증), CMake >= 3.18 |
| Python (`kangd3` / ASE) | Python >= 3.9, `numpy >= 1.20` (`ase >= 3.22` 선택) |
| LAMMPS (`pair_style d3/kang`) | CMake 빌드 (`stable 30 Sep 2026` 검증), `units metal`, `atom_style molecular` 사용 시 `-D PKG_MOLECULE=ON` |

## 설치

[Python & ASE](#1-python--ase-pip-가장-빠른-시작) 또는 [LAMMPS](#2-lammps-단독-빌드-d3kang) 중 필요한 방식을 선택하세요.

**예상 설치 시간**: `libkangd3.so` 및 Python 패키지 컴파일(`pip install .`)은 8코어 기준 약 1–2분, `d3/kang`을 포함한 LAMMPS 전체 빌드는 패키지 구성에 따라 약 5–15분 소요됩니다.

### conda 환경 빠른 준비 (루트 권한 불필요)

```bash
conda create -n kangd3 -c conda-forge python=3.11 numpy cmake ninja cxx-compiler ase -y
conda activate kangd3

# HPC 클러스터에서는 CUDA 모듈을 로드하거나 CUDA_HOME을 지정:
module load cuda/12.8   # 또는: export CUDA_HOME=/usr/local/cuda; export PATH=$CUDA_HOME/bin:$PATH
nvcc --version
```

### GPU 아키텍처 (`CMAKE_CUDA_ARCHITECTURES` / `CUDAARCHS`)

GPU가 연결된 머신에서는 `nvidia-smi`로 아키텍처를 자동 감지합니다. GPU가 없는 로그인 노드에서는 `CUDAARCHS=<arch>`(또는 `-D CMAKE_CUDA_ARCHITECTURES=<arch>`)를 지정하세요. (`86`: RTX A6000/3090, `89`: RTX 4090/L40S, `90`: H100/H200, `120`: RTX PRO 6000 Blackwell)

### 1. Python & ASE (`pip`, 가장 빠른 시작)

```bash
git clone https://github.com/dilab-pnu/KANG-D3.git
cd KANG-D3
pip install .              # ASE 지원 포함 시 pip install ".[ase]"
```

GitHub에서 직접 설치:

```bash
pip install "git+https://github.com/dilab-pnu/KANG-D3.git"
```

- **GPU 없는 로그인 노드**: `CUDAARCHS=89 pip install --no-build-isolation ".[ase]"`
- **개발용 편집 설치**: `pip install --no-build-isolation -e ".[ase]"`

### 2. LAMMPS 단독 빌드 (`d3/kang`)

```bash
git clone --depth 1 https://github.com/lammps/lammps.git
git clone https://github.com/dilab-pnu/KANG-D3.git

bash KANG-D3/install.sh lammps

cd lammps
cmake -S cmake -B build \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_CUDA_ARCHITECTURES=89 \
  -D PKG_MOLECULE=ON \
  -D BUILD_MPI=ON
cmake --build build -j 8
./build/lmp -h | grep d3/kang
```

### 3. MLIP 연동 LAMMPS 빌드 (MACE / Symmetrix-XL / Kokkos ML-IAP / SevenNet)

기존 MLIP/Kokkos 빌드 전에 `bash KANG-D3/install.sh /path/to/lammps`로 소스를 패치한 뒤 평소와 같이 빌드하고, 입력 파일에서 `pair_style hybrid/overlay`로 결합합니다([examples/in.mlip_plus_d3.lmp](examples/in.mlip_plus_d3.lmp)).

### 4. 독립 C 라이브러리 (`libkangd3.so`)

```bash
cmake -S lib -B build-lib -D CMAKE_CUDA_ARCHITECTURES=89
cmake --build build-lib -j
export PYTHONPATH=$PWD/python
```

### 설치 검증

**예상 데모 실행 시간**: 아래 Python 물 분자 확인과 `examples/in.d3_only.lmp` 데모는 단일 GPU(RTX 4090 등)에서 각각 1초 미만, 전체 단위 테스트(`python/tests/test_kangd3.py`)는 약 10–30초 내에 완료됩니다.

```bash
python3 -c '
import numpy as np
from kangd3 import D3
d3 = D3(damping="bj", functional="pbe", device="gpu")
r = d3.compute([8, 1, 1], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], pbc=False)
print("E (eV):", round(r["energy"], 6), "F max:", round(float(np.abs(r["forces"]).max()), 6))
'
```

```bash
pip install dftd3
python3 python/tests/test_kangd3.py cpu
python3 python/tests/test_kangd3.py gpu
```

### 문제 해결

- **`nvcc not found`**: CUDA 모듈을 로드하거나 `CUDA_HOME` 및 `PATH`를 설정하세요.
- **`could not auto-detect an NVIDIA GPU`**: `CUDAARCHS=89` 또는 `-D CMAKE_CUDA_ARCHITECTURES=89`를 명시하세요.
- **`Unrecognized atom style 'molecular'`**: `-D PKG_MOLECULE=ON`으로 LAMMPS를 다시 빌드하세요.
- **`pair_style hybrid/overlay`에서 `zero` 오류**: Grimme zero 감쇠에는 `zero` 대신 `original`을 사용하세요.

## 사용법

```
pair_style d3/kang damping functional [keyword value ...]
pair_coeff * * element1 element2 ...
```

- `precision`: `fp32` (**mixed** 정밀도 호출: 셀 상대 `fp32` 쌍 연산 + `fp64` $C_6$ 가중치 및 `fp64` 아토믹 없는 리덕션, 기본값) 또는 `fp64` (전 구간 배정밀도).
- `three_body`: `yes` / `no` (3체 ATM 항 활성화, 기본 `no`), `rcut3` (기본 `min(21.1670904, cn_cutoff)`).

## 최적화 옵션

기본값이 모두 켜져 있으며, `kernel auto` 이중 앵커 오토튜닝이 RTX 4090(`sm_89`), RTX A6000(`sm_86`), RTX PRO 6000 Blackwell(`sm_120`)에서 80개 지점 오라클 대비 `mixed` 중앙값 `1.001–1.005×`, `fp64` 중앙값 `1.006–1.017×`를 달성합니다([results/v0.1.0/suite_e_oracle_4090.tsv](results/v0.1.0/suite_e_oracle_4090.tsv)).

## 정확도

- **단위 테스트**: 동일 Bohr–Å 상수 기준 CPU `fp64`와 `simple-dftd3` 간 상대 오차 에너지 `4e-15`, 힘 `4e-12`, 비리얼 `3e-12`.
- **시스템 규모 정합성 (`results/v0.1.0/`)**:
  - 2체 `mixed` 대 `fp64` (`T1–T8`, 최대 1,048,576 원자): 에너지 `<= 7.49e-8` eV/atom, 성분별 최대 힘 `<= 1.23e-7` eV/Å.
  - 2체 `fp64` 대 `simple-dftd3` (`T1–T4`, 12개 조건): 에너지 `<= 1.63e-9` eV/atom, 힘 `<= 1.41e-8` eV/Å.
  - 3체 ATM `mixed` 대 `fp64` (`T1–T3`): 에너지 `<= 2.28e-8` eV/atom, 힘 `<= 1.10e-7` eV/Å.

## 성능

모든 `v0.1.0` 벤치마크([contrib/bench_v010/](contrib/bench_v010/), 원시 데이터 [results/v0.1.0/](results/v0.1.0/))는 RTX 4090(24 GB)에서 PBE-D3(BJ)(`cutoff = 50.2021628` Å, `cn_cutoff = 21.1670904` Å) 조건으로 수행되었습니다.

![벤치마크 구조 및 LAMMPS 2체 처리 성능](docs/fig2_lammps.png)

![최대 GPU 메모리 및 완료 원자 수](docs/fig3_memory_reach.png)

- **2체 `T8` (~1.05M 원자, `mixed`)**: LAMMPS `212 / 382 / 442 ms/step`, Python `249 / 436 / 502 ms/call` (`al_alkane / water / hea`), 최대 VRAM `397–697 MiB` (`fp64` `397–879 MiB`).
- **3체 ATM (`r_cut,3 = 21.17` Å, `T1–T6`)**: `T6`(112,640–131,072 원자) `3.65–9.36 s/step`(LAMMPS), `3.56–9.19 s/call`(Python), 최대 VRAM `421–579 MiB`.
- **MACE-MPA-0 300 K NVE 결합 (`Symmetrix v0.1.2`, `fp32`, `T1–T6`)**: 2체 `mixed` `d3/kang` 추가 시 `T6` 기준 스텝 시간 `+12.8–14.4%`, 추가 VRAM `0–70 MiB` (기반 MLIP `8.7–11.1 GiB`).

![3체 ATM 확장성](docs/fig5_atm.png)

![MACE-MPA-0 결합 부하](docs/fig6_mace.png)

## Python 및 C 라이브러리

```python
from kangd3 import D3, KangD3Calculator

d3 = D3(damping="bj", functional="pbe")
r = d3.compute(numbers, positions, cell, pbc=True)
r["energy"], r["forces"], r["stress"]

f_only = d3.compute(numbers, positions, cell, pbc=True, energy=False)
d3_atm = D3(damping="bj", functional="pbe", atm=True, rcut3=20.0)
atoms.calc = KangD3Calculator(functional="pbe")
```

C API는 [lib/kangd3.h](lib/kangd3.h)를 참조하세요.

## 개발 및 저장소 구조

- `src/`: LAMMPS pair style 및 CUDA 커널 (`d3_kang_core.h`, `d3_kang_gpu.cuh`, `pair_d3_kang.*`)
- `lib/`: 독립 C 공유 라이브러리 (`libkangd3.so`)
- `python/`: `kangd3` Python/ASE 패키지 및 테스트
- `docs/`: 아키텍처 및 `v0.1.0` 벤치마크 그림
- `results/v0.1.0/`: `v0.1.0` 원시 벤치마크 TSV 테이블
- `contrib/bench_v010/`, `contrib/slurm/`: 벤치마크 재현 및 SLURM 예시 스크립트

## 제한 사항

- 단일 MPI 랭크 및 단일 GPU 지원(다중 GPU 영역 분할 미지원).
- 3체 ATM 항은 선택 사항(`three_body yes` / `atm=True`)이며 더 높은 차수의 다체 항은 미지원.
- LAMMPS에서는 `units metal`만 지원.
- LAMMPS 비주기 경계와 Python 래퍼는 비주기 원자를 자동으로 감싸며, C API 직접 호출 시에는 비주기 원자를 포함하는 박스를 전달해야 합니다.

## 인용

[CITATION.cff](CITATION.cff)를 참조하세요. DFT-D3 원 논문도 함께 인용해 주세요:
S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**, 154104 (2010);
S. Grimme, S. Ehrlich, L. Goerigk, *J. Comput. Chem.* **32**, 1456 (2011).

## 라이선스

GNU General Public License, version 2 ([LICENSE](LICENSE)).
작성자: 이희열 (polar2251@pusan.ac.kr), 이운환, 강준희 (부산대학교).
