# KANG-D3

**Kernel-Accelerated, N-linear GPU DFT-D3 for LAMMPS and Python**

- **K**ernel-**A**ccelerated: 계산 전체가 전용 CUDA 커널에서 실행. 커널 변형과 원자당 스레드 수를 직접 재서 선택
- **N**-linear **G**PU: 계산량과 2체 GPU 메모리가 원자 수 N에 비례
- **버전**: `0.1.0` (배포 준비 브랜치; 통합 `v0.1.0` Suites A–E 요약 표·그림은 실행 완료 후 반영 예정)

[English README](README.md)

## 목차

- [동작 원리](#동작-원리)
- [기능](#기능)
- [요구 사항](#요구-사항)
- [설치 방법](#설치-방법)
  - [Conda 환경 빠른 준비 (root 권한 불필요)](#conda-환경-빠른-준비-root-권한-불필요)
  - [GPU 아키텍처 (`CMAKE_CUDA_ARCHITECTURES` / `CUDAARCHS`)](#gpu-아키텍처-cmake_cuda_architectures--cudaarchs)
  - [1. Python & ASE (`pip`, 가장 간단한 설치)](#1-python--ase-pip-가장-간단한-설치)
  - [2. LAMMPS 처음부터 빌드 (`d3/kang` 단독)](#2-lammps-처음부터-빌드-d3kang-단독)
  - [3. MLIP와 함께 쓰는 LAMMPS (MACE / Symmetrix-XL / Kokkos ML-IAP / SevenNet)](#3-mlip와-함께-쓰는-lammps-mace--symmetrix-xl--kokkos-ml-iap--sevennet)
  - [4. 독립 C 공유 라이브러리 (`libkangd3.so`) 직접 빌드](#4-독립-c-공유-라이브러리-libkangd3so-직접-빌드)
  - [설치 확인](#설치-확인)
  - [문제 해결](#문제-해결)
- [사용법](#사용법)
- [최적화](#최적화)
- [정확도](#정확도)
- [성능](#성능)
- [Python과 C 라이브러리](#python과-c-라이브러리)
- [개발](#개발)
- [제한](#제한)
- [인용](#인용)
- [라이선스](#라이선스)

## 동작 원리

![한 번의 호출에서 데이터 흐름](docs/workflow.png)

한 번의 호출에서 데이터 흐름. 그림에서는 아래 2, 3단계를 한 상자(pass 1)로 그렸다.

1. 호스트: 원자를 상자 안으로 옮기고 셀에 넣어 셀 순서로 정렬한다. 이웃 셀 오프셋 목록은 호출마다
   한 번, 구간 경계로부터 만든다(삼사정계와 컷오프보다 작은 상자에서도 정확하다). 셀 리스트를 그때그때
   순회하므로 쌍 테이블도 이웃 목록도 메모리에 두지 않는다.
2. GPU pass 1: 배위수.
3. GPU pass 2: 원자마다 기준 배위수에 대한 Gaussian C6 보간 가중치를 정규화한다(double).
   기준 쌍의 가중치는 원자별 인자의 곱이므로
   C6<sub>ij</sub> = Σ<sub>a</sub> p<sub>a</sub>(i) G<sub>a</sub>(j, type<sub>i</sub>)
   로 쓸 수 있다. 원자별 벡터 p와 G만 있으면 되어 쌍마다 C6 테이블이 필요 없고, 쌍마다 짧은 내적만
   남는다(쌍마다 지수 함수를 계산하지 않는다).
4. GPU pass 3: 2체 에너지, 힘, virial, dE/dCN.
5. 선택 GPU 3체 패스(LAMMPS `three_body yes`, Python `atm=True`): shared memory 타일 기반
   Axilrod-Teller-Muto (ATM) 삼체 분산과 배위수 연쇄 미분도 atomic 연산 없이 계산한다.
6. GPU pass 4: C6의 배위수 의존성에서 나오는 힘과 virial.

원자 하나를 GPU 스레드 1~512개가 맡아 이웃 셀을 나눠 처리하고 shared memory에서 정해진 순서로 합한다.
순서가 있는 쌍을 양쪽 원자에서 각각 방문하므로 각 원자는 자기 결과만 쓴다. atomic 연산이 필요 없고,
같은 스레드 수에서는 결과가 결정적이다.

## 기능

- Damping: zero, Becke-Johnson, 수정 zero/BJ (Smith et al., *J. Phys. Chem. Lett.* 2016, 7, 2197)
- Grimme의 [dftd3-lib](https://github.com/dftbplus/dftd3-lib)에서 만든 functional: zero, BJ는 전부, 수정 damping은 D3M 논문의 8개. **벤치마크는 PBE로 수행.**
- 2체 에너지, 힘, virial(전체와 원자별), 원자별 에너지 및 힘만 계산 모드(Python `energy=False`)
- 선택적 3체 Axilrod-Teller-Muto (ATM) 항(`three_body yes` / `atm=True`)
- 직교 및 삼사정계 상자, 축별 주기/비주기 조합, 컷오프보다 작은 상자

## 요구 사항

| 항목 | 권장 / 테스트된 버전 |
|---|---|
| 운영체제 | Linux (Windows는 WSL2 권장) |
| NVIDIA GPU | compute capability 7.0 이상 (Volta 이후; RTX A6000 `86`, RTX 4090 `89`, RTX PRO 6000 Blackwell `120` 검증) |
| CUDA Toolkit (`nvcc`) | 12.8 / 13.0 (11.8 이상 지원) |
| C++17 컴파일러 · CMake | GCC 9 이상 (테스트: GCC 12.1.1), CMake 3.18 이상 |
| Python (`kangd3` / ASE용) | Python 3.9 이상, `numpy >= 1.20` (`ase >= 3.22` 선택) |
| LAMMPS (`pair_style d3/kang`용) | CMake 빌드 지원 버전 (테스트: `stable 2026-09-30`), `units metal`, `atom_style molecular` 예제 실행 시 `-D PKG_MOLECULE=ON` |

## 설치 방법

사용 목적에 따라 [Python & ASE (`pip`)](#1-python--ase-pip-가장-간단한-설치) 또는 [LAMMPS](#2-lammps-처음부터-빌드-d3kang-단독) 방법을 선택하면 됩니다.

### Conda 환경 빠른 준비 (root 권한 불필요)

시스템에 최신 CMake나 C++ 컴파일러가 없을 때는 아래 conda 환경을 먼저 만들고, `nvcc`가 `PATH`에 잡히도록 CUDA를 로드합니다.

```bash
conda create -n kangd3 -c conda-forge python=3.11 numpy cmake ninja cxx-compiler ase -y
conda activate kangd3

# HPC 클러스터라면 CUDA 모듈을 로드하거나 CUDA_HOME을 지정:
module load cuda/12.8   # 또는: export CUDA_HOME=/usr/local/cuda; export PATH=$CUDA_HOME/bin:$PATH
nvcc --version
```

### GPU 아키텍처 (`CMAKE_CUDA_ARCHITECTURES` / `CUDAARCHS`)

GPU가 장착된 머신에서는 `pip install`, `cmake`, `install.sh` 실행 시 **`nvidia-smi`로 GPU 아키텍처를 자동 감지**합니다.

**GPU가 없는 클러스터 로그인 노드**에서는 자동 감지가 되지 않으므로 아래 표를 보고 `CUDAARCHS=<아키텍처>`(또는 `KANGD3_CUDA_ARCH=<아키텍처>`, `-D CMAKE_CUDA_ARCHITECTURES=<아키텍처>`)를 직접 넘겨야 합니다.

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv   # 예: 8.9 -> 89 입력
```

| GPU 세대 / 모델 | Compute capability | 입력값 |
|---|---|---|
| Volta (V100) | 7.0 | `70` |
| Turing (T4, RTX 2080 Ti) | 7.5 | `75` |
| Ampere (A100, A40) | 8.0 | `80` |
| Ampere (RTX 3090, RTX A6000) | 8.6 | `86` |
| Ada (RTX 4090, L40S) | 8.9 | `89` |
| Hopper (H100, H200) | 9.0 | `90` |
| Blackwell (B100/B200, RTX 50xx / PRO 6000) | 10.0 / 12.0 | `100` / `120` |

여러 GPU를 동시에 지원하려면 `"80;86;89;90"`처럼 세미콜론으로 묶어 지정할 수 있습니다.

### 1. Python & ASE (`pip`, 가장 간단한 설치)

NVIDIA GPU와 `nvcc`가 있는 환경에서는 클론 후 `pip install` 한 줄로 CUDA 라이브러리까지 자동 빌드되어 설치됩니다.

```bash
git clone https://github.com/polar2251/KANG-D3.git
cd KANG-D3
pip install .              # libkangd3.so 컴파일 및 kangd3 설치 (ASE 포함 시 ".[ase]")
```

저장소를 따로 받지 않고 GitHub에서 바로 설치할 수도 있습니다:

```bash
pip install "git+https://github.com/polar2251/KANG-D3.git"
```

자주 쓰는 옵션:

- **GPU 없는 로그인 노드에서 빌드** (기존 conda 환경의 cmake/setuptools 사용 시 `--no-build-isolation` 권장):
  ```bash
  CUDAARCHS=89 pip install --no-build-isolation ".[ase]"
  ```
- **개발용 editable 설치** (소스 수정 시 즉시 반영):
  ```bash
  pip install --no-build-isolation -e ".[ase]"
  ```

### 2. LAMMPS 처음부터 빌드 (`d3/kang` 단독)

```bash
git clone --depth 1 https://github.com/lammps/lammps.git
git clone https://github.com/polar2251/KANG-D3.git

bash KANG-D3/install.sh lammps     # src/* 복사 및 lammps/cmake/CMakeLists.txt 자동 패치

cd lammps
cmake -S cmake -B build \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_CUDA_ARCHITECTURES=89 \
  -D PKG_MOLECULE=ON \
  -D BUILD_MPI=ON                  # MPI 없이 단일 빌드시 생략 또는 OFF
cmake --build build -j 8
./build/lmp -h | grep d3/kang      # d3/kang 등록 확인
```

`install.sh`는 `src/*`를 `lammps/src/`에 복사하고 `lammps/cmake/CMakeLists.txt` 백업(`CMakeLists.txt.bak_kangd3`)을 만든 뒤 세 가지 CMake 구성을 자동 처리합니다:

- **순정 LAMMPS**: 파일 끝에 `# KANG-D3 pair d3/kang` 블록을 추가해 CUDA와 `pair_d3_kang.cu`를 활성화합니다.
- **SevenNet GPU D3가 이미 패치된 트리 (`# SevenNet GPU D3`)**: 기존 CUDA 설정을 건드리지 않고 SevenNet 블록 바로 뒤에 `pair_d3_kang.cu`만 추가합니다.
- **`file(GLOB ... *.cu)`를 쓰는 트리**: 추가 수정 없이 소스 파일만 갱신합니다.

코드를 업데이트한 뒤 `bash KANG-D3/install.sh /path/to/lammps`를 다시 실행하면 바뀐 파일만 덮어씁니다. `--fmad=true`를 끄려면 `KANGD3_FMAD=false bash KANG-D3/install.sh ...`로 실행합니다.

### 3. MLIP와 함께 쓰는 LAMMPS (MACE / Symmetrix-XL / Kokkos ML-IAP / SevenNet)

MLIP용 LAMMPS 빌드를 시작하기 **전에** 먼저 `install.sh`를 실행합니다.

```bash
bash KANG-D3/install.sh /path/to/lammps
```

그다음 기존에 쓰던 MLIP/Kokkos CMake 명령으로 LAMMPS를 빌드합니다(`-D CMAKE_CUDA_ARCHITECTURES=<아키텍처>`, `-D CMAKE_CXX_STANDARD=17` 또는 `20` 포함). 실행 시에는 `pair_style hybrid/overlay`로 결합합니다([examples/in.mlip_plus_d3.lmp](examples/in.mlip_plus_d3.lmp) 참고).

### 4. 독립 C 공유 라이브러리 (`libkangd3.so`) 직접 빌드

`pip` 없이 직접 CMake로 빌드해 `PYTHONPATH`나 C/C++ 프로젝트에 연결할 때:

```bash
cmake -S lib -B build-lib -D CMAKE_CUDA_ARCHITECTURES=89   # GPU 장착 머신이면 아키텍처 옵션 생략 가능
cmake --build build-lib -j                                # libkangd3.so 생성 및 python/kangd3/로 복사
export PYTHONPATH=$PWD/python
```

헤더(`lib/kangd3.h`)와 공유 라이브러리를 특정 경로에 설치하려면:

```bash
cmake --install build-lib --prefix /your/install/prefix
```

### 설치 확인

Python 동작 확인(`pip install` 또는 `PYTHONPATH=$PWD/python` 설정 후):

```bash
python3 -c '
import numpy as np
from kangd3 import D3
d3 = D3(damping="bj", functional="pbe", device="gpu")
r = d3.compute([8, 1, 1], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], pbc=False)
print("E (eV):", r["energy"], "F max:", np.abs(r["forces"]).max())
'
```

전체 단위·정확도 테스트(`cpu`는 호스트에서 실행되어 GPU 없이도 가능, `gpu`는 커널 변형과 `threads_per_atom` 검증):

```bash
pip install dftd3
python3 python/tests/test_kangd3.py cpu
python3 python/tests/test_kangd3.py gpu
```

LAMMPS 예제 실행:

```bash
cd examples
/path/to/lammps/build/lmp -in in.d3_only.lmp
```

### 문제 해결

- **`nvcc not found` / `Could not find CUDAToolkit`**: CUDA 모듈을 로드하거나 `export CUDA_HOME=/path/to/cuda`, `export PATH=$CUDA_HOME/bin:$PATH`를 설정합니다.
- **`could not auto-detect an NVIDIA GPU`**: GPU가 없는 로그인 노드에서 발생합니다. `CUDAARCHS=89`(`pip`) 또는 `-D CMAKE_CUDA_ARCHITECTURES=89`(`cmake`)를 지정하세요.
- **`nvcc`에서 호스트 GCC 버전 오류 (`unsupported GNU version`)**: `CMAKE_ARGS="-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12"`(또는 `cmake -D CMAKE_CUDA_HOST_COMPILER=...`)로 호환 컴파일러를 지정합니다.
- **`examples/*.lmp`에서 `Unrecognized atom style 'molecular'` 오류**: `-D PKG_MOLECULE=ON`을 켜고 LAMMPS를 다시 빌드합니다.
- **`libkangd3.so not found`**: `pip install --no-build-isolation .` 또는 `cmake --build build-lib -j`를 실행하거나 `export KANGD3_LIB=/path/to/libkangd3.so`를 지정합니다.
- **`pair_style hybrid/overlay`에서 `zero` 파싱 오류**: Grimme zero damping은 `zero`가 아니라 `original`로 입력해야 합니다.

## 사용법

```
pair_style d3/kang damping functional [keyword value ...]
pair_coeff * * element1 element2 ...      # 원자 타입마다 원소 하나
```

| 인자 | 값 | 기본값 |
|---|---|---|
| `damping` | `bj`, `original`(zero), `bjm`, `zerom`(수정) | |
| `functional` | `pbe`, `pbe0`, `b3lyp`, `revpbe` 등 (소문자) | |
| `cutoff` | 분산 컷오프, Å | 50.2 (VASP `VDW_RADIUS`) |
| `cn_cutoff` | 배위수 컷오프, Å | 20.0 (VASP `VDW_CNRADIUS`) |
| `precision` | `fp32`(엄밀히는 혼합 정밀도: C6 보간 가중치와 합은 double) 또는 `fp64` | `fp32` |
| `timing` | `yes`면 실행 끝에 단계별 GPU 시간을 출력 | `no` |

damping 이름을 `zero`가 아니라 `original`로 한 것은, `zero`가 LAMMPS pair style 이름이라
`pair_style hybrid`의 인자 목록을 갈라놓기 때문이다.

[examples/](examples/)를 참고한다. 벤치 구조의 가장 작은 셀 3개가 들어 있다(더 큰 계는 복제해서 만든다).

| 파일 | 원자 | 셀 (Å) | 종류 |
|---|---|---|---|
| `al_alkane.data` | 440 | 11.455 × 14.881 × 160 | 1 Al, 2 C, 3 H (Al(111) 6층 = molecule 0, MD에서 고정; 위에 비정질 알케인 사슬) |
| `water.data` | 255 | 13.66 정육면체 | 1 O, 2 H (H2O 85개, 0.997 g/cc) |
| `hea.data` | 256 | 14.4 정육면체 | 1 Cr, 2 Mn, 3 Fe, 4 Co, 5 Ni (fcc, a = 3.60 Å) |

## 최적화

최적화는 기본으로 모두 켜져 있다. 모두 켜고 쓰는 것을 권장한다.
테스트나 벤치마크에서만 끈다.

| 키워드 | 값 | 기본값 |
|---|---|---|
| `kernel` | `auto`(원자당 스레드 수 튜닝), `block`(128), `thread`(1) | `auto` |
| `threads_per_atom` | 고정값, 1, 2, 4, ..., 512. `kernel`보다 우선 | |
| `cell` | 셀 너비, Å | `kernel auto`면 튜닝, 아니면 `0.5 × max(cn_cutoff, 0.421637 × cutoff)` |
| `prune` | `yes`, `no`, `auto`: 범위 밖 셀 건너뛰기 (결과 같음) | `auto` |
| `retune` | `yes`, `no`: 속도가 변하면 다시 측정 | `yes` |
| `math` | `fast`, `strict`: BJ 항에서 sqrt 생략 (fp32 마지막 자리) | `fast` |
| `three_body` | `yes`, `no`: 3체(Axilrod-Teller-Muto) 항 추가, s9 = 1 | `no` |
| `rcut3` | ATM 컷오프(Å), `cn_cutoff` 이하 | `min(21.1670904, cn_cutoff)` = 20.0 |

### 자동 튜닝

`kernel auto`는 초기 실제 호출들에서 이중 기준 단계 확장(dual-anchor step expansion)으로 후보를 측정해 가장 빠른 구성을 유지한다.

| 설정 | 후보 |
|---|---|
| 원자당 스레드 수(`tpa`) 및 커널 변형 | occupancy 기준 `b_low`(`sms * resident`)와 하드웨어 SM 한계 `b_high`(`sms * max_threads_per_sm`)를 기준으로, `b_high <= 2*b_low`면 `{b_low/2, b_low, 2*b_low}`, `b_high > 2*b_low`(`fp64` 등 저-occupancy 구간)면 `{b_low/4, b_low/2, b_low, b_high, 2*b_high}`에서 시작해 `>= 2%` 개선되는 동안 `2x` / `1/2x` 바깥쪽 확장 |
| 셀 너비 | `0.5, 0.4, 0.25 × max(cn_cutoff, 0.421637 × cutoff)` (`21.1670904 / 50.2021628`) |
| 범위 밖 셀 건너뛰기 | 켬, 끔 (`off`가 2% 이상 빠르면 `off` 선택) |
| 다시 측정 | 원자/오프셋 수 10% 초과 변화, 또는 500번째 호출 이후 EMA 시간 15% 초과 변동 |

- 후보당 4번 호출, 40 ms GPU 워밍업 뒤 각 후보의 첫 호출 제외(다중 셀 계 기준 약 33~90번, `fp32` 초소형 셀 최대 약 153번)
- 초기 호출은 스레드 수가 서로 달라 fp32 마지막 자리가 다름
- 변화 판단: 50번째 호출 뒤 값과 이동평균 비교, 500번째 호출부터 확인
- `kernel block|thread`나 `threads_per_atom`을 주면 튜닝이 꺼짐
- 선택한 값은 실행 끝에 출력

가장 좋았던 원자당 스레드 수:

| 원자 수 | 원자당 스레드 수 |
|---|---|
| 255~440 | 128~512 |
| 1,760~7,040 | 16~128 |
| 16,320~55,296 | 2~8 |
| 100,000 초과 | 1 |

RTX 4090(`sm_89`) 스위프를 기준으로 설계·개선한 `v0.1.0` 이중 기준 오토튜너는 RTX 4090에서 오라클 대비 중앙값 `1.000×`(`fp32`, 최대 `1.027×`) 및 `1.017×`(`fp64`, 최대 `1.127×`)를 달성했고, 별도 재튜닝 없이 RTX A6000(`sm_86`, `fp32` 중앙값 `1.004×`/최대 `1.071×`, `fp64` 중앙값 `1.020×`/최대 `1.121×`)과 RTX PRO 6000 Blackwell(`sm_120`, `fp32` 중앙값 `1.000×`/최대 `1.057×`, `fp64` 중앙값 `1.014×`/최대 `1.137×`)로도 잘 이식됨을 확인했으며 두 GPU 모두 launch-bound 검증을 마쳤습니다(Supplementary Note 8).

## 정확도

- 같은 커널의 CPU 빌드를 [simple-dftd3](https://github.com/dftd3/simple-dftd3)와 비교했다
  (fp64, 같은 상수): 상대 오차 `4e-15`(에너지), `4e-12`(힘), `3e-12`(virial).
  주기 상자, slab, 삼사정계, 큰 상자를 모두 확인(`test/run_tests.py`).
- Python / C API 검증 스위트(`python/tests/test_kangd3.py`): GPU 커널(`fp32` 혼합 정밀도 및 `fp64`),
  감쇠 변형(`bj`, `original`, `bjm`, `zerom`), 힘 전용 모드, ATM 3체 항, 인자 검증을
  `simple-dftd3` 및 유한 차분과 대조 검증.
- `al_alkane.data`, `water.data`, `hea.data` (`T1–T8`, `cutoff = 50.2021628` Å, `cn_cutoff = 21.1670904` Å)
  전체 시스템 규모 기준 `v0.1.0` 정밀도 표는 통합 Suites B·C 완료 후 반영 예정.

## 성능

`v0.1.0` 통합 벤치마크 스위트([contrib/bench_v010/](contrib/bench_v010/))는 세 가지 표준 구조(`al_alkane.data`,
`water.data`, `hea.data`)를 통일된 8단계 원자수 사다리(`T1–T8`, ~255 ~ ~1.05M 원자) 위에서 단일 출처 `v0.1.0` 바이너리와
SHA-256 매니페스트로 평가한다(`cutoff = 50.2021628` Å, `cn_cutoff = 21.1670904` Å, PBE-D3(BJ)):

- **Suite A (`suite_a_lammps_2body.py`)**: RTX 4090에서 LAMMPS 2체 처리 속도 및 GPU 메모리 (`T1–T8`, `d3/kang` mixed/`fp64`, SevenNet GPU, MarcD3 Kokkos, 6-MPI CPU `dispersion/d3`).
- **Suite B (`suite_b_python_2body.py`)**: Python 2체 속도·GPU 메모리·정확도 (`T1–T8`, `kangd3`, LASP-D3, Symmetrix-XL, ALCHEMI, `torch-dftd`, `simple-dftd3`).
- **Suite C (`suite_c_atm.py`)**: LAMMPS 및 Python에서 3체 ATM 스케일링(`T1–T6`) 및 `rcut3` 민감도 스윕(`8`, `12`, `16`, `21.17` Å).
- **Suite D (`suite_d_mace.py`)**: MACE-MPA-0 (`Symmetrix-XL 0.1.2`) 300 K NVE 결합 시 오버헤드 (`T1–T6`).
- **Suite E (`suite_e_crossgpu.py`)**: RTX 4090, RTX A6000, PRO 6000 BW에서 3구조 대칭 오토튜너 vs 전수 오라클 비교(`fp32` `T1–T7`, `fp64` `T1–T5`) 및 `VdwMinBlocks` ablate.

성능 요약 표와 그림은 `v0.1.0` 스위트 완료 후 `results/`와 `docs/`에 반영된다.

## Python과 C 라이브러리

```python
from kangd3 import D3, KangD3Calculator

d3 = D3(damping="bj", functional="pbe")              # pair style과 같은 키워드
r = d3.compute(numbers, positions, cell, pbc=True)   # 입력은 Å
r["energy"], r["forces"], r["stress"]                # eV, eV/Å, eV/Å^3 (ASE 순서)

# 선택: 힘만 빠르게 계산하거나 3체 ATM 활성화
f_only = d3.compute(numbers, positions, cell, pbc=True, energy=False)
d3_atm = D3(damping="bj", functional="pbe", atm=True, rcut3=20.0)

atoms.calc = KangD3Calculator(functional="pbe")      # ASE calculator (필요 시 atm=True 전달)
```

C API는 `lib/kangd3.h`에 있다. `python/tests/test_kangd3.py`는 라이브러리를 simple-dftd3 및 유한 차분과
비교한다(`cpu`는 같은 코드를 호스트에서 실행하므로 GPU가 필요 없다).

## 개발

### 테스트

```bash
pip install dftd3 numpy
cd test && python3 run_tests.py
```

### 저장소 구성

```
src/               pair style (pair_d3_kang.*), CUDA 엔진 (d3_kang_gpu.cuh), LAMMPS와 무관한 코어
                   (d3_kang_core.h), 파라미터 테이블
lib/               C API를 가진 독립 공유 라이브러리 (libkangd3.so) 및 CMakeLists.txt
python/            Python 패키지 kangd3 (ctypes, ASE calculator)와 테스트
pyproject.toml     pip 설치용 PEP 517 메타데이터 (v0.1.0)
setup.py           pip install용 CMake 기반 setuptools 빌드 스크립트
install.sh         LAMMPS 소스 트리에 설치
docs/              README에 쓰는 아키텍처 그림 (workflow.png)
examples/          LAMMPS 입력 파일과 표준 벤치 구조 3개 (al_alkane.data, water.data, hea.data)
test/              simple-dftd3와 비교하는 CPU/GPU 단위 테스트
tools/             파라미터 생성기(dftd3-lib 기반), 파라미터 비교 및 검증 요약 스크립트
results/           통합 v0.1.0 벤치마크 결과 저장용 (현재 비어 있음)
contrib/bench_v010/ 통합 v0.1.0 벤치마크 스위트 (T1-T8, Suites A-E)
contrib/slurm/     SLURM 클러스터용 빌드·검증 헬퍼 스크립트 (설치에는 필요 없음)
```

## 제한

- MPI 1개, GPU 1개 (도메인 분할 없음).
- 3체(ATM) 항은 선택 사항이다(`three_body yes` / `atm=True`).
- LAMMPS에서는 `units metal`만 지원한다.
- 비주기 방향에서는 원자가 상자 안에 있다고 가정한다(LAMMPS의 `f`, `s`, `m`에서는 성립).

## 인용

[CITATION.cff](CITATION.cff)를 본다. DFT-D3 논문도 함께 인용해 주기 바란다:
S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**, 154104 (2010);
S. Grimme, S. Ehrlich, L. Goerigk, *J. Comput. Chem.* **32**, 1456 (2011).

## 라이선스

GNU General Public License 2판 ([LICENSE](LICENSE)), LAMMPS와 같은 라이선스.
작성자: 이희열(polar2251@pusan.ac.kr), 이운환, 강준희 (부산대학교).
