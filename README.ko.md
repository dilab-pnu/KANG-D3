# KANG-D3

**Kernel-Accelerated, N-linear GPU DFT-D3 for LAMMPS**

- **K**ernel-**A**ccelerated: 계산 전체가 전용 CUDA 커널에서 실행. 커널 변형과 원자당 스레드 수를 직접 재서 선택
- **N**-linear **G**PU: 계산량과 GPU 메모리가 원자 수 N에 비례

[English README](README.md)

## 목차

- [동작 원리](#동작-원리)
- [기능](#기능)
- [요구 사항과 설치](#요구-사항과-설치)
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
5. GPU pass 4: C6의 배위수 의존성에서 나오는 힘과 virial.

원자 하나를 GPU 스레드 1~512개가 맡아 이웃 셀을 나눠 처리하고 shared memory에서 정해진 순서로 합한다.
순서가 있는 쌍을 양쪽 원자에서 각각 방문하므로 각 원자는 자기 결과만 쓴다. atomic 연산이 필요 없고,
같은 스레드 수에서는 결과가 결정적이다.

## 기능

- Damping: zero, Becke-Johnson, 수정 zero/BJ (Smith et al., J. Phys. Chem. Lett. 2016, 7, 2197)
- Grimme의 [dftd3-lib](https://github.com/dftbplus/dftd3-lib)에서 만든 functional: zero, BJ는 전부, 수정 damping은 D3M 논문의 8개. **검증은 PBE만 했다.**
- 에너지, 힘, virial(전체와 원자별), 원자별 에너지
- 직교 및 삼사정계 상자, 주기/비주기, 컷오프보다 작은 상자

## 요구 사항과 설치

### 요구 사항

| 요구 사항 | 호환 |
|---|---|
| NVIDIA GPU | compute capability 8.0 이상 |
| CUDA toolkit (`nvcc`) | 12.8, 13.0 |
| C++17 컴파일러, CMake 3.18 이상 | GCC 12.1.1 |
| CMake로 빌드한 LAMMPS, `units metal` | stable 2026-09-30 |
| `ase` (선택, ASE calculator용) | |

- 이 README의 모든 시간과 측정: NVIDIA RTX 4090 한 장

### 설치

```bash
git clone https://github.com/polar2251/KANG-D3.git
bash KANG-D3/install.sh /path/to/lammps        # src/와 cmake/가 있는 LAMMPS 폴더

cd /path/to/lammps
cmake -S cmake -B build -D CMAKE_CUDA_ARCHITECTURES=<GPU 아키텍처, 예: 89>
cmake --build build -j
build/lmp -h | grep d3/kang
```

`install.sh`는 소스를 `lammps/src/`에 복사하고, `cmake/CMakeLists.txt` 끝에 CUDA를 켜고
`pair_d3_kang.cu`를 `lammps` 타깃에 추가하는 블록을 붙인다(백업: `CMakeLists.txt.bak_kangd3`).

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
| `slab_pe.data` | 440 | 11.455 × 14.881 × 160 | 1 Al, 2 C, 3 H (Al(111) 6층 = molecule 0, MD에서 고정; 위에 비정질 폴리에틸렌) |
| `water85.data` | 255 | 13.66 정육면체 | 1 O, 2 H (H2O 85개, 0.997 g/cc) |
| `hea_fcc_n4_256.data` | 256 | 14.4 정육면체 | 1 Cr, 2 Mn, 3 Fe, 4 Co, 5 Ni (fcc, a = 3.60 Å) |

## 최적화

최적화는 기본으로 모두 켜져 있다. 모두 켜고 쓰는 것을 권장한다.
테스트나 벤치마크에서만 끈다.

| 키워드 | 값 | 기본값 |
|---|---|---|
| `kernel` | `auto`(원자당 스레드 수 튜닝), `block`(128), `thread`(1) | `auto` |
| `threads_per_atom` | 고정값, 1, 2, 4, ..., 512. `kernel`보다 우선 | |
| `cell` | 셀 너비, Å | `kernel auto`면 튜닝, 아니면 0.5 × `cn_cutoff` |
| `prune` | `yes`, `no`, `auto`: 범위 밖 셀 건너뛰기 (결과 같음) | `auto` |
| `retune` | `yes`, `no`: 속도가 변하면 다시 측정 | `yes` |
| `math` | `fast`, `strict`: BJ 항에서 sqrt 생략 (fp32 마지막 자리) | `fast` |
| `three_body` | `yes`, `no`: 3체(Axilrod-Teller-Muto) 항 추가, s9 = 1 | `no` |
| `rcut3` | ATM 컷오프(Å), `cn_cutoff` 이하 | `min(21.1670904, cn_cutoff)` = 20.0 |

### 자동 튜닝

`kernel auto`는 처음 호출들에서 후보를 재서 가장 빠른 것을 쓴다.

| 설정 | 후보 |
|---|---|
| 원자당 스레드 수 (와 커널 변형) | GPU를 채우는 값과 ÷4 … ×1 (1~512) |
| 셀 너비 | `cn_cutoff`의 0.5, 0.4, 0.25배 |
| 범위 밖 셀 건너뛰기 | 켬, 끔 |
| 다시 측정 | 호출당 시간이 15 % 넘게 변함 |

- 후보당 4번 호출, 첫 번째는 제외 (워밍업 뒤 약 21~36번)
- 초기 호출은 스레드 수가 서로 달라 fp32 마지막 자리가 다름
- 변화 판단: 50번째 호출 뒤 값과 이동평균 비교, 500번째 호출부터 확인
- `kernel block|thread`나 `threads_per_atom`을 주면 튜닝이 꺼짐
- 선택한 값은 실행 끝에 출력

가장 좋았던 원자당 스레드 수:

| 원자 수 | 원자당 스레드 수 |
|---|---|
| 108 | 512 |
| 1,000~4,000 | 64~128 |
| 16,000~50,000 | 2~4 |
| 60,000 초과 | 1 |

## 정확도

- 같은 커널의 CPU 빌드를 [simple-dftd3](https://github.com/dftd3/simple-dftd3)와 비교했다
  (fp64, 같은 상수). 상대 오차는 에너지 4e-15, 힘 4e-12, virial 3e-12이고,
  주기 상자, slab, 삼사정계, 큰 상자를 모두 확인했다(`test/run_tests.py`).
- LAMMPS에서 SevenNet의 GPU `pair_style d3`와 비교했다(1,002원자, Al slab + 탄화수소).
  D3만 계산하면 힘의 최대 차이는 6.7e-8 eV/Å이다. [MACE](https://github.com/ACEsuit/mace)(Symmetrix-XL)와 함께 쓰면 에너지 차이는
  2e-8 eV/atom, 힘의 최대 차이는 1.2e-6 eV/Å이고, 1 fs로 500 step NVE를 돌렸을 때 에너지 드리프트도 같다.

## 성능

![d3/kang 성능](docs/performance.png)

모두 단정밀도(fp32). `dispersion/d3`(CPU)는 배정밀도만 있다.

- (a) D3 부분만, LAMMPS: 스텝당 시간, 고엔트로피 합금
- (b) MACE와 함께 한 스텝 전체, LAMMPS: 스텝당 시간, Al slab + 탄화수소
- (c) Python 라이브러리: 호출당 시간, Al slab + 탄화수소. LASP-D3는 모든 상자 높이가 150.6 Å 이상일 때만 cell list를 쓰므로 160 Å 두 그룹에서만 쓰고, 나머지(60 Å slab)는 전체 쌍을 합산한다.

D3만의 GPU 메모리: SevenNet `d3`는 16,032원자에서 1.9 GB(25,050원자부터 실패),
`d3/kang`은 1,002~100,200원자에서 약 0.4 GB이고 대부분 CUDA context(원자당 약 200바이트가 추가).

## Python과 C 라이브러리

같은 CUDA 코드를 LAMMPS 밖에서도 쓸 수 있다.

```bash
cmake -S lib -B build-lib -D CMAKE_CUDA_ARCHITECTURES=<GPU 아키텍처>
cmake --build build-lib -j            # libkangd3.so, python/kangd3/에도 복사됨
export PYTHONPATH=$PWD/python
```

```python
from kangd3 import D3, KangD3Calculator
d3 = D3(damping="bj", functional="pbe")              # pair style과 같은 키워드
r = d3.compute(numbers, positions, cell, pbc=True)   # 입력은 Å
r["energy"], r["forces"], r["stress"]                # eV, eV/Å, eV/Å^3 (ASE 순서)

atoms.calc = KangD3Calculator(functional="pbe")      # ASE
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
src/            pair style (pair_d3_kang.*), CUDA 엔진 (d3_kang_gpu.cuh), LAMMPS와 무관한 코어
                (d3_kang_core.h), 파라미터 테이블
lib/            C API를 가진 독립 공유 라이브러리 (libkangd3.so)
python/         Python 패키지 kangd3 (ctypes, ASE calculator)와 테스트
install.sh      LAMMPS 소스 트리에 설치
docs/           README에 쓰는 그림
examples/       LAMMPS 입력 파일과 벤치 구조 3개
test/           simple-dftd3와 비교하는 CPU 테스트
tools/          파라미터 생성기(dftd3-lib 기반), 보고서 스크립트
contrib/slurm/  SLURM 클러스터용 빌드/검증/벤치마크 스크립트 예 (설치에는 필요 없음).
                 작성자의 클러스터에 맞춰 썼고, 사이트 설정은 site.sh에 있음
contrib/compare/ Python에서 다른 D3 구현과 비교
```

## 제한

- MPI 1개, GPU 1개 (도메인 분할 없음).
- 3체(ATM) 항은 선택 사항이다(`three_body yes`).
- `units metal`만 지원한다.
- 비주기 방향에서는 원자가 상자 안에 있다고 가정한다(LAMMPS의 `f`, `s`, `m`에서는 성립).

## 인용

[CITATION.cff](CITATION.cff)를 본다. DFT-D3 논문도 함께 인용해 주기 바란다:
S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**, 154104 (2010);
S. Grimme, S. Ehrlich, L. Goerigk, *J. Comput. Chem.* **32**, 1456 (2011).

## 라이선스

GNU General Public License 2판 ([LICENSE](LICENSE)), LAMMPS와 같은 라이선스.
작성자: 이희열 (부산대학교), polar2251@pusan.ac.kr
