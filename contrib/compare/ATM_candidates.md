# ATM(3체) 비교 후보와 선정 이유

ATM 검증은 simple-dftd3(기준), LASP-D3 두 개와만 비교했다. 후보와 제외 이유는 아래와 같다.

## 후보

| 코드 | 장치 | ATM | 판정 |
|---|---|---|---|
| simple-dftd3 | CPU, fp64 | 있음 | **기준값** (정확도 비교의 기준) |
| LASP-D3 | GPU, fp32 (double 재빌드 가능) | 있음 | **비교 상대** (GPU, 같은 컷오프) |
| torch-dftd | GPU/CPU, fp32/fp64 | 있음 (`abc=True`) | **제외**: 아래 참고 |
| tad-dftd3 | PyTorch (GPU 가능성) | 있음 | 미시험 (torch-dftd와 같은 방식이면 같은 한계로 추정, 확인 안 함) |
| SevenNet `pair d3` (CUDA) | GPU, fp32 | **없음** | 제외 (공식 문서: 3체 항 미구현) |
| LAMMPS `dispersion/d3` | - | **없음** | 제외 (공식 문서: 삼체 분산 계산 불가) |
| NVIDIA ALCHEMI Toolkit-Ops | GPU | **없음** | 제외 (C6, C8 2체 항만) |

## 왜 simple-dftd3와 LASP-D3만 비교했나

- **simple-dftd3:** ATM이 있고 fp64라 기준값으로 쓸 수 있다. 컷오프를 분산 50.2021628 Å, CN 21.1670904 Å, ATM 21.1670904 Å으로 지정할 수 있다.
- **LASP-D3:** GPU에서 ATM이 실제로 도는 유일한 확인된 상대다. 같은 컷오프를 줄 수 있다.
- **GPU D3 중 ATM이 있는 것:** 위 둘과 torch-dftd, tad-dftd3뿐이다. 나머지 GPU D3(SevenNet, ALCHEMI, LAMMPS)는 2체 항만 있다.

## torch-dftd를 제외한 이유

- torch-dftd는 ATM의 모든 삼체 조합을 텐서로 한 번에 만들고 autograd 그래프를 유지한다.
- 21.17 Å 컷오프 안의 이웃이 원자당 2266(slab) / 3972(water) / 3462(HEA)개다.
  - 이웃 쌍으로 센 조합 수는 각각 1.2e9 / 2.0e9 / 1.5e9개다.
  - 실제 처리 대상은 이보다 적지만 규모는 같다.
- 실측: RTX 4090(24 GB)에서 3개 구조 모두 ATM 켠 상태가 OOM이다. 모든 비교는 4090 기준이다.
- 구현을 바꾸면(청크 분할 등) torch-dftd 자체를 비교하는 것이 아니므로 수정 없이 쓰는 것만 기준으로 했다.
- ATM을 끈 2체 항 정확도는 확인했다. fp64에서 simple-dftd3와 거의 같다(slab 힘 5e-9 eV/Å).
  - fp32는 KANG fp32보다 오차가 크다(힘 4e-7 ~ 7e-6 eV/Å).
- 조건이 같지 않아 ATM 속도 비교의 상대로는 쓰지 않았다.

## 비교 조건

- GPU: RTX 4090 (24 GB) 기준.
- 분산/CN/ATM 컷오프: 50.2021628 / 21.1670904 / 21.1670904 Å (세 코드 동일).
- 정밀도: KANG-D3 fp32/fp64, LASP-D3 fp32, simple-dftd3 fp64(기준).
- 속도 비교에서 simple-dftd3는 CPU(2스레드)라 참고용이다.
