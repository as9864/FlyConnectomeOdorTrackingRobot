<div align="center">

# 초파리 커넥톰 경로 분리로 냄새 근원지 찾기

**Separating the Fly Connectome by Functional Pathway Makes Odor Count**<br>
*A learning-free odor source localization controller built from FlyWire*

한승엽 (Seungyeob Han) · 모두의 연구소 (Modulabs)

[프로젝트 페이지](https://as9864.github.io/FlyConnectomeOdorTrackingRobot/) ·
[데모](#데모) · [결과](#주요-결과) · [실행 방법](#실행-방법)

<img src="docs/assets/demo_compare.gif" width="760" alt="같은 시드에서 V1~V4 네 회로 비교 (8x4 m 실험장)">

<sub>같은 출발점·같은 냄새 플룸에서 커넥톰을 자르는 방식만 바꾼 네 회로. 분리하지 않은 V1·V2는 냄새원을 찾지 못하고, 세포유형으로 분리한 V3·V4는 냄새를 따라 상풍으로 올라갑니다.</sub>

</div>

## 한 줄 요약

FlyWire 초파리 뇌 배선도에서 **학습 없이** 15개 노드의 냄새→조향 회로를 뽑았습니다. 커넥톰을 **세포유형 단위로 나누고(세포유형 분리)**, 유효 연결을 계산할 때 **다른 모델 노드를 거치는 경로를 빼야(경로 분리)** 냄새가 실제로 추적에 쓰이고, 손상 결과도 해부학 경로(PN → FB 접선뉴런 → PFL3 → DNa02)와 맞아떨어집니다.

> 이 저장소의 결과는 모두 2차원 퍼프 기반 간헐 플룸 시뮬레이션에서 얻었습니다. 실제 로봇 실험은 포함하지 않습니다.

## 데모

모든 GIF는 [`src/make_demos.py`](src/make_demos.py)로 만들었습니다. 보라색 점은 바람(→)을 타고 흘러가는 냄새 퍼프, ★는 냄새원(반경 0.3 m 안에 들어오면 성공), 선은 탐색 궤적입니다. 각 패널은 같은 시드(같은 출발점과 플룸 난수)를 씁니다.

### 냄새를 막으면 못 찾는다 (V4, 8×4 m)

<img src="docs/assets/demo_odor.gif" width="760" alt="V4 정상 vs 냄새 차단">

후각 수용체 노드(ORN)의 출력을 0으로 만들면 같은 회로가 냄새원을 찾지 못합니다. 50회 평균으로 큰 실험장 76% → 26%, **냄새 기여도 +50%p**입니다.

### 어느 세포유형이 필요한가: 손상 실험 (V4, 4×2 m)

<img src="docs/assets/demo_lesion.gif" width="760" alt="V4 손상 실험">

PN이나 FB 접선뉴런(FBT)을 손상하면 추적이 멈추고, 측각(LHN)을 손상해도 그대로 찾습니다. 50회 평균 성공률: 정상 66%, PN 6%, FBT 14%, PFL3 12%, LHN 66%, MBON 62%.

### 작은 실험장의 함정: 냄새 없이도 찾는 V1 (4×2 m)

<img src="docs/assets/demo_v1trap.gif" width="760" alt="V1 정상 vs 냄새 차단">

분리하지 않은 V1은 작은 실험장에서 98%로 가장 높지만, 냄새를 막아도 96%입니다. 넓게 원을 그리며 돌아다니다 우연히 닿는 것이라 큰 실험장에서는 0%가 됩니다. 그래서 성공률 대신 **냄새 기여도 = 정상 성공률 − 냄새 차단 성공률**을 핵심 지표로 씁니다.

### 손으로 설계한 규칙과 비교 (8×4 m)

<img src="docs/assets/demo_surge.gif" width="760" alt="V4 vs surge-cast">

나방 모사 surge-cast 규칙이 더 빨리 도착하지만, 큰 실험장 성공률은 V4 76% 대 surge-cast 82%로 통계적으로 차이가 없습니다(Fisher p = 0.62). V4에는 학습도, 회로 밖 진동자도 없습니다.

## 방법

<img src="docs/assets/fig1_system.png" width="820" alt="방법 개요">

1. **데이터**: FlyWire Codex 공개 파일 3개(시냅스 5개 이상 뉴런 쌍 373만 개, 신경전달물질 예측 포함).
2. **세포유형 분리**: 약 13만 뉴런을 13개 그룹으로 묶습니다. 감각 노드(ORN, PN, LN)는 클래스, 판단·운동 노드는 기능이 밝혀진 세포유형(PFL3, DNa02, DNp09, LHCENT3, MBON01/09/11/30)을 씁니다. 냄새를 중심복합체로 전달하는 FBT 노드는 FB 접선뉴런 FB2H_a, FB2H_b, FB5AB, FB1G입니다.
3. **경로 분리**: 그룹 간 유효 연결을 최대 3홉까지 더할 때, 중간 경유는 모델 밖 뉴런만 허용합니다. 그래야 PN을 손상하면 PN을 지나는 경로가 실제로 끊깁니다.
4. **동역학**: rate 모델 `τ dr/dt = −r + ReLU(Wr + b + u)`, 20 Hz. 좌우 냄새 센서 → ORN, 상풍 방향 → WIND → PFL3(가정 입력), DNa02 좌우 차이 → 회전, DNp09 → 전진.
5. **시뮬레이션**: 0.3 m/s 바람, 초당 10개 퍼프가 바람·측면 사행(OU 과정)·개별 난류·확산으로 흩어지는 퍼프 기반 간헐 플룸(Farrell 2002 방식 단순화). 센서는 1차 지연(1 s)과 노이즈가 있는 금속산화물 가스센서 모델.

### 네 가지 분리 수준

| 조건 | 세포유형 분리 | 경로 분리 | 그룹 정의 |
| --- | --- | --- | --- |
| V1 분리 없음 | 없음(클래스 단위) | 있음 | `configs/groups.coarse.json` |
| V2 출력부만 분리 | PFL3·DNa02·DNp09만 | 있음 | `configs/groups.class_bridge.json` |
| V3 경로 비분리 | 있음 | 없음 | `configs/groups.json` (`isolate=False`) |
| **V4 완전 분리 (제안)** | 있음 | 있음 | `configs/groups.json` |

## 주요 결과

평가 시드 1000~1049(조건당 50회). 괄호는 냄새 차단(ORN 손상) 또는 맹목 기준선, OC는 냄새 기여도(%p).

| 방법 | 작은 실험장 4×2 m | OC | 큰 실험장 8×4 m | OC |
| --- | --- | --- | --- | --- |
| surge-cast (손 설계) | 94 (0) | 94 | 82 (0) | 82 |
| Braitenberg | 2 | – | 0 | – |
| V1 분리 없음 | 98 (96) | 2 | 0 (0) | 0 |
| V2 출력부만 | 52 (48) | 4 | 24 (26) | −2 |
| V3 경로 비분리 | 76 (4) | 72 | 78 (26) | 52 |
| **V4 완전 분리** | **66 (4)** | **62** | **76 (26)** | **50** |

<p align="center">
<img src="docs/assets/fig2_variants.png" width="49%" alt="V1~V4 성공률과 냄새 기여도">
<img src="docs/assets/fig_lesion_heat.png" width="49%" alt="손상 실험 히트맵">
</p>

- **세포유형으로 분리해야 냄새가 쓰입니다.** V3·V4는 냄새 기여도 50~72%p(Fisher p < 10⁻⁶), V1·V2는 4%p 이하.
- **경로까지 분리해야 손상 결과가 해부학과 맞습니다.** V4에서만 PN → FBT → PFL3 각 단계를 손상하면 추적이 멈춥니다. V3는 PN을 손상해도 54%가 남습니다.
- **FBT 선택은 우연이 아닙니다.** FBT 노드를 무작위 FB 접선뉴런 4종이나 무작위 세포유형 4종으로 바꾸면 큰 실험장 냄새 기여도가 +50%p에서 평균 +9%p, −1%p로 떨어집니다(각 10세트).
- **센서를 후각에 연결할 때만 의미가 있습니다.** 같은 센서를 습도·온도·미각·시각 뉴런에 연결하면 기여도가 0 근처입니다.

<p align="center">
<img src="docs/assets/fig5_random_replacement.png" width="49%" alt="중계 세포유형 무작위 대조">
<img src="docs/assets/fig_traj4.png" width="49%" alt="V1~V4 궤적">
</p>

원본 수치는 [`results/separation/`](results/separation)에 있습니다: `summary.csv`(튜닝·손상), `arena.csv`(실험장 크기), `full_compare.csv`(V1~V4 × 두 실험장 × 7개 손상), `random_replacement.csv`(무작위 대체 대조), `sensor_entry.csv`(센서 입력 위치).

## 실행 방법

모든 명령은 저장소 최상위 폴더에서 실행합니다.

```bash
pip install numpy scipy pandas matplotlib

python src/run_separation.py data --trials 50      # V1~V4 튜닝·평가·손상 → summary.csv, tuning.csv
python src/eval_arena.py data --trials 50          # 실험장 크기 비교 → arena.csv
python src/full_compare.py data --trials 50        # V1~V4 전체 조건 비교 → full_compare.csv
python src/random_replacement.py data --sets 10    # FBT 무작위 대체 대조 → random_replacement.csv
python src/sensor_entry.py data --trials 50        # 센서 입력 위치 대조 → sensor_entry.csv
python src/trace_event.py data                     # 냄새 이벤트 하나가 회로를 지나는 과정 출력

python src/make_demos.py data --demo compare --seed 1002   # 데모 GIF (compare, odor, lesion, v1trap, surge)
python src/make_demos.py data --scan large                 # 데모용 시드 고르기
```

데이터 없이 임시 행렬로 돌려 보기: `python src/run_experiments.py --trials 30`

### 데이터 준비

[FlyWire Codex](https://codex.flywire.ai) Download에서 아래 3개 파일을 받아 `data/`에 둡니다(합계 약 70 MB). 원본 데이터는 FlyWire 이용 조건에 따라 이 저장소에 올리지 않습니다(`.gitignore`로 제외).

- `connections_princeton.csv.gz`
- `classification.csv.gz`
- `consolidated_cell_types.csv.gz`

## 폴더 구조

```
src/          시뮬레이터, 제어기, 커넥톰 회로 생성, 실험·데모 스크립트
configs/      노드 그룹 ↔ FlyWire 클래스/세포유형 매핑 (groups*.json)
data/         FlyWire 원본 데이터 (git 제외)
results/
  separation/ V1~V4 비교, 실험장 크기, 손상, 무작위 대체, 센서 입력 위치 (논문 결과)
  flywire/    FlyWire 행렬 첫 실행, 중계 세포유형 점수(bridge_scores.csv), demo.gif
  baseline/   임시(손으로 정한) 행렬로 돌린 초기 비교
docs/         GitHub Pages 프로젝트 페이지와 그림·GIF (docs/assets)
paper/        중간논문 원고
papers/       관련 논문 오픈 액세스 PDF와 목록
```

| 파일 | 내용 |
| --- | --- |
| `src/sim.py` | 퍼프 기반 간헐 플룸, 가스센서 모델(1차 지연 + 노이즈), `run_trial()` |
| `src/controllers.py` | `Braitenberg`, `SurgeCast`, `ConnectomeController` (`lesion=`으로 손상: `W[:, j] = 0`) |
| `src/connectome.py` | FlyWire CSV에서 그룹 간 유효 연결을 구하는 `build_from_flywire()` |
| `src/find_bridge_types.py` | PN→PFL3 중계 세포유형 점수 (FBT 선택 근거) |
| `src/make_demos.py` | README·프로젝트 페이지용 데모 GIF |

## 관련 연구

- 초파리 냄새 탐색 회로: Álvarez-Salvado 2018, Demir 2020, Matheson 2022(FB 접선뉴런), Westeinde 2024·Mussells Pires 2024(PFL3), Rayshubskiy(DNa02), Hulse 2021(중심복합체 커넥톰).
- 커넥톰 기반 모델: FlyWire(Dorkenwald 2024, Schlegel 2024), Shiu 2024(뇌 전체 LIF), NeuroMechFly v2, Jin & Sui 2025, [binivin/drosophila-connectome-odor-navigation](https://github.com/binivin/drosophila-connectome-odor-navigation)(MaleCNS 532뉴런, 학습된 출력층).
- 냄새원 탐색 알고리즘: surge-cast, infotaxis(Vergassola 2007), GADEN(Monroy 2017), Francis 2022 리뷰.

오픈 액세스 PDF는 [`papers/`](papers)에 있습니다.

## 한계

- 시뮬레이션 결과입니다. 플룸은 난류를 직접 푼 CFD가 아니라 퍼프 기반 확률 모델입니다.
- 상풍 방향 입력(WIND → PFL3, 가중치 1)과 고정 풍향은 가정입니다.
- 전진 노드(DNp09)가 억제되어 전진 속도가 최저값(0.06 m/s)에 머무는 경우가 많습니다.
- hemibrain·MaleCNS 등 다른 커넥톰으로 교차 검증하지 않았습니다.

## 인용

```bibtex
@misc{han2026connectomeodor,
  title  = {Separating the Fly Connectome by Functional Pathway Makes Odor Count:
            A Learning-free Odor Source Localization Controller},
  author = {Han, Seungyeob},
  year   = {2026},
  note   = {Modulabs},
  url    = {https://github.com/as9864/FlyConnectomeOdorTrackingRobot}
}
```
