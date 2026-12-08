# IntMPC: interaction-aware MPC with learned velocity guidance

Code for the final report *Interaction-aware MPC with learned velocity guidance* (`reports/final_report_draft.pdf`; the graded commit hash is written in the report). A soft actor-critic policy chooses a velocity reference, and an MPCC (CasADi + IPOPT) turns it into a feasible, collision-free motion, for a dense ramp merge, an unprotected left turn and a multi-regime merge.

## Reproduce the report (one command, no training)

```bash
git clone -b final-submission https://github.com/hongiyoyo/SADSC2026-IntMPC.git && cd SADSC2026-IntMPC
uv sync                                       # Python >= 3.11, locked dependencies (uv.lock)
uv run python scripts/reproduce.py            # all tables, figures and GIFs; about 6-8 h with 8 processes
uv run python scripts/reproduce.py --quick    # pipeline check, 3 seeds per cell, about 30 min
```

Outputs go to `results/repro/`:

| Output | Report |
|---|---|
| `report_tables.md` | Tables 1-4; compared automatically with `results/expected_report_tables.md` |
| `fault.csv`, `fault.json` | at-fault / TV-caused classification of every collision (at-fault rows of Tables 1-2) |
| `figures/fig_fault.pdf`, `fig_fault_lt.pdf`, `fig_regime.pdf` | Figures 2-4 |
| `gifs/*.gif` | the episodes shown in Figures 2-4 |
| `<scenario>/episodes.jsonl`, `results.csv`, `meta.json` | per-episode logs and configuration of every evaluation |

Figure 1 (computation time of the week-4 scenario-tree SMPC) comes from the week-4 SMPC code, not from this package.

**Scenarios and seeds.** Evaluation seed `s` initialises all randomness through `np.random.SeedSequence([20221010, s])`; training uses `SeedSequence([train_seed, worker, episode])`, so the sets are disjoint. The solver runs without a time limit, so a seed replays bit-identically on one machine; floating-point differences in IPOPT on other hardware can change individual episodes.

| Report | Scenario | Methods | Cooperation settings | Seeds |
|---|---|---|---|---|
| Table 1, Fig. 2 | dense merge | MPCC (v_ref = 2), RL-only, ours | cooperative, mixed, non-cooperative | 0-99 |
| Table 2, Fig. 3 | unprotected left turn | MPCC (v_ref = 2), RL-only, ours | cooperative, mixed, non-cooperative | 0-99 |
| Table 3 | both, TVs = highway-env IDM (merge gaps x 1.35) | MPCC (v_ref = 2), RL-only, ours | mixed | 0-99 |
| Table 4, Fig. 4 | multi-regime merge, v_tr = 2, 5, 10, 15, 19 m/s | ours | mixed | 0-49 per speed |

**Trained weights** (`weights/`): `merge_actor_10M.pt` (dense merge, 10M transitions), `left_turn_ckpt_7M.pt` (left turn, 7M), `multiregime_actor_20M.pt` (multi-regime, 20M).

## Module structure

```
intmpc/                 simulator, planner and learner (one configuration in config.py)
  config.py             all parameters (EnvConfig, SACConfig) and the scenario configurations
  env.py                closed-loop environment: one control cycle per step(v_ref), observation, reward, outcome
  geometry.py           merge road, reference path, drivable-region bounds
  intersection.py       left-turn road and path, oncoming TVs with stop line
  highway.py            multi-regime merge: traffic regimes, lane-change paths C/M/F, flow-scaled action
  traffic.py            TVs: predictive IDM (training), highway-env IDM (robustness), spawn and removal
  mpcc.py               MPCC (CasADi + IPOPT) and braking fallback
  sac.py                soft actor-critic
  vehicle.py            kinematic bicycle, footprint, collision test
  runinfo.py            run metadata (configuration hash, versions)
scripts/
  reproduce.py          the one command above
  evaluate.py           closed-loop evaluation of a policy or a constant v_ref
  fault_analysis.py     counterfactual at-fault classification of collisions
  report_tables.py      Tables 1-4 from the evaluation folders
  plot_snapshots.py     Figures 2-4
  render_episode.py     episode GIFs
  train.py              training (not needed to reproduce the report)
  plot_training.py, plot_report.py, bench_mpcc.py, play.py   training curves, extra plots, solver benchmark, keyboard game
tests/                  unit tests: uv run python -m pytest -q
reports/                report and design-review sources, figures
PLAN.md                 decision log (Korean)
```

---

# (팀 내부용) IntMPC 학습 패키지: 합류 / 비보호 좌회전

Brito et al., "Learning Interaction-Aware Guidance for Trajectory Optimization in Dense Traffic Scenarios" (IEEE T-ITS 2022) 구현이다. SAC 정책이 속도 기준 v_ref를 고르고, MPCC(CasADi + IPOPT)가 reference path를 따라가며 v_ref를 추종한다. 시나리오는 두 개다.

- `merge`: 램프 합류 (논문 VI-B1)
- `left_turn`: 비보호 좌회전 (논문 VI-B2)

## 고정 설정

아래 값은 모두 `intmpc/config.py` 기본값이다. 옵션 없이 실행하면 그대로 적용되니 바꾸지 않는다. 바꾸면 `run.json`의 `config_hash`도 달라진다.

| 항목 | 값 | config 필드 |
|---|---|---|
| P-IDM 예측 horizon H | 1.5 s | `pidm_horizon` |
| 충돌 제약 | TV를 AV와 같은 원 3개로 근사 | `coll_shape="discs"` |
| Solver | ideal solver: 시간 제한 없음, 결과가 결정적 | `solver_deadline=1000` |
| MPCC | N=15, dt 0.1 s (1.5 s) | `horizon_n`, `dt` |
| 학습 | mixed, 충돌 제약 없음(논문 Algorithm 1), 20M transition, worker 7개, K=2 | `SACConfig` |
| 평가 | cooperative / mixed / noncooperative × seed 0–99, 결정적 행동, K=1, 충돌 제약 켬 | `scripts/evaluate.py` |

설계 결정의 근거는 [PLAN.md](PLAN.md)에 있다(D-01–D-29, 좌회전 LT-01–LT-08). [NOTES.md](NOTES.md)는 2026-11-18 인계 문서라 설정이 옛 값이다(H=3 s, 타원 제약, 실시간 solver). 이 README와 다르면 이 README를 따른다.

## 파일

| 경로 | 내용 |
|---|---|
| `intmpc/config.py` | 모든 파라미터(`EnvConfig`, `SACConfig`), 좌회전 관측 스케일 |
| `intmpc/env.py` | 환경: `reset(seed)`, `step(v_ref)`, 관측, 보상, 종료 |
| `intmpc/geometry.py` | 합류 도로, reference path, 도로 경계 테이블 |
| `intmpc/intersection.py` | 좌회전 도로(highway-env intersection-v0), 경로, 반대 방향 TV |
| `intmpc/traffic.py` | TV와 P-IDM |
| `intmpc/mpcc.py` | MPCC |
| `intmpc/sac.py` | SAC actor / critic |
| `intmpc/vehicle.py`, `intmpc/runinfo.py` | 차량 모델·충돌 판정, 재현성 기록 |
| `scripts/train.py` | 학습(학습 에피소드 GIF 자동 저장 포함) |
| `scripts/evaluate.py` | 평가 |
| `scripts/render_episode.py` | 평가 에피소드 GIF, 학습 GIF 렌더러 |
| `scripts/plot_training.py` | 학습 곡선(평균 리워드, 성공률·충돌률) 그래프 |
| `scripts/play.py` | 키보드로 v_ref를 직접 조작하는 게임(사람이 진입할 수 있는지 확인용) |
| `tests/` | 설치 확인용 테스트 24개 |

## 1. 설치

GPU 머신(Linux)에서 실행한다. Python은 3.11이다.

```bash
git clone -b intmpc-train https://github.com/isy6439/SADSC2026-final-project.git
cd SADSC2026-final-project/IntMPC
uv sync
uv run python -c "import torch; print(torch.cuda.is_available())"   # True
uv run python -m pytest -q                                            # 24 passed
```

- PyPI의 torch 2.15 wheel은 CUDA 13 빌드다. `False`가 나오면 `nvidia-smi`로 드라이버 버전을 확인한다.
- uv가 없으면 `pip install uv`로 설치한다. 아래 명령의 `uv run python`은 가상환경을 켠 상태의 `python`과 같다.

## 2. 학습

모든 명령은 `IntMPC/` 폴더에서 실행한다.

**smoke test.** 먼저 몇 분 동안 짧게 돌려 본다.

```bash
uv run python scripts/train.py --K 2 --out runs/smoke_merge --total 20000
uv run python scripts/train.py --K 2 --scenario left_turn --out runs/smoke_lt --total 20000
```

끝나면 다음을 확인한다.
- `runs/smoke_*/actor.pt`가 생겼다.
- `train_log.csv`의 `loss_q`, `alpha`가 유한한 값이다.
- `gifs/`에 GIF가 생겼다.

**본 학습.** 20M transition을 돌린다. 로그는 파일로 남긴다.

```bash
nohup uv run python scripts/train.py --K 2 --out runs/merge_k2 > runs/merge_k2.log 2>&1 &
nohup uv run python scripts/train.py --K 2 --scenario left_turn --out runs/lt_k2 > runs/lt_k2.log 2>&1 &
```

**재개.** 같은 `--out`, `--K`, `--scenario`에 `--resume`을 붙인다. `latest.pt`(replay 포함)에서 이어서 학습한다.

**CPU 사용.** MPCC는 worker 프로세스에서 CPU로 돌고, GPU는 SAC update에만 쓴다. 학습 1개는 worker 7개, learner 1개, GIF 렌더러 1개를 쓴다. 한 머신에서 두 시나리오를 동시에 돌리려면 코어가 16개 이상 필요하다. 모자라면 `--workers`를 줄인다. vec step마다 transition W개를 저장하고 gradient update도 W회 하므로, update와 transition의 비율은 그대로다.

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--K` | (필수) | 정책 조회 간격. 논문 Table I은 2 |
| `--scenario` | `merge` | `merge` / `left_turn` |
| `--total` | 20000000 | 총 transition |
| `--workers` | 7 | 환경 worker 수 |
| `--seed` | 1000 | 학습 seed. 평가 seed 0–99와 겹치지 않는다 |
| `--save-every` | 500000 | 체크포인트 간격(transition) |
| `--log-every` | 10000 | 로그 간격(transition) |
| `--no-replay` | 꺼짐 | `latest.pt`에 replay를 저장하지 않는다(재개 불가, 디스크 절약) |
| `--no-gifs`, `--gif-skip` | 꺼짐, 2 | 학습 GIF 끄기, GIF에 그리는 주기 간격 |

### 학습 출력 (`--out` 폴더)

| 파일 | 내용 |
|---|---|
| `run.json` | 전체 config, config_hash, code_hash, 패키지 버전 |
| `train_log.csv` | `--log-every`마다 1행. `rate_success/collision/offroad/timeout`(최근 200 에피소드), `fallback_rate`, `loss_q`, `loss_pi`, `alpha`, `entropy`, `q`, `fps` |
| `episodes.csv` | 학습 에피소드마다 1행(outcome, return, steps, MPCC 실패 사유) |
| `ckpt_<transition>.pt` | 50만 transition마다 저장(replay 없음) |
| `latest.pt` | 재개용(replay 포함) |
| `final.pt`, `actor.pt` | 마지막 상태, 평가용 actor |
| `gifs/` | 학습 에피소드 GIF |

### 학습 GIF

transition이 다음 값에 도달할 때마다 GIF를 하나씩 남긴다. 20M 학습이면 51개다.
- 200 단위: 200–1,000
- 1,000 단위: 2,000–10,000
- 1만 단위: 20,000–100,000
- 10만 단위: 200,000–1,000,000
- 100만 단위: 2,000,000–20,000,000

동작 방식은 다음과 같다.
- 각 시점 이후 처음 새로 시작하는 학습 에피소드 하나를 기록한다.
- 에피소드가 끝나면 별도 프로세스에서 렌더링하므로 학습은 멈추지 않는다.
- 파일 이름은 `gifs/t<시점>_w<worker>_ep<에피소드>_<outcome>.gif`다.
- 디스플레이가 없는 서버에서도 그려진다.
- 학습 에피소드라 행동이 확률적이고 MPCC에 충돌 제약이 없다. 그래서 학습 초반에는 충돌이 대부분인 것이 정상이다.

### 학습 곡선

`episodes.csv`에서 논문 Fig. 5와 같은 형식의 그래프를 그린다. 학습 도중에도 쓸 수 있다(로그 줄마다 파일이 갱신됨).
- (a) 에피소드 리워드(return)의 평균
- (b) 성공률(실선)과 충돌률(점선)

둘 다 최근 `--window`개(기본 200) 에피소드의 이동 평균이고, 가로축은 학습 transition이다.

```bash
uv run python scripts/plot_training.py runs/merge_k2                          # -> runs/merge_k2/training_curves.png
uv run python scripts/plot_training.py runs/merge_k2 runs/lt_k2 --out runs/curves.png   # 여러 run을 한 그림에
```

학습 에피소드는 확률적 행동이고 충돌 제약이 없으므로, 이 곡선은 학습 진행을 보는 용도다. 정책 성능은 아래 평가로 판단한다.

## 3. 평가

학습이 끝난 `actor.pt`를 평가한다. 체크포인트 하나당 3 setting × seed 100개 = 300 에피소드다. ideal solver를 쓰므로 결과는 `--procs`와 무관하다. `--procs`는 CPU 코어 수에 맞춘다.

```bash
uv run python scripts/evaluate.py --ckpt runs/merge_k2/actor.pt --out results/merge_k2 --procs 16
uv run python scripts/evaluate.py --scenario left_turn --ckpt runs/lt_k2/actor.pt --out results/lt_k2 --procs 16
```

- 좌회전 체크포인트는 `--scenario left_turn`을 붙여야 한다. 체크포인트의 학습 시나리오와 다르면 오류로 멈춘다.
- `--ckpt`에는 `actor.pt`, `ckpt_*.pt`, `final.pt`, `latest.pt`를 넣을 수 있다. 여러 개를 한 번에 넣어 학습 곡선을 볼 수 있다. 예: `--ckpt runs/merge_k2/ckpt_5000002.pt runs/merge_k2/ckpt_10000004.pt runs/merge_k2/actor.pt`. 실제 파일 이름은 폴더에서 확인한다.
- 기준선은 MPCC + 고정 v_ref다. `--const-vref 2.0`처럼 넣고, `--ckpt`와 함께 써도 된다.
- 빠르게 확인하려면 `--settings mixed --seeds 10`을 쓴다.
- 실시간 solver 조건으로 보려면 `--deadline 0.1`을 붙인다. 이때 결과가 CPU 부하에 따라 달라지므로 `--procs`는 물리 코어 수 이하로 둔다.

| 출력 파일 | 내용 |
|---|---|
| `results.md`, `results.csv` | 정책 × setting별 success / collision / offroad / timeout %, 성공 에피소드의 time-to-goal 평균 ± 표준편차 |
| `episodes.jsonl` | 에피소드별 기록(outcome, 종료 시각, MPCC 실패 사유별 횟수, 충돌 상대 TV 정보) |
| `meta.json` | 평가 config, 정책 목록, 체크포인트 hash |

평가 에피소드를 GIF로 보려면 다음을 쓴다. 충돌 제약을 켜고 결정적 행동으로 돌린다.

```bash
uv run python scripts/render_episode.py --ckpt runs/merge_k2/actor.pt --setting mixed --seed 3 --skip 2 --out figures/merge_mixed_seed3.gif
uv run python scripts/render_episode.py --scenario left_turn --ckpt runs/lt_k2/actor.pt --setting mixed --seed 3 --skip 2 --out figures/lt_mixed_seed3.gif
```

## 4. 시나리오

**합류 (`merge`).**
- 도로는 merge-v0이고, 가속차로를 40 m(x 230–270)로 줄였다.
- AV는 x≈243.3에서 3.5 m/s로 출발한다.
- TV 30대가 본선을 달린다. 간격은 U(7,10) m, 속도는 U(3,4) m/s다.
- 성공 조건: x ≥ 285, 차체 전체가 목표 차로 안, heading 5° 이내.

**비보호 좌회전 (`left_turn`).** 설정은 `config.left_turn_config()`이고, `--scenario left_turn`이면 train / evaluate / render / play가 자동으로 쓴다.
- 도로는 highway-env intersection-v0(4지 교차로, 차로폭 4 m)을 90° 돌려 논문 Fig. 4b처럼 본선을 가로로 놓은 것이다. 남쪽 도로는 쓰지 않는다. 진입로를 219 m로 늘려 본선 길이를 460 m로 맞췄다.
- TV는 본선 위 차로를 오른쪽→왼쪽으로 달린다.
  - 간격은 U(12, 15) m, 대수는 25대다. 처음 배치는 30대 배치에서 AV 쪽 선두 5대를 뺀 것과 같다.
  - 속도는 U(3, 4) m/s다(합류와 같음).
- AV는 아래 차로 x=−24(교차로 입구 13 m 전)에서 동쪽으로 출발한다.
- reference path는 x=−4까지 직진한 뒤 반경 6 m(`lt_turn_radius`)로 돌아 위쪽 도로의 오른쪽 차로로 들어간다. 위 차로는 x≈1.7에서 −72°로 가로지른다.
- TV 행동(P-IDM) 수정. 합류에서는 모두 꺼져 있거나 결과가 같다.
  - **D-30:** TV는 AV가 지금 자기 앞에 있고, H(1.5 s)초 뒤 예측 위치로도 앞에 있을 때만 AV를 리더로 둔다.
  - **LT-09 정지선:** TV 차로 x=9(교차로 입구 2 m 안쪽)에 정지선이 있다.
    - 중심이 정지선을 넘은 TV는 AV를 인식해도 그대로 통과한다.
    - 정지선 전에서 AV를 인식한 TV는 정지선 앞에 선다.
  - **LT-10 협조도:** 판정에 쓰는 c_i는 setting 값 + 1이다(cooperative U(3, 5), mixed U(1, 5), noncooperative U(1, 3)). 화면의 숫자와 색은 원래 값으로 표시한다.
  - **LT-11 급정거:** AV를 인식한 TV는 IDM 감속과 −3 m/s² 중 더 강한 쪽으로 감속한다. 3.5 m/s에서 약 2 m 안에 선다.
- 성공 조건: 차체 전체가 위쪽 도로 오른쪽 차로 안, 중심 y ≤ −26, heading이 북쪽에서 5° 이내.
- 관측은 합류와 같은 14차원이다. leader / follower는 TV 진행 방향 기준으로 AV 앞·뒤의 가장 가까운 TV다. 스케일은 `config.LT_OBS_OFFSET/LT_OBS_SCALE`이고, `train.py --scenario left_turn`이 자동으로 쓴다.
- 이 설정에서 MPCC 기준선(고정 v_ref, 충돌 제약 켬, cooperative 50회)의 성공률은 다음과 같다.
  - v_ref 1: 98%(평균 51 s)
  - v_ref 2: 66%
  - v_ref 2의 실패는 대부분 AV가 TV를 피하다 교차로 안에서 경로를 벗어나는 경우다.
- 세부 항목은 `intmpc/intersection.py` 머리말(LT-01–LT-11)과 PLAN.md에 있다.

### 키보드 게임 (`scripts/play.py`)

정책 대신 사람이 v_ref만 조작해 진입이 가능한지 확인하는 도구다. 조향과 가속은 MPCC가 정한다.

```bash
uv run python scripts/play.py                     # 좌회전, cooperative, seed 0, 학습 조건(충돌 제약 끔)
uv run python scripts/play.py --collision --setting mixed --seed 3
```

- 키: ↑/W 액셀, ↓/S 브레이크, Space 정지, R 다시, N 다음 seed, P 일시정지, Esc 종료
- 화면에는 뒤따르는 TV의 인식 상태가 표시된다(예측 위치, 인식 경계, 정지선).
- 결과는 `results/play_log.jsonl`에 쌓인다.
- 게임 옵션 기본값은 `--gap 12 15 --n-tv 25 --radius 6`(학습 설정과 같음)이다.

## 5. 처음 intmpc-train(29625e8) 대비 변경 이력

- **학습 곡선:** `scripts/plot_training.py`를 추가했다(e046029).
- **경로 반경:** 좌회전 경로 반경을 4.5 m에서 6 m로 바꿨다. 4.5 m는 AV 최소 회전반경(5.31 m)보다 작다.
- **TV 인식 (D-30):** P-IDM이 AV의 예측 위치도 TV 앞에 있어야 인식한다.
- **정지선 (LT-09):** 좌회전 정지선(x=9, TV 중심 기준)을 두고, 넘은 TV는 통과하며 인식한 TV는 정지선 앞에 선다.
- **협조도 (LT-10):** 좌회전 협조도를 c + 1로 올렸다.
- **급정거 (LT-11):** 좌회전에서 AV를 인식한 TV가 −3 m/s² 이상으로 감속한다.
- **교통 설정 (LT-12):** 좌회전 TV 간격을 U(12, 15)로, 대수를 25대로 바꿨다(`left_turn_config`).
- **도구:** `scripts/play.py`(키보드 게임)를 추가했다. `render_episode.py --follower`가 좌회전에서도 동작하며 정지선을 표시한다. 렌더링은 창 없이(offscreen) 한다.
- **합류 영향 없음:** 합류 시나리오의 동작은 바뀌지 않았다(기존 ideal solver 에피소드를 비트 단위로 재현).

## 6. 알려진 점

- 정책의 학습 결과는 `train_log.csv`의 `rate_success`보다 평가 결과(`results.md`)로 판단한다. 학습 에피소드에는 충돌 제약이 없고 행동이 확률적이다.
