# IntMPC 학습 패키지: multi-regime 합류

Brito et al., "Learning Interaction-Aware Guidance for Trajectory Optimization in Dense Traffic Scenarios" (IEEE T-ITS 2022) 구현을 확장한 것이다. 도로 하나에서 교통 혼잡도와 협조도를 에피소드마다 무작위로 바꾸고, 정책 하나가 막힌 교통부터 원활한 교통까지 모두 합류하도록 학습한다. 시나리오 이름은 `highway`이고, 모든 명령에 `--scenario highway`를 붙인다.

- SAC 정책이 속도 기준 v_ref를 고른다(논문 Eq. 2a). MPCC(CasADi + IPOPT)가 reference path를 따라가며 v_ref를 추종한다.
- 다른 차량(TV)은 논문의 P-IDM(Def. 3, Eq. 9)으로 움직인다.

## 고정 설정

아래 값은 모두 코드 기본값이다(`intmpc/config.py`의 `highway_config()`). 옵션 없이 실행하면 그대로 적용되니 바꾸지 않는다. 바꾸면 `run.json`의 `config_hash`도 달라진다.

| 항목 | 값 |
|---|---|
| P-IDM 예측 horizon H | 1.5 s |
| 충돌 제약 | TV를 AV와 같은 원 3개로 근사 |
| Solver | ideal solver: 시간 제한 없음, 결과가 결정적(`solver_deadline=1000`) |
| MPCC | dt 0.1 s, horizon은 경로별 N=15 / 20 / 30 (아래 표) |
| AV 속도 상한 / 장애물 탐지 반경 | 24 m/s / 40 m |
| 학습 | mixed 협조도, 학습 중 충돌 제약 없음(논문 Algorithm 1), K=2, worker 7개, 20M transition |
| 평가 | cooperative / mixed / noncooperative × 흐름속도 v_tr 5개 × seed, 결정적 행동, K=1, 충돌 제약 켬 |

설계 결정과 근거는 [PLAN.md](PLAN.md)의 HW-01–HW-08과 HW 점검 행, 그리고 `intmpc/highway.py` 머리말에 있다. PLAN.md는 프로젝트 전체 기록이라 이 브랜치에 없는 내용도 들어 있다. 비보호 좌회전(LT 행, `intersection.py`), 예전 설정(D-26의 H=3 s 등)이 그렇다. 이 브랜치에 해당하는 것은 합류 관련 D 행, D-27–D-29, HW 행이다.

## 시나리오: 한 에피소드의 흐름

1. **도로 (모든 에피소드 공통).** merge-v0 형태이고, 가속차로는 155 m(x 230–385)다. TV는 본선을 달리다 x = 575에서 제거되고 뒤쪽에 다시 생긴다.
2. **교통 상태 (에피소드마다 무작위).**
   - **혼잡도:** 흐름속도 v_tr ~ U(1, 19) m/s를 뽑는다.
     - TV 간격은 그 속도의 IDM 평형간격 × U(0.89, 1.11)이다. v_tr 1이면 8.6 m, 10이면 23.8 m, 19면 86.8 m다.
     - TV 초기속도는 v_tr, 목표속도는 v* ~ U(18, 22)이고, TV 대수는 도로를 채우도록 정한다.
     - 그래서 막힌 도로는 "모두 20 m/s로 달리고 싶은데 간격이 좁아 느린" 상태다.
   - **협조도:** TV마다 c_i ~ U(0, 4)(mixed)를 뽑는다. TV는 AV의 예측 횡위치가 자기 차로 중심에서 c_i보다 가까우면 양보한다.
3. **진입과 관찰.** AV는 x = 240에서 v0 = max(v_tr, 5) m/s로 진입한다(본선이 막혀도 램프는 막히지 않음). 가속차로 절반(x = 307.5)까지는 이 속도로 직진한다. 이 구간에서는 정책 행동이 쓰이지 않고, 학습 데이터에도 넣지 않는다.
4. **경로 선택 (한 번).** 절반 지점에서 AV 앞 60 m TV의 평균속도 v_flow(2 s 평활)를 보고 규칙으로 경로를 고르고, 끝까지 유지한다.

   | 경로 | 조건 | 차로 변경 구간 | MPCC horizon |
   |---|---|---|---|
   | C | v_flow < 6 m/s | x 367–382 (15 m) | 1.5 s (N=15) |
   | M | 6 ≤ v_flow < 14 | x 347–382 (35 m) | 2 s (N=20) |
   | F | v_flow ≥ 14 | x 312–382 (70 m) | 3 s (N=30) |

   세 경로 모두 가속차로 끝 3 m 전(x = 382)에서 본선에 들어가고, 그 전까지는 직선이다.
5. **속도 조절.** 경로를 고른 뒤부터는 K 주기마다 정책이 g ∈ [0, 2]를 낸다. MPCC는 v_ref = g × max(v_flow, 2.5)를 따른다(상한 24 m/s).
6. **종료 조건.**
   - 성공: x ≥ 400, 차체 전체가 본선 안, heading이 5° 이내
   - 실패: 충돌, 도로 이탈, 60 s 경과(timeout)

**보상:**
- 매 주기: 속도항 v × 3.5 / max(v_tr, 3.5)
- 페널티: MPCC 실패 −1, 근접 −1.5(원 간 거리 ≤ 2r + max(0.7, 0.2·v)), 충돌 −300, 도로 이탈 −300

**관측 (21차원):**
- 변경 구간 끝까지와 가속차로 끝까지 남은 시간(거리 ÷ v_base)
- AV 횡오프셋, heading, v / v_base
- 경로 one-hot(선택 전 / C / M / F)
- 앞·뒤 TV 상대 상태와 존재 여부
- v_base / 20
- 앞쪽 교통의 차두시간

## 파일

| 경로 | 내용 |
|---|---|
| `intmpc/config.py` | 모든 파라미터. `highway_config()`가 이 시나리오의 설정이다 |
| `intmpc/highway.py` | 교통 생성, 경로 라이브러리와 선택 규칙, v_ref 변환, 보상, 관측 |
| `intmpc/env.py` | 환경 공통 부분: 한 주기 진행, 충돌·이탈 판정 |
| `intmpc/geometry.py`, `intmpc/traffic.py`, `intmpc/mpcc.py`, `intmpc/vehicle.py`, `intmpc/sac.py`, `intmpc/runinfo.py` | 도로·경로, TV와 P-IDM, MPCC, 차량 모델, SAC, 재현성 기록 |
| `scripts/train.py` | 학습(학습 에피소드 GIF 자동 저장 포함) |
| `scripts/plot_training.py` | 학습 곡선(평균 리워드, 성공률·충돌률) |
| `scripts/evaluate.py` | 평가 |
| `scripts/render_episode.py` | 평가 에피소드 GIF, 학습 GIF 렌더러 |
| `tests/` | 설치 확인용 테스트 21개 |
| `PLAN.md` | 설계 결정 기록(D-xx, HW-xx) |

## 1. 설치

GPU 머신(Linux)에서 실행한다. Python은 3.11이다.

```bash
git clone -b intmpc-multiregime https://github.com/isy6439/SADSC2026-final-project.git
cd SADSC2026-final-project/IntMPC
uv sync
uv run python -c "import torch; print(torch.cuda.is_available())"   # True
uv run python -m pytest -q                                            # 21 passed
```

- PyPI의 torch 2.15 wheel은 CUDA 13 빌드다. `False`면 `nvidia-smi`로 드라이버 버전을 확인한다.
- uv가 없으면 `pip install uv`로 설치한다. 아래의 `uv run python`은 가상환경을 켠 상태의 `python`과 같다.
- pytest 출력의 "warnings"는 CasADi의 FutureWarning 안내이고 실패가 아니다.

## 2. 학습

모든 명령은 `IntMPC/` 폴더에서 실행한다.

> **주의:** 스크립트의 `--scenario` 기본값은 `merge`(단일 합류)다. `--scenario highway`를 빠뜨리면 multi-regime이 아니라 단일 합류로 학습·평가된다. `run.json`의 `"scenario"`가 `"highway"`인지 확인한다.

**smoke test.** 몇 분 동안 짧게 돌려 본다.

```bash
uv run python scripts/train.py --K 2 --scenario highway --out runs/smoke_hw --total 20000
```

끝나면 다음을 확인한다.
- `runs/smoke_hw/actor.pt`가 생겼다.
- `train_log.csv`의 `loss_q`, `alpha`가 유한한 값이다.
- `gifs/`에 GIF가 생겼다.

**본 학습.** 20M transition을 돌린다.

```bash
nohup uv run python scripts/train.py --K 2 --scenario highway --out runs/hw_k2 > runs/hw_k2.log 2>&1 &
```

- **재개:** 같은 `--out`, `--K`, `--scenario`에 `--resume`을 붙인다. `latest.pt`(replay 포함)에서 이어서 학습한다.
- **`--total`이 세는 것:** 경로 선택 전 직진 구간을 포함한 전체 환경 step이다. replay에는 행동이 실제로 쓰인 step만 들어가고, gradient update는 저장된 transition 수만큼 한다.
- **CPU 사용:** MPCC는 worker 프로세스에서 CPU로 돌고, GPU는 SAC update에만 쓴다. 학습 1개는 worker 7개, learner 1개, GIF 렌더러 1개를 쓴다. 코어가 모자라면 `--workers`를 줄인다.

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--K` | (필수) | 정책 조회 간격. 논문 Table I은 2 |
| `--scenario` | `merge` | 이 패키지에서는 항상 `highway` |
| `--total` | 20000000 | 총 환경 step |
| `--workers` | 7 | 환경 worker 수 |
| `--seed` | 1000 | 학습 seed. 평가 seed 0–99와 겹치지 않는다 |
| `--save-every` / `--log-every` | 500000 / 10000 | 체크포인트 / 로그 간격 |
| `--no-replay` | 꺼짐 | `latest.pt`에 replay를 저장하지 않는다(재개 불가) |
| `--no-gifs`, `--gif-skip` | 꺼짐, 2 | 학습 GIF 끄기, GIF에 그리는 주기 간격 |

### 학습 출력 (`--out` 폴더)

| 파일 | 내용 |
|---|---|
| `run.json` | 전체 config, config_hash, code_hash, 패키지 버전 |
| `train_log.csv` | 1만 step마다 1행. 최근 200 에피소드의 성공·충돌·이탈·timeout 비율, `fallback_rate`, `loss_q`, `loss_pi`, `alpha`, `entropy`, `q`, `fps` |
| `episodes.csv` | 학습 에피소드마다 1행. outcome, return, 길이, MPCC 실패 사유, 그 에피소드의 `v_tr`, 선택된 `path` |
| `ckpt_<step>.pt`, `latest.pt`, `final.pt`, `actor.pt` | 50만 step마다(replay 없음), 재개용(replay 포함), 마지막 상태, 평가용 actor |
| `gifs/` | 학습 에피소드 GIF |

### 학습 GIF

step이 다음 값에 도달할 때마다 GIF를 하나씩 남긴다. 20M 학습이면 51개다.
- 200 단위: 200–1,000
- 1,000 단위: 2,000–10,000
- 1만 단위: 20,000–100,000
- 10만 단위: 200,000–1,000,000
- 100만 단위: 2,000,000–20,000,000

동작 방식은 다음과 같다.
- 각 시점 이후 처음 새로 시작하는 학습 에피소드 하나를 기록한다.
- 별도 프로세스에서 렌더링하므로 학습은 멈추지 않는다. 디스플레이가 없는 서버에서도 그려진다.
- 파일 이름은 `gifs/t<시점>_w<worker>_ep<에피소드>_<outcome>.gif`이고, 제목 줄에 그 에피소드의 v_tr과 경로가 적힌다.
- 학습 에피소드라 행동이 확률적이고 충돌 제약이 없다. 그래서 학습 초반에는 충돌이 많은 것이 정상이다.

### 학습 곡선

```bash
uv run python scripts/plot_training.py runs/hw_k2          # -> runs/hw_k2/training_curves.png
```

- (a) 평균 에피소드 리워드, (b) 성공률(실선)과 충돌률(점선)을 그린다. 둘 다 최근 200 에피소드 이동 평균이고, 가로축은 학습 step이다.
- 학습 도중에도 쓸 수 있다.
- 혼잡도별 학습 상황은 `episodes.csv`의 `v_tr`, `path` 열로 나눠 볼 수 있다.

## 3. 평가

학습이 끝난 `actor.pt`를 평가한다. ideal solver를 쓰므로 결과는 `--procs`와 무관하다. `--procs`는 CPU 코어 수에 맞춘다.

```bash
uv run python scripts/evaluate.py --scenario highway --ckpt runs/hw_k2/actor.pt --out results/hw_k2 --seeds 50 --procs 16
```

- **평가 격자:** 3 setting × 흐름속도 v_tr 5개(기본 2, 5, 10, 15, 19 m/s) × seed다. `--vtr`로 바꿀 수 있다(예: `--vtr 1 3 6 12 18`). `--seeds 50`이면 체크포인트당 750 에피소드다.
- **체크포인트 형식:** `--ckpt`에는 `actor.pt`, `ckpt_*.pt`, `final.pt`, `latest.pt`를 넣을 수 있고, 여러 개를 한 번에 넣어도 된다. 체크포인트가 다른 시나리오로 학습된 것이면 오류로 멈춘다.
- **기준선:** MPCC + 고정 g다. `--const-vref 1.0`처럼 넣는데, 이 시나리오에서는 이 값이 v_ref가 아니라 g(= v_ref / v_base)다.
- **빠른 확인:** `--settings mixed --vtr 3 10 --seeds 5`
- **출력:**

| 파일 | 내용 |
|---|---|
| `results.md`, `results.csv` | 정책 × setting × v_tr별 success / collision / offroad / timeout %, 성공 에피소드의 time-to-goal 평균 ± 표준편차 |
| `episodes.jsonl` | 에피소드별 기록(outcome, 종료 시각, v_tr, 선택 경로, 결정 시점의 v_flow, MPCC 실패 사유, 충돌 상대 TV) |
| `meta.json` | 평가 config, 정책 목록, 체크포인트 hash |

평가 에피소드를 GIF로 보려면 다음을 쓴다. 충돌 제약을 켜고 결정적 행동으로 돌린다. 제목 줄에 v_tr, TV 간격과 대수, 선택 경로와 그 근거(v_flow), g → v_ref가 표시된다.

```bash
uv run python scripts/render_episode.py --scenario highway --ckpt runs/hw_k2/actor.pt --setting mixed --seed 3 --skip 2 --out figures/hw_mixed_seed3.gif
```

## 4. 알아둘 점

- 정책 성능은 `train_log.csv`의 비율보다 평가 결과(`results.md`)로 판단한다. 학습 에피소드는 확률적 행동이고 충돌 제약이 없다.
- 평가에서 v_tr을 고정하면 TV 간격과 대수도 그 v_tr에 맞춰 정해진다(`--vtr`). seed가 같으면 협조도 c_i 표본과 간격 난수는 v_tr과 관계없이 같은 흐름에서 뽑는다.
- IDM 가속도 식(Eq. 9)에는 감속 하한이 없다(설계서와 같음). 학습 중 AV가 TV 바로 앞에 끼어들면 그 TV의 감속도가 순간적으로 매우 커질 수 있다. 점검에서 TV끼리 충돌은 없었다(PLAN.md HW 점검).
