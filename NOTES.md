# IntMPC

> 2026-11-18 인계 문서다(intmpc 브랜치: 합류만, P-IDM H=3 s, 타원 충돌 제약, 0.1 s 실시간 solver, 테스트 15개, bench_mpcc.py). intmpc-train 브랜치의 설정과 실행 방법은 **README.md**를 따른다. 바뀐 결정은 PLAN.md의 D-27–D-29, LT-01–LT-08.

Brito, Agarwal, Alonso-Mora, "Learning Interaction-Aware Guidance for Trajectory Optimization in Dense Traffic Scenarios", T-ITS 2022 구현.
설계는 `IntMPC Design Docs`(U-01–U-21)와 [PLAN.md](PLAN.md)의 D-01–D-26을 따른다. 모든 값은 `intmpc/config.py`에 있다.

## 학습 실행 순서 (GPU 머신)

설정은 `intmpc/config.py` 기본값을 그대로 쓴다. 학습은 mixed 환경에서 MPCC 충돌 제약 없이 한다(논문 Algorithm 1). 평가는 세 setting에서 충돌 제약을 켜고 K=1로 한다(VI-H2).

1. 설치
   ```
   git clone -b intmpc https://github.com/isy6439/SADSC2026-final-project.git
   cd SADSC2026-final-project/IntMPC && uv sync
   ```
2. 확인 (각 수 분)
   - `uv run python -c "import torch; print(torch.cuda.is_available())"`가 `True`인지 본다. PyPI torch 2.15 wheel은 CUDA 13 빌드라서, `False`면 `nvidia-smi`로 드라이버 버전을 확인한다.
   - `uv run python -m pytest -q`: 15 passed.
   - `uv run python scripts/bench_mpcc.py --mode train --procs 7`: MPCC 실패율을 본다. 이 PC에서는 0.2%였다. 이보다 크게 높으면 `train.py --workers`를 줄인다(기본 7, 논문 Table I).
   - `uv run python scripts/train.py --K 2 --out runs/smoke --total 20000`: 끝나면 `runs/smoke/actor.pt`가 생기고, 로그에 `loss_q`와 `alpha`가 찍힌다.
3. 본 학습 (20M transition)
   ```
   nohup uv run python scripts/train.py --K 2 --out runs/k2 > k2.log 2>&1 &
   ```
   - K=2를 먼저 돌린다. Table I 값이고, Table V에서 성능이 가장 좋다.
   - 끊기면 같은 명령에 `--resume`을 붙인다. `latest.pt`는 500k transition마다 저장된다.
   - 시간이 남으면 `--K 1 --out runs/k1`도 돌린다. 두 학습을 동시에 돌리면 worker가 14개라 CPU 코어가 충분할 때만 한다.
   - 소요 시간: 논문은 i9 CPU에서 약 20 h(VI-A)였다. 우리 추정은 정책당 약 40 h지만 검증하지 않았다. 남은 시간은 (20M − transitions) / fps로 계산한다.
4. 모니터링: `runs/k2/train_log.csv`에 1만 transition마다 한 줄씩 남는다.
   - 속도: `fps`
   - 최근 200 episode 결과: `rate_success`, `rate_collision`, `rate_offroad`, `rate_timeout`
   - MPCC fallback 비율: `fallback_rate`
   - SAC 학습 상태: `loss_q`, `loss_pi`, `alpha`, `entropy`
5. 평가: `uv run python scripts/evaluate.py --ckpt runs/k2/actor.pt --out results/k2 --procs <물리 코어 수>`를 돌리면 `results/k2/results.md`가 나온다.
6. 돌려줄 파일
   - `runs/k2/`의 `run.json`, `train_log.csv`, `episodes.csv`, `actor.pt`, `final.pt`
   - `results/k2/` 폴더
   - `latest.pt`는 replay를 포함해 커서 보내지 않아도 된다.

기대 수치 (성공/충돌/offroad/timeout %, 100회. 논문은 offroad를 따로 세지 않음)

| | cooperative | mixed | noncooperative |
|---|---|---|---|
| MPCC 고정 v_ref=2 (이 구현) | 62/0/4/34 | 63/15/1/21 | 14/63/1/22 |
| MPCC (논문 Table II) | 78/11/–/10 | 62/22/–/16 | 26/57/–/19 |
| IntMPC K=2 (논문 Table V) | 88/0/–/12 | 72/0/–/28 | 37/0/–/63 |

## 세팅

- `uv sync` (Python 3.11). uv가 PATH에 없으면 `python -m uv sync`로 실행한다.
- 주요 버전: highway-env 1.12.1, casadi 3.8.2(IPOPT), torch 2.15.0(로컬은 CPU), numpy, scipy.
- GPU 머신(Linux): `uv sync`를 하면 PyPI torch wheel에 CUDA가 포함되어 있다. `python -c "import torch; print(torch.cuda.is_available())"`로 확인한다.

## 실행 (IntMPC 폴더에서)

| 목적 | 명령 |
|---|---|
| 테스트 | `.venv/Scripts/python -m pytest -q` |
| MPCC 속도 | `.venv/Scripts/python scripts/bench_mpcc.py --mode train --procs 7` (`--mode eval`, `--deadline 10`이면 제한 없는 분포) |
| GIF | `.venv/Scripts/python scripts/render_episode.py --setting mixed --vref 2` (seed 생략 시 랜덤, `--ckpt runs/k1/actor.pt`로 정책) |
| smoke 학습 | `.venv/Scripts/python scripts/train.py --K 1 --out runs/smoke --total 20000` |
| 본 학습 | `python scripts/train.py --K 1 --out runs/k1`, `--K 2 --out runs/k2` (20M transition, 끊기면 `--resume`) |
| 1차 평가 | `python scripts/evaluate.py --ckpt runs/k1/actor.pt runs/k2/actor.pt --out results/first --procs 4` |

- 학습 출력(`runs/<name>/`): `run.json`(config, 버전, 코드 hash), `train_log.csv`, `episodes.csv`, `ckpt_*.pt`, `latest.pt`(replay 포함), `final.pt`, `actor.pt`.
- 평가 출력(`results/<name>/`): `episodes.jsonl`(§13 기록, 충돌 진단 포함), `results.csv`, `results.md`, `meta.json`.
- 평가 `--procs`는 물리 코어 수 이하로 둔다. 0.1 s deadline이 wall clock이기 때문이다.

## 주의

- 학습 머신에서 먼저 `bench_mpcc.py --mode train --procs 7`로 deadline 실패율을 확인한다. 이 PC에서는 0.2%였다.
- 같은 seed라도 solver timeout 시점에 따라 결과가 달라질 수 있다(wall-clock deadline).
- 프로세스마다 한 번 나오는 casadi `FutureWarning`(legacy casadi 3.7.2 behaviour)은 무시해도 된다.
- 첫 실행 때 각 worker가 도로 경계 테이블(`cache/`)을 만드느라 시작이 약 15초 늦다. 이후에는 cache를 읽는다.
- 이 PC에는 C 컴파일러가 없어 CasADi codegen/jit을 쓰지 않았다. Linux에서 gcc로 jit을 쓰면 MPCC가 더 빨라질 수 있지만 검증하지 않았다.
- `env_utils.py`는 이전 프로젝트에서 복사한 파일이고 IntMPC 코드는 쓰지 않는다.
