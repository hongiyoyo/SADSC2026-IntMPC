# IntMPC 구현 계획

기준은 `IntMPC Design Docs`(U-01–U-21)다. 설계서에 없던 값과 해석이 갈리던 항목은 아래 D-01–D-10으로 정했다(2026-11-17 합의). 설계서와 다른 점은 D 항목에만 있다.

## 1. 추가 결정

| ID | 결정 |
|---|---|
| D-01 | Reference path: ramp 중심선(x≤270) → cubic Hermite 전환(x 270→310) → 목표 lane 중심선 y=4(x 310→460). 2 m 호 길이로 재샘플한다. waypoint 접선은 해석적으로 계산한다(유한차분을 쓰면 곡률에 톱니가 생김). 그림 `figures/ref_path_options.png`의 후보 D |
| D-02 | 도로 경계는 λ에 따라 바뀐다. 주행 가능 영역(램프 ∪ 가속차로 x≤310 ∪ 목표 lane, lane 0 제외)에서 AV 반폭 1 m를 빼 [−w_left(λ), w_right(λ)] 테이블을 만들고 CasADi linear interpolant로 쓴다. x>310에서는 목표 lane만 허용되므로, 합류하지 못한 AV는 MPCC가 스스로 정지시킨다 |
| D-03 | Offroad: AV 직사각형 꼭짓점이 하나라도 주행 가능 영역 밖으로 나가면 outcome `offroad`, r=−300, terminal로 처리한다. outcome은 success/collision/offroad/timeout 4개이고 합이 100%다. 같은 substep에서 겹치면 collision > offroad > success 순으로 기록한다. merge-v0의 Obstacle 객체는 쓰지 않고 offroad 판정이 그 역할을 한다 |
| D-04 | P-IDM의 Δx_i는 차량 중심 간 유클리드 거리다(논문 식 9) |
| D-05 | P-IDM(leader, ỹ_H, 가속도)은 0.1초 주기 시작에 한 번 계산하고 두 substep 동안 유지한다 |
| D-06 | TV의 v*_i는 v0_i와 같은 U(3,4) 표본이다. Respawn 위치는 최후미 TV 중심 − U(7,10) m이고, v0(=v*)와 c_i는 새로 뽑는다 |
| D-07 | 보상의 v 항과 near penalty의 d_min은 주기 끝 상태 s_{k+1}에서 계산한다 |
| D-08 | 선행차가 없는 TV는 그 순간 속도로 고정(latch)하고 제거될 때까지 등속으로 간다 |
| D-09 | 충돌 판정에는 TV도 0.05초 Euler로 적분한 substep 상태를 쓴다(선형 보간 안 함) |
| D-10 | Fallback 추종선: \|y_AV − 4\| ≤ 2이면 목표 lane 중심선, 아니면 ramp 중심선 |
| D-11 | (D-02 수정) 도로 경계는 3원 기준이다. 원(r=1.302 m)이 주행 가능 영역 안에 완전히 들어가는 e 범위(erosion)를 λ별 테이블로 만들고 3원 모두에 적용한다. 원의 λ와 e는 λ_k의 접선으로 근사하고, 근사 오차를 덮도록 테이블을 3 cm 더 깎는다 |
| D-12 | §10의 "scaled" dynamics 잔차는 SI 단위 절대값으로 성분별 ≤ 1e-4 |
| D-13 | IPOPT `Solved_To_Acceptable_Level`도 성공 상태로 인정한다(잔차·충돌 검증은 그대로) |
| D-14 | (U-04 수정) 네트워크 입력에만 고정 affine 스케일링(obs − offset)/scale을 적용한다. replay에는 원본 관측을 저장한다. 값은 `SACConfig.obs_offset/obs_scale` |
| D-15 | (§12.1 수정) AV는 가속차로 1/3 지점(D-19 기준 x≈243.3, y=8)에서 heading 0, 3.5 m/s로 출발한다(설계서: 50 m upstream) |
| D-16 | (§9.3 수정) 확장 타원은 α=a+r+0.07, β=b+r+0.07이다. 설계서 값은 대각 방향에서 원이 TV 직사각형에 최대 6.6 cm 파고들어, 검증된 계획대로 가도 충돌이 났다. 안전한 최소 여유는 0.068 m |
| D-17 | (D-10 수정) fallback은 조향 0(현재 heading 유지)에 −6 m/s²이다. 차선 추종 방식은 `fb_mode="lane"`으로 남긴다 |
| D-18 | (§12.1 수정) TV는 30대다(설계서: 50). 첫 TV x=10, 간격 U(7,10) m라 행렬 앞머리가 합류 구간(x≈257)에 놓여, 합류 구간 TV가 약 2–2.5 m/s로 흐른다 |
| D-19 | (merge-v0 수정) 가속차로 길이는 40 m(x=230–270)다(merge-v0: 80 m). 도로는 `geometry.make_network`가 merge-v0와 같은 방식으로 만든다 |
| D-21 | (§12.1 수정) 첫 TV 중심은 x=50이다(설계서: 10). 맨 앞 TV가 x≈298로 성공선(285) 너머까지 차량이 있다 |
| D-20 | (D-01 수정) reference path 전환 구간은 x=254→266(12 m)이다. 최소 곡률반경 5.6 m로 차량 한계(5.3 m) 안에서 가장 급하다. 그림 `figures/ref_path_options_v2.png` 후보 B |
| D-23 | (D-20 수정) reference path 전환 구간을 x=252→267(15 m, 후보 A, 최소 곡률반경 10.2 m)로 완만하게 바꾼다 |
| D-24 | (실험 옵션) `fb_policy="prev_plan"`: fallback 때 마지막으로 검증된 MPCC 계획의 남은 입력을 차례로 쓰고, 다 쓰면(연속 15회 실패) `fb_accel` 제동. 기본값은 논문 Algorithm 2대로 `"brake"` |
| D-25 | (실험 옵션) 충돌 제약 계획 여유: NLP는 k≥2에서 타원값 ≥ 1+`coll_margin`, k=1과 k=0 검사·해 검증은 1+tol 그대로. Forward Euler라 k=1 위치는 s_0로 거의 정해짐. 근거: 기준선 k0 위반 79건 중 77건이 solver 시간초과→제동 직후, 직전 계획 cmin 중앙값 1.005. 2주기 cmin 하락 p99 0.056 → 후보 0.05. 기본값 0(논문 식 (8e)) |
| D-26 | P-IDM에서 TV가 AV 위치를 CV로 예측하는 horizon(Algorithm 1의 ỹ_H)은 3 s다. 논문은 planning horizon(Table I, 1.5 s)과 같은 기호 H만 쓰고 P-IDM 값을 따로 주지 않는다. 고정 v_ref=2, q_v=1, 100회: mixed 1.5 s 51/17/4/28 → 3 s 63/15/1/21(성공/충돌/offroad/timeout). 3 s cooperative 62/0/4/34, noncooperative 14/63/1/22. cooperative timeout 34회는 모두 양보하려 멈춘 TV가 AV 타원 경계 안쪽에 서서 생기는 교착이다 |
| D-22 | fallback 뒤에도 warm start를 유지한다(논문은 초기 추정값을 명시하지 않음). solve가 돌았으면 IPOPT 마지막 iterate, k=0 위반이면 직전 warm start를 한 칸 shift해 다음 주기에 쓴다. 이전 방식(cold start)은 `fb_warm_start=False` |
| D-27 | (D-26 수정, 2026-12-01) P-IDM H는 1.5 s다(Table I planning horizon과 같은 값). `pidm_horizon=1.5` |
| D-28 | (§9.3·D-16 수정, 2026-12-01) 충돌 제약에서 TV도 AV와 같은 원 3개(r=1.302 m)로 근사한다. 원 쌍 9개마다 \|c_AV − c_TV\| ≥ 2r(`coll_shape="discs"`). 근거: MPCC v_ref=2 mixed 100회(실시간) 성공 50→77%, IntMPC(ideal) 충돌 24→3. solve 시간은 약 1.6배. 타원은 `coll_shape="ellipse"`로 남긴다 |
| D-29 | (2026-12-01) ideal solver: `solver_deadline=1000`이라 IPOPT가 시간 제한 없이(max_iter 200) 푼다. 결과가 결정적이고 머신·병렬 부하와 무관하다. 논문의 ForcesPro는 3.0±1.35 ms(VI-G)라 0.1 s 제한에 걸리지 않는 상황을 가정한 것이다. 실시간 확인은 `--deadline 0.1` |
| D-30 | (2026-12-03) P-IDM 리더 판정: AV가 TV i 앞에 있는지를 현재 위치와 H초 뒤 CV 예측 위치(TV는 현재 위치와 비교) 모두로 확인한다. 논문 Def. 3은 종방향을 현재 위치로만 비교한다. 좌회전에서 AV가 TV 쪽(동쪽)으로 움직이면 예측 위치가 TV 뒤인데도 TV가 양보해 멈추던 문제를 막는다. AV가 TV 진행 방향으로만 움직이는 합류·highway에서는 Def. 3과 결과가 같다(기존 ideal solver 에피소드 비트 단위 재현 확인) |
| HW-01–HW-08 | (2026-12-01) multi-regime 합류 `scenario="highway"`(`intmpc/highway.py` 머리말). 도로는 학습·평가 모두 하나다: 가속차로 155 m(x 230–385, fast의 230 m의 2/3), TV 제거 x 575. 에피소드마다 흐름속도 v_tr ~ U(1, 19)를 뽑고, TV 간격 = v*=20의 IDM 평형간격 × U(0.89, 1.11), TV 초기속도 v_tr, v* ~ U(18, 22)로 혼잡도를 만든다(막힌 고속도로 = 같은 v*, 좁은 간격). AV는 x=240에서 v0 = max(v_tr, 5)로 진입해 가속차로 절반(x=307.5)까지 그 속도로 직진하고, 거기서 v_flow(앞 60 m TV 평균속도, EMA 2 s)로 경로를 한 번 고른다: < 6 → C(전환 367–382, MPCC N 15), < 14 → M(347–382, N 20), 그 외 F(312–382, N 30). 모든 경로는 차로 끝 3 m 전에 끝나고 그 전까지는 직선이다. 그때부터 정책 출력 g ∈ [0, 2]로 v_ref = g·max(v_flow, 2.5). 직진 구간은 행동이 쓰이지 않아 replay에 넣지 않는다. 성공은 x ≥ 400(전환 끝 + 18 m). timeout 60 s 유지(진입 하한 5 m/s일 때 막힘에서도 절반 지점 14 s, 전환 시작 21–37 s 도착; v0 = v_tr이면 1 m/s 막힘에서 절반까지만 68 s). 보상 속도항 v·3.5/max(v_tr, 3.5), 근접 거리 2r + max(0.7, 0.2v). 관측 21차원. P-IDM(Def. 3, Eq. 9)은 그대로다 |
| HW 점검 | v*=20 교통 점검(2026-12-01, 가속차로 230 m·TV 제거 x 650이던 이전 도로, 교통 모델은 지금과 같음). TV만: v_tr 1–19 각 50회에서 TV끼리 겹침 0회, 감속 최소 −1.07 m/s², 흐름속도가 v_tr 근처로 유지(1 m/s에서만 0.82로 소폭 하락). 기존 slow(v* 3–4)는 50회 중 9회 겹침(최소 중심 간격 4.7 m). MPCC AV(학습 모드, 충돌 제약 없음, g 0.57) 50회: TV끼리 겹침 0회, AV가 바로 앞에 끼어드는 순간 TV 감속이 −22 ~ −514 m/s²로 튐(IDM 감속 하한 없음, 설계서). TV 시간 단계의 0.02% 이하라 그대로 둔다 |
| LT-01–LT-08 | (2026-12-01) 비보호 좌회전(논문 VI-B2)을 `scenario="left_turn"`으로 추가했다. highway-env intersection-v0 도로를 90° 돌려 본선을 가로로 놓고, TV는 위 차로를 오른쪽→왼쪽으로, AV는 아래 차로에서 출발해 위쪽 도로로 좌회전한다. 진입로 219 m(본선 460 m)로 TV 생성 설정을 합류와 똑같이 쓰고, reference path는 교차로 안 x=−4까지 직진한 뒤 반경 6 m로 돌아 위 차로를 −72°로 가로지른다(Fig. 4b, `lt_turn_radius`; 2026-12-03에 4.5 m → 6 m, 4.5 m는 AV 최소 회전반경 5.31 m보다 작아 따라갈 수 없었음). highway-env 기본 좌회전 차선(R=13 m)은 교차로 입구부터 돌아 모퉁이를 질러간다. P-IDM·보상·SAC·MPCC는 합류와 같다. 세부 항목은 `intmpc/intersection.py` 머리말 |
| LT-09 | (2026-12-03) 좌회전 정지선: TV 차로 x=9(교차로 입구 2 m 안쪽, `lt_stopline_offset=-2`). 중심이 정지선을 넘은 TV는 AV를 리더로 두지 않고 통과한다. 정지선 전에서 AV를 인식한 TV는 정지선 한 차량 길이 뒤의 정지된 가상 앞차를 따라가, 중심이 정지선 2 m 전에 선다(IDM 이산 계산의 1–1.5 m 추가 접근을 흡수). 없으면 TV가 교차로 안으로 들어와 AV 횡단 지점 옆에 멈춰 교착된다 |
| LT-10 | (2026-12-03) 좌회전 협조도: 판정에 쓰는 c_i = setting 표본 + 1(`lt_c_offset`). c_i > 4면 자기 차로에 있는 AV(오프셋 4 m)도 인식한다. 화면 숫자와 색은 원래 값 |
| LT-11 | (2026-12-04) 좌회전 급정거: AV를 리더로 둔 TV는 IDM 감속과 −3 m/s² 중 강한 쪽을 쓴다(`lt_yield_brake`). IDM 값(a_max, b)만 키우면 정지선까지 가서 서는 것은 그대로라 효과가 없었다 |
| LT-12 | (2026-12-04) 좌회전 교통 설정 `left_turn_config()`: TV 간격 U(12, 15) m, 25대(30대 배치의 선두 5대 제외). 합류는 U(7, 10), 30대 유지. 이 설정(LT-09–LT-12, D-30, R 6 m)에서 MPCC 기준선 cooperative 50회 성공률 v_ref 1 98%, v_ref 2 66%(이전 설정은 모두 0%) |
| RB-01 | (2026-12-07) robustness 평가용 TV 운전 파라미터 분산 `tv_param_spread`(기본 0 = 학습 조건). > 0이면 TV마다 idm_T, idm_s0, idm_amax, idm_b, pidm_horizon, lt_yield_brake에 각각 U(1 − spread, 1 + spread) 배율을 독립으로 뽑는다(평가는 0.5 = ±50%). 협조도 c, 지수 4, 교통 상태(간격, 초기속도, v* = v0, 대수)는 그대로다. 배율은 새 난수 스트림 "drv"(SeedSequence 5번째 자식)에서 뽑아 기존 4개 스트림과 초기 교통이 같다(같은 seed끼리 짝 비교). spawn 이벤트에 "drv" 배율을 기록한다. spread 0에서 기존 report 에피소드 20개(합류·좌회전·highway, 충돌·offroad·timeout 포함)를 비트 단위로 재현했다. 논문은 IDM 파라미터 값을 주지 않고(식 9), robustness는 V-E3·Table IV에서 TV 모델(반응형 IDM, TV의 AV 예측 방식)만 바꿨다 |
| RB-02 | (2026-12-07, 평가 전 변경) 6개를 모두 ±50%로 바꾸면 TV끼리 겹친다(MPCC v_ref 2, mixed 20회: 합류 12/20, 좌회전 8/20, 최소 중심 간격 3.9 m; 학습 조건 1/20, 0/20). 중심 거리 IDM(D-04, s*에 차 길이 포함)은 맞닿을 때도 감속이 a_max·((L+s0)/L)² 정도로 유한해, a_max·s0가 작은 TV가 정지한 대기열 앞에서 서지 못한다(합류 seed 3: a_max 0.63배 TV가 −1 m/s²로 밀고 들어감). a_max·s0를 고정하면 4/20, 0/20. 그래서 `tv_param_vary` = (idm_T, idm_b, pidm_horizon, lt_yield_brake), a_max·s0는 학습값. 배율 6개는 항상 다 뽑고 고정 열만 1로 둔다. spread > 0이면 TV 중심 간격 < 차 길이가 되는 순간 결과 "tv_overlap"으로 끝내고 비교에서 뺀다. 세 방법(MPCC v_ref 2, RL-only, IntMPC)을 seed 0–149로 돌려 모두 tv_overlap이 아닌 seed 앞 100개를 짝 비교한다. spread 0에서 기존 에피소드 비트 단위 재현 확인 |
| RB-03 | (2026-12-07) robustness 2: TV = highway-env IDMVehicle(v1.12.1) 종방향 모델, `tv_model="he_idm"`(`Traffic._he_idm`, 상수는 highway_env에서 읽음: COMFORT_ACC_MAX 3, COMFORT_ACC_MIN −5, DISTANCE_WANTED 5 + 5 m, TIME_WANTED 1.5 s, DELTA 4, ACC_MAX 6). 리더 = 차로를 따라 같거나 앞에 있고 중심이 차로 중심 ±(차로폭/2 + 1 m) = ±3 m 안인 가장 가까운 차량(Road.neighbour_vehicles, on_lane margin 1), AV도 현재 위치로 포함. 간격 = 차로 방향 중심 거리, dv = 내 속도 − 리더 속도의 TV 방향 성분. 협조도 c_i·예측·latch(D-08)·정지선·급정거(LT-09, LT-11) 없음, MOBIL 차로 변경 없음(TV 차로 1개), 속도 ≥ 0(§7.3, highway-env는 후진 허용). 교통 초기 상태(속도, v* = v0)는 그대로, 합류 TV 간격만 1.35배 U(9.45, 13.5)(2026-12-08 사용자 결정, 아래). highway-env 객체와 무작위 200개 상황씩(합류·좌회전 좌표) 리더 선택·가속도가 정확히 같음. 평가: mixed, seed 0–99, 세 방법, 합류·좌회전. (처음엔 논문 Def. 1 반응형 IDM = pidm_horizon 0으로 했으나 사용자가 highway-env IDM을 뜻함) **합류 간격 (2026-12-08):** 학습 간격 U(7,10)에서는 정지 중심 간격 10 m > 초기 간격이라 모든 TV가 첫 1초에 서 버림(MPCC v_ref=2 게이트: 평균 TV 속도 t=1 s 0.36 vs P-IDM 2.44 m/s, 성공 19/20 = 95% vs 5/20 = 25%) → 혼잡도(교통 속도)를 맞추도록 간격 배율 a 탐색. 기준 = AV 없는 교통만 시뮬레이션, mixed, seed 0–19, 전체 TV 평균 속도의 t ∈ [5, 40] s 평균: P-IDM U(7,10) 1.45 m/s, he_idm a = 1.0/1.2/1.3/1.35/1.4 → 0.81/1.11/1.36/1.48/1.60 → a = 1.35 (같은 "pos" 난수의 배율, seed 0–149 배치 재추첨 0). MPCC v_ref=2 확인(seed 0–19): TV 겹침 0/20, 평균 TV 속도 t = 5/10/20/40 s 1.13/1.19/1.35/1.21 (P-IDM 1.39/1.20/1.30/1.36), 성공 12/20 = 60% (같은 속도에서 he_idm 원하는 간격 10 + 1.5v > P-IDM 6.5 + 1.6v라 끼어들 틈이 더 큼: 모델 자체 특성). 좌회전(U(12,15))은 속도 차이 작아(2.12 vs 2.62 m/s) 그대로. TV 겹침 검사(RB-02)를 he_idm에도 적용. 출력 results/idm_merge_on, idm_merge_rl, idm_lt_on, idm_lt_rl. |
| RB-04 | (2026-12-08) 충돌 책임 분석(공칭 P-IDM, report_merge_on/rl, report_lt_on/rl, 세 협조도, RL-only·IntMPC 충돌 34건 전부 재현, 저장 결과와 정확히 같음). 논문에는 책임 정의 없음(충돌 = AV·TV 영역 겹침, §IV-B1 식 (3), §V-D). 정의(사용자: "TV가 와서 부딪힘" = 비책임): 반사실 검사, 충돌 τ초 전 한 차량을 그 위치에 고정하고 다른 차량만 실제 궤적 → TV만 움직여도 충돌 = TV(비책임), AV만 움직여도 충돌 = AV(책임), 둘 다 움직여야 충돌 = 쌍방. 기본 τ = 1 s, 0.5/2 s 민감도. 접촉면(겹침 중심의 차체 좌표)과 마지막 서브스텝 변위도 기록. 결과 results/fault_nominal.csv. 쌍방은 책임으로 집계(2026-12-08 사용자 결정). MPCC 충돌 31건도 같은 방법(전부 정확히 재현). **게이트(사용자가 TV 모델링 결과를 보며 미리 정해둔 기준):** 협조도별로 IntMPC 책임 충돌 < baseline, 같으면 IntMPC 성공률 ≥ baseline. τ = 1 s 판정: 12칸 중 11칸 통과, 합류 cooperative vs RL-only만 실패(0 = 0, 96 < 100). τ = 0.5 s 같음, τ = 2 s 9/12. **접촉 허용 오차 10 cm (2026-12-08 사용자 결정):** 기록 궤적이 첫 접촉에서 끝나 엄격한 겹침 검사는 거의 멈춘 차량을 몇 cm만 되돌려도 접촉이 사라져 쌍방으로 기울어짐(예: RL-only 비협조 seed 99, TV 마지막 1 s 이동 5 cm) → 반사실 접촉 = 두 차체 거리 ≤ 10 cm. 변화: RL-only 합류 책임 0/3/5 → 0/1/2(5건 TV 원인: TV 바로 옆 끼어든 뒤 TV가 옆구리로 다가옴), MPCC 좌회전 비협조 4 → 3. IntMPC·게이트 판정(11/12) 불변. 판정표 results/gate_fault.md. **(2026-12-09)** 전체 충돌 횟수 기준으로 바꿨다가 같은 날 사용자가 철회, 위 책임 충돌 게이트(11/12) 유지. 보고서에서 RL-only는 RL로 표기(MPC를 안 쓴다는 오해 방지; 코드 내부 키 "RL-only"는 유지). |
| AEB-01 | (2026-12-09 사용자 요청, 평가 변형) 합류 TV 급정거 `tv_aeb`(기본 False = 논문 P-IDM, 학습 조건; 논문 §IV-D Def. 3·식 (9)에는 없음). P-IDM 가속도 계산 뒤, (1) AV 속도 < 0.1 m/s, (2) AV 차체 사각형 일부가 TV 차로 중심 ±1 m(TV 통과 폭) 안, (3) TV 앞범퍼가 그 부분까지 v²/(2·6) + v·0.1 + 0.1 m 이내(또는 나란히)인 TV만 a = min(a, −6 m/s²); 조건이 풀리면 P-IDM 그대로(리더 선택·c_i·latch 불변). 근거: 합류 TV-caused 충돌 중 IntMPC 15건·MPCC 8건은 모두 AV 속도 0, RL-only 6건·책임 충돌은 AV 속도 ≥ 1.33 m/s (results/fault_nominal.csv). 작동 시 에피소드 기록 "aeb" = {TV id: [처음 시각, 작동 주기 수]}. 플래그 끄면 기존 에피소드 비트 단위 재현(seed 0, 77). **결과 (IntMPC, 비협조, seed 0–99, results/aeb_merge_on_noncoop):** 작동 9개 seed = 기존 TV-caused 충돌 9개 seed와 정확히 일치, 9개 모두 timeout(60 s), 나머지 91개는 결과·종료 시각·AV 최종 상태가 기존과 정확히 같음. 성공/충돌/offroad/timeout 50/9/16/25 → 50/0/16/34 %. **전체 (2026-12-09, results/aeb_merge_on, aeb_merge_rl; 세 방법 × 세 협조도 × seed 0–99):** 작동 seed는 모두 기존 TV-caused 충돌 seed이고, 작동하지 않은 에피소드는 전부 기존과 정확히 같음. IntMPC TV-caused 15/15 → timeout: 협조 96/0/3/1(불변), 혼합 70/6/9/15 → 70/0/9/21, 비협조 50/9/16/25 → 50/0/16/34. MPCC TV-caused 8건 중 7건 → timeout: 협조 39/1/6/54 → 39/0/6/55, 혼합 23/0/4/73(불변), 비협조 6/8/0/86 → 6/2/0/92(남은 2건 = seed 84 AV 책임, seed 32 TV-caused지만 AV가 접촉 직전 주기까지 움직여 조건 (1) 불충족). RL 300개 작동 0, 전부 불변(100/0/0/0, 97/3/0/0, 95/5/0/0). 전체 충돌 기준 판정: 합류 vs RL 협조만 실패(0 = 0, 96 < 100), 나머지 통과 → 좌회전 포함 11/12 (책임 충돌 게이트와 같음). **Multi-regime (2026-12-09 사용자 요청, results/aeb_hw_intmpc; mixed, v_tr 2·5 m/s, seed 0–49, timeout 90 s, 같은 가중치 hash 144bac181e9c):** HighwayTraffic도 TV가 y = lane_y에서 +x로 달려 같은 규칙 적용(assert를 merge·highway로 확장, reset에서 로그 초기화). 작동 seed = 기존 정지 AV 충돌 seed(2 m/s: 2, 8, 14; 5 m/s: 13), 모두 timeout. 나머지 96개 기존과 정확히 같음. 2 m/s 44/4/1/1 → 44/1/1/4 (남은 충돌 seed 36: AV 2.38 m/s로 앞 TV에 접근, 조건 (1) 불충족), 5 m/s 49/1/0/0 → 49/0/0/1. 성공률·TTG 불변. 10·15·19 m/s(results/aeb_hw_intmpc_fast): 작동 0, 150개 모두 기존과 정확히 같음 → 250개 전체 성공 96.8% 불변, 충돌 5 → 1. **보고서 반영 (2026-12-10 사용자 요청, PPT와 같은 방향):** 표 1·4 = AEB 결과, 게이트 = 전체 충돌 기준(협조도별 IntMPC 충돌 < baseline, 같으면 성공률 ≥ baseline; 11/12), 책임 충돌 행·정의 삭제(RB-04 분석은 기록으로만 유지). 그림 2·3 = IntMPC 성공/실패(합류 mixed seed 77 / 15, 좌회전 mixed seed 80 / 12; scripts/plot_snapshots.py, reports/fig_merge_cases·fig_lt_cases). reproduce.py: 합류·multi-regime 평가에 tv_aeb, 책임 분석 단계 제외. 좌회전·robustness(he_idm)는 AEB 없음(he_idm은 _aeb 전에 반환). |
| G2-01 | (2026-12-10) G2 점검(최종 코드, 합류 mixed, 학습 교통 = AEB 없음, 100회, `results/g2_sweep_merge`; v_ref=2는 `results/report_merge_on`): 성공/충돌/이탈/시간초과 % = v_ref 1: 61/6/1/32, 2: 23/0/4/73, 3: 18/12/2/68, 4: 11/27/0/62, 5: 6/28/0/66. 충돌은 2→5에서 증가하지만 시간 초과는 1에서 가장 적어 G2는 일부만 충족. baseline은 논문(§VI-G Table IV)의 v_ref=2 유지. multi-regime 확장 전후(e046029 → e7ff787, IntMPC-multi) 합류 8회(seed 0–3, ours·MPCC v_ref 2) 비트 단위 동일 확인. 같은 날 사용자 결정: design review와 레포트에서 G2를 빼고 gate를 G1(구현 점검)–G2(새 시나리오 해결 가능, 기존 G3)–G3(짧은 학습, 기존 G4)로 다시 번호를 매김 |

따로 묻지 않고 정한 세부 사항(이견이 있으면 바꿈):
- 성공 조건 1: AV 중심 x ≥ 가속차로 끝 + 15(D-19 기준 285).
- TV 제거 조건: 중심 x ≥ 460.
- 학습 seed: K=1, K=2 모두 1000(평가 seed 0–99와 분리). worker RNG는 `SeedSequence(1000).spawn(7)`.
- 평가 CRN: seed별 SeedSequence에서 용도별 stream(초기 위치, 속도, q_i, respawn)을 나누고, q_i는 차량 생성 순서대로 할당한다.
- SAC는 SB3를 쓰지 않고 직접 구현한다. SB3는 learning_starts 전에 uniform-random 행동을 쓰고, buffer에 [−1,1] 행동을 저장하며, K-hold를 처리할 수 없어서 설계서 §5.3·§6과 맞지 않는다.

## 2. 구조

시뮬레이터는 numpy로 직접 만든다. highway-env는 merge-v0 lane 형상 추출과 렌더링(상태를 highway-env 차량에 복사해 GIF 생성)에만 쓴다.
- 속도: TV 50대 merge-v0에서 step 1회(0.1 s)에 94 ms가 든다(실측, MPCC 예상 10–30 ms보다 큼). 정책당 20M step이면 시뮬레이션만 약 75시간(7 worker 기준)이다.
- 그 시간의 대부분은 IDM act(차로 기반 neighbour 탐색), 모든 차량 쌍 충돌 검사, 관측 계산에서 나온다. 이 셋은 설계서 때문에 어차피 교체해야 하는 부분이다(P-IDM 0.1 s 1회·x 순서 leader·하한 clip 없음, AV-TV SAT만, 14차원 관측).
- Vehicle.step도 l_r=LENGTH/2=2.5 m와 속도 clip ±40 m/s가 고정이라 설계서(1.4 m, 0–6 m/s)와 다르다.

```
IntMPC/
  intmpc/
    config.py      상수, run 설정 저장 및 hash
    geometry.py    lane 추출, reference path, λ 투영, 도로 경계 테이블, 주행 가능 영역
    intersection.py  비보호 좌회전: 교차로 도로, 주행 가능 영역, 경로, 반대 방향 TV(LT-01–LT-08)
    highway.py     multi-regime 합류: 혼잡도 샘플링 TV, 경로 라이브러리와 선택 규칙, 상대 v_ref, 관측(HW-01–HW-08)
    vehicle.py     kinematic bicycle(numpy/CasADi 공용 식), SAT, 3원 거리
    traffic.py     TV 배열 상태, P-IDM, spawn/respawn, c_i
    mpcc.py        CasADi+IPOPT, warm start, deadline, 해 검증, fallback
    env.py         reset(seed, setting) / step(v_ref), 관측, 보상, 종료, 로그
    sac.py         actor, twin critic, update (PyTorch)
    runinfo.py     버전, 코드 hash (재현성 기록)
  scripts/         train.py, evaluate.py, render_episode.py (intmpc-train 브랜치에는 bench_mpcc.py 없음)
  tests/           test_core.py, test_left_turn.py
  cache/           D-11 경계 테이블 캐시 (형상이 바뀌면 자동 재생성)
```

## 3. 단계

각 단계는 테스트나 그림으로 확인한 뒤 다음 단계로 넘어간다.

1. **세팅**: casadi, torch(CPU), pytest를 추가하고 버전을 고정한다(§15-1·2). NOTES.md를 갱신한다.
2. **geometry**: D-01 경로, λ 투영(처음은 전역 투영, 이후 ±5 m 창), e^c/e^l, D-02 경계 테이블, 주행 가능 영역을 만든다. 확인: 경로·경계 그림, 투영 연속성 테스트.
3. **vehicle**: bicycle 모델 0.05초×2 Euler, 입력·속도·a_y 제한, SAT, 3원 d_min을 만든다. 확인: SAT 단위 테스트(접촉도 충돌로 판정), numpy 식과 CasADi 식 일치 테스트.
4. **traffic**: P-IDM(부등호 정정, \|ỹ_H\|<c_i, 동률 규칙, D-04/05/08), 초기 배치(재샘플링 포함), respawn(D-06)을 만든다. 확인:
   - AV를 ramp에 세워 둔 채 60초 시뮬레이션을 돌려 TV 50대 유지, Δx>0, TV끼리 겹침 없음을 본다.
   - AV 예측점을 lane 1에 두었을 때 c_i가 큰 TV만 양보하는지 테스트한다.
5. **mpcc**: 설계서 §9 그대로 구현한다(N=15, terminal 항, 25 m 필터, 충돌 제약 on/off). IPOPT max_wall_time=0.1, 이전 해를 shift한 warm start, §10 검증 기준, fallback(D-10)을 넣는다. 확인: `bench_mpcc.py`로 고정 v_ref(1–5 m/s) dense episode를 돌려 solve 시간 분포, feasible 비율, fallback 사유를 집계한다(§15-2).
   - **게이트:** 0.1초 안에 feasible한 비율이 낮으면 진행을 멈추고 대안(acados 등)을 상의한다.
6. **env**: §4 주기 흐름, 보상(§11, D-07), 종료(D-03 우선순위), §13 로그 필드를 구현한다. K-hold는 수집기에서 처리한다. 확인: outcome 배타성·보상 합산 테스트, 고정 v_ref episode GIF.
7. **sac + 수집기**: §6 그대로 구현한다.
   - 7 worker를 동기 subprocess로 돌리고, vec step 1회(7 transition)마다 gradient update를 7회 한다.
   - replay에 2048개가 쌓이면 학습을 시작하고, warm-up은 없다.
   - terminal mask는 timeout도 포함하고, replay 행동은 v_ref다.
   - K=2는 2 step마다 정책을 조회하고, 사이 step에는 직전 v_ref를 저장한다.
   - 확인: 로컬 CPU smoke run(약 2만 transition)에서 loss가 유한하고, α가 맞는 방향으로 움직이고, checkpoint에서 재개되는지 본다.
8. **evaluate**: 6조건 × seed 0–99를 결정적 행동, K=1, 충돌 제약 on으로 돌린다. 결과표에는 success/collision/offroad/timeout %, 성공 time-to-goal 평균±표준편차, 성공 수를 싣는다. episode 로그는 §13을 따른다.
9. **본 학습**: 로컬에는 GPU가 없으므로 실행 스크립트와 config까지 준비하고, 학습은 GPU 머신에서 돌린다.

## 3.1 진행 상황 (2026-11-17)

- **1–8단계:** 구현을 마쳤다. 단위 테스트 15개가 통과하고, smoke 학습(7 worker), checkpoint 재개, 평가 파이프라인을 확인했다.
- **9단계(본 학습):** GPU 머신에서 할 차례다. 실행 방법은 NOTES.md에 있다.
- **2026-11-18 인계 준비:** P-IDM H를 3 s로 정했다(D-26). 현재 코드로 smoke 학습(K=2, 3 worker), 재개, 평가를 다시 확인했다. worker들이 도로 경계 cache를 동시에 만들 때 덜 쓰인 파일을 읽지 않도록 원자적으로 쓰게 했다.
- **2026-12-01 (intmpc-train 브랜치):** D-27–D-29를 기본값으로 바꾸고 비보호 좌회전(LT-01–LT-08)을 추가했다. `train.py`가 학습 에피소드를 transition 200·400·…·1k·2k·…·10k·20k·…·100k·200k·…·1M·2M·… 시점마다 GIF로 저장한다(20M이면 51개). 테스트 18개 통과. 실행 방법은 README.md.
- **MPCC 경로 표현:** `path_mode=bspline`을 기본값으로 쓴다. 원별 경로 재평가를 접선 근사로 바꿔 interpolant 호출 수를 줄였다. 지역 polynomial 방식(`poly`)도 남겨 뒀지만 평가 모드에서 더 느렸다.
- **이 PC에서 잰 값**(물리 4코어/논리 8코어):
  - numpy 시뮬레이터 step 약 1 ms (highway-env 94 ms).
  - MPCC 학습 모드: 중간값 18 ms(1 프로세스), 29 ms(7 프로세스), 실패 0.2%.
  - MPCC 평가 모드: 중간값 22 ms(1 프로세스), 54 ms(7 프로세스), 7 프로세스에서 deadline 실패 7.5%.
  - SAC update(CPU, batch 2048): 약 36 ms. 그래서 로컬 학습은 약 25 transition/s로 실용적이지 않다.
- **발견 사항:**
  - **가속차로 끝 정지:** 중심 x≈307에서 멈춘 AV는 더 이상 합류할 수 없다. 최소 회전반경이 약 5.3 m라 4 m 횡이동에 앞쪽 공간이 8–9 m 필요하기 때문이다. 정책이 충분히 앞에서 기다리는 법을 배워야 한다.
  - **결과 비결정성:** 0.1 s wall-clock deadline 때문에 같은 seed라도 timeout 발생 시점에 따라 결과가 달라진다.
  - **남는 평가 충돌:** P-IDM과 CV 예측의 차이로 k=0 제약을 어긴 뒤 fallback 중에 난다(예: 정지한 AV를 뒤 TV가 추돌).

## 4. 위험

- **계산량:** 정책당 20M gradient update(batch 2048)와 20M MPCC solve가 필요하다. 실측으로 vec step당 env 약 30 ms(7 프로세스), update 7회 약 20 ms(GPU 가정)로 잡으면 약 140 transition/s, 정책당 약 40시간이다. GPU 머신에서 `bench_mpcc.py`와 smoke run으로 다시 잰다.
- **Solver deadline:** 0.1초 wall-clock 제한 때문에 머신과 병렬 부하에 따라 결과가 달라진다. 학습 머신에서 worker 7개와 learner가 물리 코어를 나눠 쓰는지 확인하고, timeout으로 인한 fallback 비율을 로그로 남긴다.
- **경로 곡률:** Cubic Hermite는 C1이라 전환 구간 양 끝에서 곡률이 불연속이다(최대 \|κ\|≈0.017). 비용 항이 contour/lag뿐이라 문제없을 것으로 보지만 MPCC bench에서 확인한다.
- **설계서와의 차이:** D-03으로 outcome이 4개가 되어 설계서 §3.2(세 outcome 합 100%)와 달라진다. D-11, D-14–D-16은 설계서 값을 직접 바꾼다. 설계서에 D-01–D-16을 반영해야 한다.
