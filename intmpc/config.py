"""All parameters of the design doc (U-01..U-21) and PLAN.md (D-01..D-13).

Section numbers (§) refer to the design doc. Every value used by the simulator, MPCC and SAC
lives here so that one JSON dump (`to_dict`) + hash describes a run.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field

R_DISC = math.sqrt(61) / 6          # §9.3, covers one third of the 5 m x 2 m rectangle


@dataclass(frozen=True)
class EnvConfig:
    # time (§4, §8)
    dt: float = 0.1                   # control cycle [s]
    n_sub: int = 2                    # Forward Euler sub-steps per cycle (0.05 s each)
    timeout: float = 60.0             # §12.2 [s]
    # AV kinematic bicycle (§8)
    lf: float = 1.4
    lr: float = 1.4
    ua_min: float = -6.0
    ua_max: float = 1.5
    ud_max: float = 0.5
    ay_max: float = 3.0
    v_lim: float = 6.0
    av_v0: float = 3.5                # §12.1
    av_start_frac: float = 1 / 3      # D-15: start at 1/3 of the acceleration lane (design: 50 m upstream)
    # vehicles (§9.3, §11.2)
    veh_length: float = 5.0
    veh_width: float = 2.0
    disc_offsets: tuple = (-5 / 3, 0.0, 5 / 3)
    r_disc: float = R_DISC
    # road (merge-v0, D-01..D-03, D-11)
    main_y: float = 4.0               # target main-lane centre (lane 1)
    lane_width: float = 4.0
    merge_start: float = 230.0        # parallel merge section x in [230, 230 + merge_len]
    merge_len: float = 40.0           # D-19: acceleration lane length (merge-v0: 80)
    road_end: float = 460.0           # TVs are removed when their centre reaches it
    ref_bridge: tuple = (252.0, 267.0)  # D-01/D-23: ramp -> main-lane Hermite bridge (candidate A)
    ref_ds: float = 2.0               # §9.1 waypoint spacing [m]
    lam_grid: float = 0.25            # arc-length grid of the CasADi path tables [m]
    proj_window: float = 5.0          # §9.1 re-projection window [m]
    goal_margin: float = 15.0         # §12.2: success needs x >= merge_end + 15
    goal_heading_deg: float = 5.0
    # scenario (paper VI-B): "merge" (VI-B1, geometry.Road) | "left_turn" (VI-B2, intersection.py, LT-01..LT-08)
    scenario: str = "merge"
    lt_access_length: float = 219.0   # LT-02: intersection-v0 access road (stock 100) -> main road 2 (219 + 11) = 460 = road_end
    lt_av_start: float = 13.0         # LT-05: AV starts 13 m before the junction entry (x = -24)
    lt_yield_brake: float = 3.0       # LT-11: a TV that recognises the AV brakes at least this hard [m/s^2] (0 = IDM only)
    lt_c_offset: float = 1.0          # LT-10: TV cooperation c_i ~ U(setting) + 1 in the left turn (mixed U(1, 5))
    lt_tv_stopline: bool = True       # LT-09: TVs yield only before a stop line and then stop before it; past it they pass
    lt_stopline_offset: float = -2.0  # LT-09: stop line offset from the junction entry, + = before it (x = 11 - 2 = 9)
    lt_turn_radius: float = 6.0      # LT-08: left-turn arc radius [m]: straight to x = 2 - R, arc into the exit lane (Fig. 4b)
    # multi-regime merge "highway" (intmpc/highway.py, HW-01..HW-08); road and limits via highway_config()
    hw_vtr: tuple = (1.0, 19.0)       # HW-02: traffic flow speed v_tr ~ U per episode; gaps = IDM equilibrium spacing
    hw_vstar: tuple = (18.0, 22.0)    # HW-02: TV desired speed v* (road design speed 20 m/s)
    hw_gap_spread: float = 0.11       # HW-02: centre gaps ~ s_e(v_tr) x U(1 - spread, 1 + spread)
    hw_av_x: float = 240.0            # HW-03: AV start x (acceleration lane x 230..385)
    hw_v0_min: float = 5.0            # HW-03: AV entry speed v0 = max(v_tr, 5): ramp and empty lane are not jammed
    hw_decide_frac: float = 0.5       # HW-04: constant entry speed until the AV passes this fraction of the
                                      #        acceleration lane (x = 307.5); then the path is chosen once and v_ref applies
    hw_paths: tuple = ((367.0, 382.0, 15), (347.0, 382.0, 20), (312.0, 382.0, 30))  # HW-05: C, M, F bridge xs, xe, MPCC N (all end 3 m before the lane end)
    hw_path_vflow: tuple = (6.0, 14.0)  # HW-05: v_flow < 6 -> C, < 14 -> M, else F
    hw_flow_window: float = 60.0      # HW-06: v_flow = mean speed of TVs with x in (x_AV, x_AV + 60] (EMA, hw_flow_tau)
    hw_flow_tau: float = 2.0
    hw_vbase_min: float = 2.5         # HW-06: v_ref = g * max(v_flow, 2.5), g in [0, hw_g_max]
    hw_g_max: float = 2.0
    hw_goal_after: float = 18.0       # HW-07: success needs x >= bridge end + 18 (merge: 285 = 267 + 18)
    # traffic (§7, §12.1, D-04..D-08)
    n_tv: int = 30                    # D-18 (design doc: 50)
    tv_first_x: float = 50.0          # D-21 (design doc: 10)
    tv_gap: tuple = (7.0, 10.0)       # centre-to-centre [m]
    tv_speed: tuple = (3.0, 4.0)      # v0 = v* (D-06)
    idm_s0: float = 2.0
    idm_T: float = 1.6
    idm_amax: float = 0.73
    idm_b: float = 1.67
    pidm_horizon: float = 1.5         # D-26: TV-side CV prediction horizon of the AV [s] (paper: H, not given separately; = MPCC 1.5 s; was 3.0)
    coop: dict = field(default_factory=lambda: {
        "cooperative": (2.0, 4.0), "mixed": (0.0, 4.0), "noncooperative": (0.0, 2.0)})
    tv_param_spread: float = 0.0      # RB-01 robustness evaluation: each TV's tv_param_vary parameters = nominal x
                                      # U(1 - spread, 1 + spread), drawn per TV from the separate stream "drv" (other
                                      # streams unchanged); 0 = every TV nominal (training). RB-02: with spread > 0 an
                                      # episode ends with outcome "tv_overlap" once two TVs overlap (centre gap < veh_length)
    tv_param_vary: tuple = ("idm_T", "idm_b", "pidm_horizon", "lt_yield_brake")   # RB-02: idm_s0, idm_amax stay
                                      # nominal (with D-04 centre distances they bound a TV's stopping ability)
    tv_model: str = "pidm"            # RB-03: "pidm" = paper P-IDM (Def. 3, training); "he_idm" = highway-env IDMVehicle
                                      # longitudinal model (traffic.Traffic._he_idm), robustness evaluation only
    tv_aeb: bool = False              # AEB-01 evaluation variant, merge and highway; False = paper P-IDM (training): a TV brakes
                                      # at tv_aeb_decel while the stopped AV's body lies in its lane path within its stopping
                                      # distance (traffic.Traffic._aeb); otherwise P-IDM unchanged
    tv_aeb_decel: float = 6.0         # AEB-01 [m/s^2] (= AV braking limit -ua_min)
    tv_aeb_av_vmax: float = 0.1       # AEB-01 [m/s] AV counts as stopped below this speed
    tv_aeb_margin: float = 0.1        # AEB-01 [m] longitudinal margin on the TV stopping distance
    # MPCC (§9, §10)
    horizon_n: int = 15
    q_c: float = 0.1
    q_l: float = 0.2
    q_v: float = 1.0
    q_a: float = 0.1
    q_d: float = 0.1
    ell_delta: float = 0.07           # D-16: alpha = a + r + delta, beta = b + r + delta (safe min 0.068)
    ell_alpha_ovr: float = 0.0        # experiment: > 0 sets alpha directly (instead of a + r + delta)
    ell_beta_ovr: float = 0.0         # experiment: > 0 sets beta directly
    coll_shape: str = "discs"         # "discs": TV as the AV's 3 discs, |c_av - c_tv| >= 2 r; "ellipse": paper IV-C / D-16 (was default)
    coll_margin: float = 0.0          # D-25: NLP ellipse bound 1 + coll_margin at stages k >= 2 (k=0 check / verification: 1 + tol)
    obs_radius: float = 25.0          # candidate TVs within this distance at solve start
    max_obstacles: int = 12           # nearest ones if more are within obs_radius
    solver_deadline: float = 1000.0   # wall clock [s]; 1000 = "ideal solver" (no truncation, deterministic); real time: 0.1
    tol_road: float = 1e-3
    tol_dyn: float = 1e-4             # D-12: absolute, SI units
    tol_coll: float = 1e-4
    ipopt_max_iter: int = 200
    soft_coll: bool = False           # experiment (eval only): slack on collision constraints, no k0 check (paper: hard, Eq. 8e)
    soft_road: bool = False           # experiment (eval only): slack on road constraints, no k0 check
    slack_l1: float = 1e3             # slack cost  l1 * sum(s) + l2 * sum(s^2)
    slack_l2: float = 1e4
    fb_warm_start: bool = True       # D-22: keep a warm start after a fallback (False: cold start)
    path_mode: str = "bspline"        # "bspline": global table (exact), "poly": local quintic fit
    poly_window: tuple = (-3.0, 13.0)  # fit window around lam_0 [m]
    poly_degree: int = 5
    road_margin: float = 0.03         # extra erosion of the D-11 tables (tangent/poly approximations)
    # fallback (§10, D-10, D-17)
    fb_mode: str = "straight"         # D-17 "straight": steering 0 (keep heading); "lane": D-10 pure pursuit
    fb_accel: float = -6.0
    fb_policy: str = "brake"          # D-24 "brake": [fb_accel, steer]; "prev_plan": tail of the last verified plan, then brake
    fb_wheelbase: float = 2.8
    fb_ld_min: float = 5.0
    fb_ld_time: float = 1.0
    # reward (§11, D-03, D-07)
    r_infeasible: float = -1.0
    r_collision: float = -300.0
    r_near: float = -1.5
    r_offroad: float = -300.0
    near_margin: float = 0.7
    vref_max: float = 5.0             # §5.3

    @property
    def dt_sub(self) -> float:
        return self.dt / self.n_sub

    @property
    def max_steps(self) -> int:
        return int(round(self.timeout / self.dt))

    @property
    def d_near(self) -> float:
        return 2 * self.r_disc + self.near_margin

    @property
    def ell_a(self) -> float:
        return self.veh_length / math.sqrt(2)

    @property
    def ell_b(self) -> float:
        return self.veh_width / math.sqrt(2)

    @property
    def ell_alpha(self) -> float:     # enlarged semi-axes used by the collision constraint (§9.3, D-16)
        return self.ell_alpha_ovr or self.ell_a + self.r_disc + self.ell_delta

    @property
    def ell_beta(self) -> float:
        return self.ell_beta_ovr or self.ell_b + self.r_disc + self.ell_delta

    @property
    def merge_end(self) -> float:
        return self.merge_start + self.merge_len

    @property
    def av_start_x(self) -> float:
        return self.merge_start + self.av_start_frac * self.merge_len

    @property
    def x_goal(self) -> float:
        return self.merge_end + self.goal_margin


@dataclass(frozen=True)
class SACConfig:
    # §6
    hidden: int = 256
    batch_size: int = 2048
    replay_size: int = 1_000_000
    gamma: float = 0.99
    lr: float = 3e-4
    tau: float = 5e-3
    init_alpha: float = 1.0
    target_entropy: float = -1.0
    log_std_min: float = -20.0
    log_std_max: float = 2.0
    learning_starts: int = 2048
    total_transitions: int = 20_000_000
    n_workers: int = 7
    train_seed: int = 1000
    # D-14: fixed affine input scaling (obs - offset) / scale inside actor and critic (no statistics).
    # order: [x, y, psi, v, dxL, dyL, dpsiL, vL, dxF, dyF, dpsiF, vF, mL, mF]
    obs_offset: tuple = (270.0, 8.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    obs_scale: tuple = (50.0, 4.0, 1, 5.0, 20.0, 4.0, 1, 5.0, 20.0, 4.0, 1, 5.0, 1, 1)


# D-14 scaling for scenario "left_turn" (LT-08): AV x in [-24, 4], y in [-26, 2], psi in [-pi/2, 0]; TV positions in
# the AV frame reach ~+-20 m laterally once the AV has turned; relative TV heading in [pi, 3 pi / 2] (absent TV: 0).
LT_OBS_OFFSET = (-10.0, -10.0, -math.pi / 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
LT_OBS_SCALE = (15.0, 15.0, 1, 5.0, 20.0, 10.0, math.pi, 5.0, 20.0, 10.0, math.pi, 5.0, 1, 1)


# D-14 scaling for scenario "highway" (HW-08), 21 inputs: [t_bridge_end, t_lane_end, y - 4, psi, v / v_base,
# path one-hot (none, C, M, F), leader (dt, dy, dpsi, dv / v_base), follower (same), mL, mF, v_base / 20, headway]
HW_OBS_OFFSET = (0, 0, 2.0, 0, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
HW_OBS_SCALE = (20.0, 20.0, 2.0, 1, 1, 1, 1, 1, 1, 5.0, 4.0, 1, 1, 5.0, 4.0, 1, 1, 1, 1, 1, 5.0)


def highway_config(**over) -> EnvConfig:
    """HW-01: one road for every traffic state: acceleration lane 155 m (x 230..385, 2/3 of the fast regime's 230 m),
    TVs removed at x = 575 (lane end + 190), AV speed limit 24 m/s, obstacle radius 40 m."""
    cfg = EnvConfig(scenario="highway", merge_len=155.0, road_end=575.0, v_lim=24.0, obs_radius=40.0)
    return dataclasses.replace(cfg, **over)


def left_turn_config(**over) -> EnvConfig:
    """LT-12 (2026-12-04): left-turn training / evaluation traffic: TV centre gaps U(12, 15) m and 25 TVs (= the
    30-TV layout without its 5 lead TVs, which are past the junction on the AV side). The merge keeps U(7, 10), 30."""
    cfg = EnvConfig(scenario="left_turn", tv_gap=(12.0, 15.0), n_tv=25)
    return dataclasses.replace(cfg, **over)


def env_config_for(scenario: str, **over) -> EnvConfig:
    if scenario == "highway":
        return highway_config(**over)
    if scenario == "left_turn":
        return left_turn_config(**over)
    return dataclasses.replace(EnvConfig(scenario=scenario), **over)


def sac_config_for(scenario: str, **over) -> SACConfig:
    """SACConfig with the scenario's D-14 observation scaling, then `over` replacements."""
    cfg = SACConfig()
    if scenario == "left_turn":
        cfg = dataclasses.replace(cfg, obs_offset=LT_OBS_OFFSET, obs_scale=LT_OBS_SCALE)
    elif scenario == "highway":
        cfg = dataclasses.replace(cfg, obs_offset=HW_OBS_OFFSET, obs_scale=HW_OBS_SCALE)
    return dataclasses.replace(cfg, **over)


def to_dict(cfg) -> dict:
    d = dataclasses.asdict(cfg)
    return json.loads(json.dumps(d))          # tuples -> lists, keys -> str


def config_hash(*cfgs) -> str:
    blob = json.dumps([to_dict(c) for c in cfgs], sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:12]
