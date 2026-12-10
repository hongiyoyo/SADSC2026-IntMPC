"""Multi-regime merge, scenario "highway" (HW-01..HW-08): one road for every traffic state, random congestion and
cooperation, reference path chosen once by a rule after a short look, v_ref relative to the observed flow speed.
Everything not listed here is the merge scenario (vehicle, MPCC, P-IDM, fallback, SAC, collision handling).

HW-01 road: one road in training and evaluation: merge-v0 layout with a 155 m acceleration lane (x 230..385, 2/3 of
      the fast regime's 230 m), TVs removed at x = 575; config.highway_config() also sets v_lim 24 m/s and obstacle
      radius 40 m.
HW-02 traffic: per episode a flow speed v_tr ~ U(hw_vtr) = U(1, 19) m/s. TV desired speeds v* ~ U(18, 22) (road
      design speed 20 m/s). Centre gaps s_e(v_tr) x U(0.89, 1.11), s_e = IDM equilibrium spacing for v* = 20
      (1 m/s -> 8.6 m, 3.5 -> 12.6, 10 -> 23.8, 15 -> 37.5, 19 -> 86.8); initial speed v_tr; road filled from x = 50;
      respawn behind the last TV with the same law. Congestion is the gap: a dense road is slow although every TV
      wants ~20 m/s. Cooperation c_i ~ U(setting) as in the merge scenario.
HW-03 AV: starts on the acceleration-lane centre at x = 240, heading 0, speed v0 = max(v_tr, 5) (the ramp and the
      empty lane are not jammed; with v0 = v_tr a 1 m/s jam needs 68 s just to reach the lane half). Timeout stays
      60 s: in jams the AV reaches the lane half at 14 s and the bridge start at 21-37 s (MPCC, g 1-2).
HW-04 observe, then choose: the AV drives P0 (acceleration-lane centreline) at its entry speed (v_ref = v0) until it
      passes hw_decide_frac = 1/2 of the acceleration lane (x = 307.5). There the path is chosen once by HW-05 and
      kept to the end of the episode (paper III: the path comes from a planner), and the policy's v_ref applies.
      Cycles before that ignore the action (info["control"] False; train.py does not store them).
HW-05 path library (cubic Hermite bridge, D-01/D-23), all ending 3 m before the lane end, straight before the bridge:
      C x 367-382 (L_b 15 m, MPCC N 15), M 347-382 (35 m, N 20), F 312-382 (70 m, N 30); P0 uses N 30.
      Rule: v_flow < 6 -> C, < 14 -> M, else F. One MPCC per path.
HW-06 action: the policy outputs g in [0, hw_g_max = 2]; v_ref = min(g v_base, v_lim), v_base = max(v_flow, 2.5).
      v_flow = EMA (tau 2 s) of the mean speed of TVs with x in (x_AV, x_AV + 60]; no TV there -> 20. TVs ahead of
      the AV never take it as leader (P-IDM), so yielding does not lower v_flow.
HW-07 success: x >= bridge end + 18 = 400 (merge: 267 + 18 = 285), whole rectangle in the target lane, heading within 5
      deg; not possible before the path is chosen. Reward: speed term v * 3.5 / max(v_tr, 3.5) (= merge when
      v_tr <= 3.5), near penalty when d_min <= 2 r + max(0.7, 0.2 v), other terms as §11.
HW-08 observation (21): [t_bridge_end, t_lane_end, y - 4, psi, v / v_base, path one-hot (P0, C, M, F),
      leader (dx / v_base, dy, dpsi, (v_L - v) / v_base) in the AV frame, follower (same), mL, mF, v_base / 20,
      headway]. t_* = distance / v_base clipped to +-60 s (bridge end = lane end while on P0); headway = mean
      bumper gap of the TVs ahead (window) / max(v_flow, 1), 10 s if fewer than 2 TVs, capped at 10 s.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .config import EnvConfig
from .env import MergeEnv
from .geometry import RefPath, wrap
from .mpcc import MPCC
from .traffic import Traffic

HW_OBS_DIM = 21
PATHS = ("P0", "C", "M", "F")
V_SPEED_REF = 3.5        # HW-07 reward normalisation speed (merge: TV speeds U(3, 4))
NEAR_TIME = 0.2          # HW-07 near-penalty margin per m/s (0.7 m at 3.5 m/s)
T_CAP, H_CAP = 60.0, 10.0


def v_design(cfg: EnvConfig) -> float:
    return 0.5 * (cfg.hw_vstar[0] + cfg.hw_vstar[1])


def s_eq(cfg: EnvConfig, v: float) -> float:
    """IDM equilibrium centre spacing at speed v for v* = road design speed (HW-02)."""
    return (cfg.veh_length + cfg.idm_s0 + cfg.idm_T * v) / math.sqrt(1.0 - (v / v_design(cfg)) ** 4)


class _LaneRoad:
    """Adapter so RefPath builds P0 (acceleration-lane centreline) on the same drivable region."""

    def __init__(self, road, dense):
        self._road, self._dense = road, dense

    def ref_dense(self):
        return self._dense

    def inside(self, px, py):
        return self._road.inside(px, py)

    def cache_key(self):
        return self._road.cache_key()


def build_paths(cfg: EnvConfig, road) -> dict:
    """HW-05: P0 and the bridge paths C / M / F (each with its D-11 road-bound tables)."""
    r = road.ramp_xy[:, 0]
    m = (r >= 140.0) & (r <= cfg.merge_end - cfg.veh_length)    # discs stay inside the lane
    paths = {"P0": RefPath(cfg, _LaneRoad(road, (road.ramp_xy[m], road.ramp_hd[m])))}
    for name, (xs, xe, _) in zip(PATHS[1:], cfg.hw_paths):
        paths[name] = RefPath(dataclasses.replace(cfg, ref_bridge=(xs, xe)), road)
    return paths


class HighwayTraffic(Traffic):
    """HW-02. `v_tr_force` fixes the flow speed (evaluation grid)."""

    def __init__(self, cfg: EnvConfig):
        super().__init__(cfg)
        self.v_tr_force = None

    def reset(self, rngs, coop):
        cfg = self.cfg
        self.rngs, self.cmin, self.cmax = rngs, float(coop[0]), float(coop[1])
        self.v_tr = float(self.v_tr_force if self.v_tr_force is not None else rngs["speed"].uniform(*cfg.hw_vtr))
        g = s_eq(cfg, self.v_tr)
        self.gap = (g * (1.0 - cfg.hw_gap_spread), g * (1.0 + cfg.hw_gap_spread))
        n = self.n_target = max(2, int((cfg.road_end - cfg.tv_first_x) / g * 0.97))
        while True:
            x = cfg.tv_first_x + np.r_[0.0, np.cumsum(rngs["pos"].uniform(*self.gap, n - 1))]
            if x[-1] < cfg.road_end:
                break
        self.x, self.v = x, np.full(n, self.v_tr)
        self.vstar = rngs["speed"].uniform(*cfg.hw_vstar, n)
        self.q = rngs["q"].uniform(0.0, 1.0, n)
        self.c = self.cmin + self.q * (self.cmax - self.cmin)
        self.ids = np.arange(n)
        self.latched = np.zeros(n, bool)
        self.next_id = n
        self.order_fixes = 0
        self.events = [{"type": "spawn", "id": int(i), "t": 0.0, "x": float(x[i]), "v0": self.v_tr,
                        "c": float(self.c[i]), "q": float(self.q[i])} for i in range(n)]
        self._init_drv(n)
        if cfg.tv_aeb:                                     # AEB-01: {TV id: [first time, cycles braked]}
            self.aeb_log, self._t = {}, 0.0

    def _n_target(self):
        return self.n_target

    def _spawn(self, r):
        return self.x[0] - r.uniform(*self.gap), self.v_tr, r.uniform(*self.cfg.hw_vstar)


class HighwayEnv(MergeEnv):
    """HW-03..HW-08 on top of MergeEnv (same cycle, MPCC, P-IDM, collision / offroad checks)."""

    def __init__(self, cfg: EnvConfig, setting: str = "mixed", collision: bool = False, geometry=None):
        super().__init__(cfg, setting, collision, geometry)
        n_of = {name: n for name, (_, _, n) in zip(PATHS[1:], cfg.hw_paths)}
        n_of["P0"] = max(n_of.values())
        self.mpccs = {k: MPCC(dataclasses.replace(cfg, horizon_n=n_of[k]), p, collision) for k, p in self.geo.paths.items()}
        self.bridge_end = {name: xe for name, (_, xe, _) in zip(PATHS[1:], cfg.hw_paths)}
        self.path_id, self.v_flow, self.g = "P0", v_design(cfg), 0.0

    # --- episode -------------------------------------------------------------------------------
    def reset(self, seed_seq: np.random.SeedSequence, setting: str | None = None, v_tr: float | None = None):
        cfg = self.cfg
        self.setting = setting or self.setting
        names = ("pos", "speed", "q", "respawn", "drv")    # RB-01: "drv" appended, the first four are unchanged
        rngs = {k: np.random.default_rng(s) for k, s in zip(names, seed_seq.spawn(len(names)))}
        tr = self.traffic
        tr.v_tr_force = v_tr
        tr.reset(rngs, cfg.coop[self.setting])
        x0 = cfg.hw_av_x
        self.av = np.array([x0, float(np.interp(x0, self.road.ramp_xy[:, 0], self.road.ramp_xy[:, 1])),
                            float(np.interp(x0, self.road.ramp_xy[:, 0], self.road.ramp_hd)), max(tr.v_tr, cfg.hw_v0_min)])
        self.path_id, self.path, self.mpcc = "P0", self.geo.paths["P0"], self.mpccs["P0"]
        for m in self.mpccs.values():
            m.reset()
        self.n_sub = self.steps = 0
        self.lam_prev = None
        self.done = False
        self.v_flow, self._flow_step, self.g, self.v0, self._control = self._flow_raw(), 0, 0.0, float(self.av[3]), False
        self.record = {"setting": self.setting, "entropy": list(map(int, np.atleast_1d(seed_seq.entropy))),
                       "av0": self.av.tolist(), "v_tr": tr.v_tr, "gap": list(tr.gap), "n_tv": int(len(tr.x)),
                       "path": None, "v_flow_decide": None}
        self.stats = {"infeasible": 0, "reasons": {}, "solve_times": []}
        self._last_reason = None
        return self.observe()

    def step(self, action: float):
        self.g = float(action)
        obs, r, done, info = super().step(action)
        info.update(path=self.path_id, v_flow=self.v_flow, g=self.g, control=self._control)
        return obs, r, done, info

    # --- HW hooks --------------------------------------------------------------------------------
    @property
    def v_base(self) -> float:
        return max(self.v_flow, self.cfg.hw_vbase_min)

    def _flow_raw(self) -> float:
        tr, x = self.traffic, self.av[0]
        m = (tr.x > x) & (tr.x <= x + self.cfg.hw_flow_window)
        return float(tr.v[m].mean()) if m.any() else v_design(self.cfg)

    def _update_flow(self):
        if self._flow_step != self.steps:                  # once per cycle, at the cycle end
            a = self.cfg.dt / self.cfg.hw_flow_tau
            self.v_flow += a * (self._flow_raw() - self.v_flow)
            self._flow_step = self.steps

    def _pre_cycle(self):
        cfg = self.cfg
        if self.path_id == "P0" and self.av[0] >= cfg.merge_start + cfg.hw_decide_frac * cfg.merge_len:   # HW-04 / HW-05
            lo, hi = cfg.hw_path_vflow
            k = "C" if self.v_flow < lo else ("M" if self.v_flow < hi else "F")
            self.path_id, self.path, self.mpcc = k, self.geo.paths[k], self.mpccs[k]
            self.mpcc.reset()
            self.lam_prev = None
            self.record.update(path=k, v_flow_decide=self.v_flow, t_decide=self.t)

    def _to_vref(self, action) -> float:
        self._control = self.path_id != "P0"
        if not self._control:                              # HW-04: entry speed until the path is chosen
            return self.v0
        return float(min(max(float(action), 0.0) * self.v_base, self.cfg.v_lim))

    def _success(self, av):
        cfg = self.cfg
        return (self.path_id != "P0" and av[0] >= self.bridge_end[self.path_id] + cfg.hw_goal_after
                and self.road.in_target_lane(av[0], av[1], av[2])
                and abs(float(wrap(av[2]))) <= math.radians(cfg.goal_heading_deg))

    def _reward(self, av, infeasible, dmin, outcome):
        cfg = self.cfg
        near_pen = dmin <= 2 * cfg.r_disc + max(cfg.near_margin, NEAR_TIME * av[3])
        r_v = av[3] * V_SPEED_REF / max(self.traffic.v_tr, V_SPEED_REF)
        return (r_v + cfg.r_infeasible * infeasible + cfg.r_near * near_pen
                + cfg.r_collision * (outcome == "collision") + cfg.r_offroad * (outcome == "offroad")), near_pen

    # --- observation (HW-08) ------------------------------------------------------------------------
    def observe(self):
        cfg, tr, av = self.cfg, self.traffic, self.av
        self._update_flow()
        vb = self.v_base
        z = np.zeros(HW_OBS_DIM, np.float32)
        x_end = self.bridge_end.get(self.path_id, cfg.merge_end)
        z[0] = np.clip((x_end - av[0]) / vb, -T_CAP, T_CAP)
        z[1] = np.clip((cfg.merge_end - av[0]) / vb, -T_CAP, T_CAP)
        z[2], z[3], z[4] = av[1] - cfg.main_y, av[2], av[3] / vb
        z[5 + PATHS.index(self.path_id)] = 1.0
        ds = tr.long_offset(av)
        px, py, ps = tr.pose()
        c, s = math.cos(-av[2]), math.sin(-av[2])
        for base, mask_i, sel in ((9, 17, ds > 0), (13, 18, ds <= 0)):
            idx = np.flatnonzero(sel)
            if len(idx) == 0:
                continue
            j = idx[np.lexsort((tr.ids[idx], np.abs(ds[idx])))[0]]
            dx, dy = px[j] - av[0], py[j] - av[1]
            z[base:base + 4] = ((c * dx - s * dy) / vb, s * dx + c * dy, float(wrap(ps[j] - av[2])), (tr.v[j] - av[3]) / vb)
            z[mask_i] = 1.0
        z[19] = vb / 20.0
        ahead = np.sort(tr.x[(tr.x > av[0]) & (tr.x <= av[0] + cfg.hw_flow_window)])
        h = H_CAP if len(ahead) < 2 else float(np.mean(np.diff(ahead)) - cfg.veh_length) / max(self.v_flow, 1.0)
        z[20] = min(max(h, 0.0), H_CAP)
        return z
