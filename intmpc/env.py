"""Dense merge / unprotected left-turn environment: one control cycle per `step(v_ref)` (§4, §11, §12, D-03, D-07,
D-09). cfg.scenario selects the road and the TV lane ("merge": geometry.Road + Traffic, "left_turn":
intersection.IntersectionRoad + LeftTurnTraffic); TVs enter through Traffic.pose() (world coordinates).

Cycle order (§4):
  1. (caller) observation -> v_ref
  2. P-IDM accelerations of all TVs from the AV CV prediction (held for both sub-steps)
  3. MPCC solve (or fallback)
  4. AV + TVs: n_sub Forward Euler sub-steps; after each one check collision > offroad > success
  5. reward and termination; 6. TV removal / respawn
"""
from __future__ import annotations

import math

import numpy as np

from .config import EnvConfig
from .geometry import RefPath, Road, wrap
from .mpcc import MPCC
from .traffic import Traffic
from .vehicle import bicycle_substep, corners, min_disc_distance, sat_overlap

EVAL_TAG = 20221010           # entropy tag of evaluation episodes (seed 0..99)
OBS_DIM = 14
OUTCOMES = ("success", "collision", "offroad", "timeout")


def eval_seed_seq(seed: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([EVAL_TAG, int(seed)])


def train_seed_seq(train_seed: int, worker: int, episode: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([int(train_seed), int(worker), int(episode)])


class Geometry:
    """Road + reference path, built once per process."""

    def __init__(self, cfg: EnvConfig):
        if cfg.scenario in ("merge", "highway"):
            self.road = Road(cfg)
        elif cfg.scenario == "left_turn":
            from .intersection import IntersectionRoad
            self.road = IntersectionRoad(cfg)
        else:
            raise ValueError(f"unknown scenario {cfg.scenario!r}")
        if cfg.scenario == "highway":                      # HW-05 path library; P0 until the path is chosen
            from .highway import build_paths
            self.paths = build_paths(cfg, self.road)
            self.path = self.paths["P0"]
        else:
            self.path = RefPath(cfg, self.road)


def make_traffic(cfg: EnvConfig, road):
    if cfg.scenario == "left_turn":
        from .intersection import LeftTurnTraffic
        return LeftTurnTraffic(cfg, road)
    if cfg.scenario == "highway":
        from .highway import HighwayTraffic
        return HighwayTraffic(cfg)
    return Traffic(cfg)


def make_env(cfg: EnvConfig, setting: str = "mixed", collision: bool = False, geometry=None):
    """MergeEnv, or HighwayEnv for cfg.scenario == "highway"."""
    if cfg.scenario == "highway":
        from .highway import HighwayEnv
        return HighwayEnv(cfg, setting, collision, geometry)
    return MergeEnv(cfg, setting, collision, geometry)


def obs_dim(cfg: EnvConfig) -> int:
    if cfg.scenario == "highway":
        from .highway import HW_OBS_DIM
        return HW_OBS_DIM
    return OBS_DIM


class MergeEnv:
    def __init__(self, cfg: EnvConfig | None = None, setting: str = "mixed", collision: bool = False,
                 geometry: Geometry | None = None):
        self.cfg = cfg or EnvConfig()
        self.geo = geometry or Geometry(self.cfg)
        self.road, self.path = self.geo.road, self.geo.path
        self.mpcc = MPCC(self.cfg, self.path, collision)
        self.traffic = make_traffic(self.cfg, self.road)
        self.setting = setting

    # --- episode -------------------------------------------------------------------------------
    def reset(self, seed_seq: np.random.SeedSequence, setting: str | None = None):
        self.setting = setting or self.setting
        names = ("pos", "speed", "q", "respawn", "drv")    # RB-01: "drv" appended, the first four are unchanged
        rngs = {k: np.random.default_rng(s) for k, s in zip(names, seed_seq.spawn(len(names)))}
        self.traffic.reset(rngs, self.cfg.coop[self.setting])
        self.av = self.road.av_initial()
        self.n_sub = 0
        self.steps = 0
        self.lam_prev = None
        self.mpcc.reset()
        self.done = False
        self.record = {"setting": self.setting, "entropy": list(map(int, np.atleast_1d(seed_seq.entropy))),
                       "av0": self.av.tolist()}
        self.stats = {"infeasible": 0, "reasons": {}, "solve_times": []}
        self._last_reason = None
        return self.observe()

    @property
    def t(self) -> float:
        return self.n_sub * self.cfg.dt_sub

    # --- scenario hooks (merge / left turn: action = v_ref, no per-cycle context, §11 reward) -----------
    def _to_vref(self, action) -> float:
        return float(action)

    def _pre_cycle(self):
        pass

    def _reward(self, av, infeasible, dmin, outcome):
        cfg = self.cfg
        near_pen = dmin <= cfg.d_near
        return (av[3] + cfg.r_infeasible * infeasible + cfg.r_near * near_pen
                + cfg.r_collision * (outcome == "collision") + cfg.r_offroad * (outcome == "offroad")), near_pen

    def step(self, action: float):
        assert not self.done, "reset() first"
        self._pre_cycle()
        vref = self._to_vref(action)
        cfg, tr = self.cfg, self.traffic
        av = self.av
        a_tv, leader = tr.pidm(av)                                         # (2)
        lam, valid = self.path.project(av[0], av[1], self.lam_prev)       # (3)
        self.lam_prev = lam if (valid or self.lam_prev is None) else self.lam_prev
        if valid:
            px, py, ps = tr.pose()
            d = np.hypot(px - av[0], py - av[1])
            near = np.flatnonzero(d <= cfg.obs_radius)
            near = near[np.argsort(d[near], kind="stable")][:cfg.max_obstacles]
            obstacles = np.c_[px[near], py[near], ps[near], tr.v[near]]
            res = self.mpcc.solve(av, lam, float(vref), obstacles)
        else:
            self.mpcc.reset()
            res = None
        if res is not None and res.feasible:
            u, infeasible, reason = res.u0, False, res.reason                         # "ok" / "ok_soft"
        else:
            u = self.mpcc.plan_tail() if cfg.fb_policy == "prev_plan" else None          # D-24
            if u is None:
                steer = 0.0 if cfg.fb_mode == "straight" else self.road.fallback_steer(*av)   # D-17
                u = np.array([cfg.fb_accel, steer])
            infeasible, reason = True, (res.reason if res is not None else "projection")
        self._last_reason = reason
        self.stats["reasons"][reason] = self.stats["reasons"].get(reason, 0) + 1
        self.stats["infeasible"] += int(infeasible)
        if res is not None:
            self.stats["solve_times"].append(res.solve_time)
        outcome = None
        for _ in range(cfg.n_sub):                                         # (4)
            av = bicycle_substep(av, u, cfg)
            tr.substep(a_tv, cfg.dt_sub)
            self.n_sub += 1
            outcome = self._check(av)
            if outcome:
                break
        self.av = av
        self.steps += 1
        if (outcome is None and (cfg.tv_param_spread > 0 or cfg.tv_model != "pidm") and len(tr.x) > 1
                and np.min(np.diff(tr.x)) < cfg.veh_length):               # RB-02/RB-03: invalid traffic, episode excluded
            outcome = "tv_overlap"
        if outcome is None and self.steps >= cfg.max_steps:
            outcome = "timeout"
        dmin = min_disc_distance(av, *tr.pose(), cfg)                      # (5), D-07
        reward, near_pen = self._reward(av, infeasible, dmin, outcome)
        tr.end_of_cycle(self.t)                                            # (6)
        self.done = outcome is not None
        info = {"outcome": outcome, "t": self.t, "infeasible": infeasible, "reason": reason,
                "near": bool(near_pen), "dmin": dmin, "u": u, "vref": float(vref),
                "plan": res.plan if (res is not None and res.feasible) else None,
                "solve_time": res.solve_time if res is not None else 0.0}
        if self.done:
            self.record.update({"outcome": outcome, "t_end": self.t, "steps": self.steps})
        return self.observe(), float(reward), self.done, info

    def _check(self, av):
        """Outcome after one sub-step: collision > offroad > success (D-03)."""
        cfg, tr = self.cfg, self.traffic
        px, py, ps = tr.pose()
        close = np.flatnonzero(np.hypot(px - av[0], py - av[1]) < cfg.veh_length + 1.0)   # overlap needs <= 5.39
        if len(close):
            a = corners(av[0], av[1], av[2], cfg)[0]
            b = corners(px[close], py[close], ps[close], cfg)
            hit = sat_overlap(a, b)
            if hit.any():
                j = close[np.flatnonzero(hit)[0]]
                self.record["collision"] = {                       # diagnostics (not a metric)
                    "tv_id": int(tr.ids[j]), "dx": float(px[j] - av[0]), "dy": float(py[j] - av[1]),
                    "av_v": float(av[3]), "av_psi": float(av[2]), "tv_v": float(tr.v[j]),
                    "tv_c": float(tr.c[j]), "tv_latched": bool(tr.latched[j]),
                    "last_reason": self._last_reason}
                return "collision"
        if self.road.offroad(av[0], av[1], av[2]):
            return "offroad"
        if self._success(av):
            return "success"
        return None

    def _success(self, av):
        return self.road.success(av)

    # --- observation (§5.2) -------------------------------------------------------------------
    def observe(self):
        cfg, tr, av = self.cfg, self.traffic, self.av
        z = np.zeros(OBS_DIM, np.float32)
        z[:4] = av
        ds = tr.long_offset(av)                                            # main-road frame (Fig. 3)
        px, py, ps = tr.pose()
        ahead, behind = ds > 0, ds <= 0
        c, s = math.cos(-av[2]), math.sin(-av[2])
        ref = tr.dpsi_ref
        for base, mask_i, sel in ((4, 12, ahead), (8, 13, behind)):
            idx = np.flatnonzero(sel)
            if len(idx) == 0:
                continue
            dist = np.abs(ds[idx])
            j = idx[np.lexsort((tr.ids[idx], dist))[0]]                    # min distance, then id
            dx, dy = px[j] - av[0], py[j] - av[1]
            z[base:base + 4] = (c * dx - s * dy, s * dx + c * dy, float(wrap(ps[j] - av[2] - ref)) + ref, tr.v[j])
            z[mask_i] = 1.0
        return z

    def episode_record(self):
        """§13 per-episode log (initial vehicles, c_i, v*_i, spawn/remove events, outcome)."""
        r = dict(self.record)
        r["av_end"] = self.av.tolist()
        r["events"] = self.traffic.events
        r["order_fixes"] = self.traffic.order_fixes
        if self.cfg.tv_aeb:
            r["aeb"] = self.traffic.aeb_log                # AEB-01: {TV id: [first time, cycles braked]}
        st = np.asarray(self.stats["solve_times"])
        r["mpcc"] = {"reasons": self.stats["reasons"], "infeasible": self.stats["infeasible"],
                     "solve_time_median": float(np.median(st)) if len(st) else None,
                     "solve_time_max": float(st.max()) if len(st) else None}
        return r
