"""TVs on the target main lane: P-IDM (§7, D-04, D-05, D-08), initialisation and respawn
(§12.1, D-06).

All TVs drive along the lane centre y = main_y with heading 0; only longitudinal motion.
Arrays are kept sorted by x (ascending), so the TV leader of index i is index i + 1.
Random streams (dict of np.random.Generator): "pos" initial gaps, "speed" initial v0 = v*,
"q" cooperation quantiles in creation order, "respawn" gaps and speeds of new TVs,
"drv" per-TV driver-parameter factors in creation order (RB-01, only drawn when cfg.tv_param_spread > 0).
"""
from __future__ import annotations

import math

import numpy as np

from .config import EnvConfig
from .vehicle import corners

# RB-01: columns of Traffic.f, the per-TV factor on each nominal driver parameter (all 1 when tv_param_spread = 0)
DRV_KEYS = ("idm_T", "idm_s0", "idm_amax", "idm_b", "pidm_horizon", "lt_yield_brake")


class Traffic:
    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg

    def reset(self, rngs, coop):
        cfg = self.cfg
        self.rngs, self.cmin, self.cmax = rngs, float(coop[0]), float(coop[1])
        n = cfg.n_tv
        while True:                                        # §12.1: resample the whole layout
            gaps = rngs["pos"].uniform(*cfg.tv_gap, n - 1)
            x = cfg.tv_first_x + np.r_[0.0, np.cumsum(gaps)]
            if x[-1] < cfg.road_end:
                break
        v = rngs["speed"].uniform(*cfg.tv_speed, n)
        q = rngs["q"].uniform(0.0, 1.0, n)
        self.x, self.v, self.vstar = x, v.copy(), v.copy()  # D-06: v* = v0
        self.q = q
        self.c = self.cmin + q * (self.cmax - self.cmin)
        self.ids = np.arange(n)
        self.latched = np.zeros(n, bool)
        self.next_id = n
        self.order_fixes = 0
        self.events = [{"type": "spawn", "id": int(i), "t": 0.0, "x": float(x[i]), "v0": float(v[i]),
                        "c": float(self.c[i]), "q": float(q[i])} for i in range(n)]
        self._init_drv(n)
        if cfg.tv_aeb:                                     # AEB-01: {TV id: [first time, cycles braked]}
            self.aeb_log, self._t = {}, 0.0

    # --- RB-01 per-TV driver parameters ------------------------------------------------------
    def _draw_drv(self, m):
        """(m, 6) factors U(1 - spread, 1 + spread) on the DRV_KEYS parameters; ones (no draw) when spread = 0.
        All six columns are always drawn (same stream use whatever tv_param_vary is), then the columns not in
        tv_param_vary are set to 1 (RB-02)."""
        s = self.cfg.tv_param_spread
        if s > 0:
            f = self.rngs["drv"].uniform(1.0 - s, 1.0 + s, (m, len(DRV_KEYS)))
            f[:, [k not in self.cfg.tv_param_vary for k in DRV_KEYS]] = 1.0
            return f
        return np.ones((m, len(DRV_KEYS)))

    def _init_drv(self, n):
        """Factors of the n initial TVs (after the other streams, so they do not shift them); logged in the spawn
        events only when spread > 0, so nominal episode records are unchanged."""
        self.f = self._draw_drv(n)
        if self.cfg.tv_param_spread > 0:
            for ev, fi in zip(self.events, self.f):
                ev["drv"] = fi.tolist()

    # --- P-IDM (§7.2, §7.3) -------------------------------------------------------------
    def pidm(self, av):
        """Accelerations of all TVs for this control cycle (held for both sub-steps, D-05).

        av = [x, y, psi, v]. Updates the no-leader latch (D-08). Returns (a, leader) where
        leader[i] is -1 (none), -2 (AV) or the id of the leading TV.
        """
        cfg = self.cfg
        if cfg.tv_model == "he_idm":                       # RB-03
            return self._he_idm(av)
        x, v, f = self.x, self.v, self.f
        n = len(x)
        h = cfg.pidm_horizon * f[:, 4]                     # RB-01: per-TV horizon (nominal when f = 1)
        av_pred = (av[0] + h * av[3] * math.cos(av[2]), av[1] + h * av[3] * math.sin(av[2]))   # CV, no beta
        y_h = av_pred[1] - self.lane_y
        gap_tv = np.r_[x[1:] - x[:-1], np.inf]
        tv_ok = np.r_[x[1:] > x[:-1], False]
        gap_tv = np.where(tv_ok, gap_tv, np.inf)
        dx_av = self.av_long(av) - x
        # D-30: the AV must be ahead of TV i now AND at t + H (predicted position vs the TV's current position);
        # Def. 3 compares current positions only. Same as Def. 3 whenever the AV moves along +TV direction
        # (merge, highway); in the left turn a TV no longer yields to an AV predicted to end up behind it.
        dx_pred = self.av_long(av_pred) - x
        av_ok = (dx_av > 0) & (dx_pred > 0) & (abs(y_h) < self.c) & self._may_yield()
        use_av = av_ok & (dx_av <= gap_tv)                 # tie -> AV (listed first)
        has = av_ok | tv_ok
        self.latched |= ~has                               # D-08: latch once no leader
        dist_av, v_av = self._av_gap(av, dx_av)
        lead_v = np.where(use_av, v_av, np.r_[v[1:], 0.0])
        dist = np.where(use_av, dist_av, gap_tv)
        T, s0, amax, b = cfg.idm_T * f[:, 0], cfg.idm_s0 * f[:, 1], cfg.idm_amax * f[:, 2], cfg.idm_b * f[:, 3]
        s_star = (cfg.veh_length + s0 + T * v
                  + v * (v - lead_v) / (2 * np.sqrt(amax * b)))
        with np.errstate(divide="ignore", invalid="ignore"):
            a = amax * (1 - (v / self.vstar) ** 4 - (s_star / dist) ** 2)
        a = np.minimum(a, amax)
        b_y = self._yield_brake()
        if np.any(b_y):                                    # left turn LT-11: firm braking once the AV is recognised
            a = np.where(use_av, np.minimum(a, -b_y), a)
        a = np.where(self.latched | ~has, 0.0, a)
        if cfg.tv_aeb:
            a = self._aeb(av, a)
        leader = np.where(use_av, -2, np.where(tv_ok, np.r_[self.ids[1:], -1], -1))
        return a, np.where(self.latched, -1, leader)

    def _aeb(self, av, a):
        """AEB-01 (evaluation variant; off = paper P-IDM, §IV-D Def. 3 and Eq. (9)): emergency braking of a TV
        towards a stopped AV whose body is in the TV's lane path. TV i brakes, a_i = min(a_i, -tv_aeb_decel), when
        (1) the AV is stopped (v < tv_aeb_av_vmax), (2) part of the AV rectangle lies within veh_width / 2 of the
        TV lane centre, i.e. on TV i's swept path, and (3) TV i's front is within its stopping distance
        v_i^2 / (2 b_e) + v_i dt + tv_aeb_margin behind that part (or level with it). Leader choice, c_i and the
        latch are untouched, so TV i is back on P-IDM as soon as a condition fails. Merge geometry only (merge and
        multi-regime highway): TVs on y = lane_y moving +x."""
        cfg = self.cfg
        assert cfg.scenario in ("merge", "highway"), "tv_aeb is defined for the merge geometries only"
        if av[3] >= cfg.tv_aeb_av_vmax:
            return a
        xs = _band_x(corners(av[0], av[1], av[2], cfg)[0], self.lane_y - cfg.veh_width / 2,
                     self.lane_y + cfg.veh_width / 2)
        if xs is None:
            return a
        hl = cfg.veh_length / 2
        d_stop = self.v ** 2 / (2 * cfg.tv_aeb_decel) + self.v * cfg.dt + cfg.tv_aeb_margin
        fire = (self.x + hl >= xs[0] - d_stop) & (self.x - hl < xs[1])
        for i in np.flatnonzero(fire):
            self.aeb_log.setdefault(str(int(self.ids[i])), [round(self._t, 2), 0])[1] += 1
        return np.where(fire, np.minimum(a, -cfg.tv_aeb_decel), a)

    def _he_idm(self, av):
        """RB-03: highway-env IDMVehicle.act longitudinal part (constants read from highway_env), same (a, leader)
        output as pidm. Leader (Road.neighbour_vehicles): nearest vehicle at or ahead of the TV along its lane whose
        centre is on the lane with margin 1 m (|lateral| <= lane_width / 2 + 1), the AV included by its current
        position; no cooperation c_i, no prediction, no latch (D-08), no stop line / yield braking (LT-09, LT-11).
        Gap = longitudinal centre distance along the lane (lane_distance_to); desired gap
        d* = DISTANCE_WANTED + v TIME_WANTED + v dv / (2 sqrt(COMFORT_ACC_MAX |COMFORT_ACC_MIN|)), dv = own speed
        minus the leader's velocity projected on the TV heading; a = COMFORT_ACC_MAX (1 - (v / v*)^DELTA
        - (d* / d)^2), clipped to +-ACC_MAX. MOBIL lane changes are off (one TV lane); speed stays >= 0 (substep)."""
        from highway_env.vehicle.behavior import IDMVehicle as H
        cfg = self.cfg
        x, v = self.x, self.v
        a_max, ab = H.COMFORT_ACC_MAX, -H.COMFORT_ACC_MAX * H.COMFORT_ACC_MIN
        tv_ok = np.r_[x[1:] >= x[:-1], False]
        gap_tv = np.where(tv_ok, np.r_[x[1:] - x[:-1], np.inf], np.inf)
        dx_av = self.av_long(av) - x
        av_ok = (abs(av[1] - self.lane_y) <= cfg.lane_width / 2 + 1.0) & (dx_av >= 0)
        use_av = av_ok & (dx_av <= gap_tv)
        has = use_av | tv_ok
        d = np.where(use_av, dx_av, gap_tv)
        lead_v = np.where(use_av, av[3] * np.cos(av[2] - self.psi), np.r_[v[1:], 0.0])
        d_star = H.DISTANCE_WANTED + v * H.TIME_WANTED + v * (v - lead_v) / (2 * math.sqrt(ab))
        dd = np.where(np.isfinite(d), np.maximum(d, 1e-2), 1.0)        # utils.not_zero for d >= 0
        a = a_max * (1 - np.power(np.maximum(v, 0.0) / np.abs(self.vstar), H.DELTA))
        a = a - np.where(has, a_max * (d_star / dd) ** 2, 0.0)
        a = np.clip(a, -H.ACC_MAX, H.ACC_MAX)
        leader = np.where(use_av, -2, np.where(tv_ok, np.r_[self.ids[1:], -1], -1))
        return a, leader

    def substep(self, a, h):
        """Forward Euler; position uses the pre-update speed, then v >= 0 (§7.3)."""
        self.x = self.x + self.v * h
        self.v = np.maximum(self.v + a * h, 0.0)

    # --- removal and respawn (§12.1, D-06) -------------------------------------------
    def end_of_cycle(self, t):
        if self.cfg.tv_aeb:
            self._t = t                                    # AEB-01 log time of the next cycle
        if np.any(np.diff(self.x) < 0):                    # TVs passed through each other
            o = np.argsort(self.x, kind="stable")
            for k in ("x", "v", "vstar", "q", "c", "ids", "latched", "f"):
                setattr(self, k, getattr(self, k)[o])
            self.order_fixes += 1
        cfg = self.cfg
        while len(self.x) and self.x[-1] >= cfg.road_end:
            self.events.append({"type": "remove", "id": int(self.ids[-1]), "t": t, "x": float(self.x[-1])})
            for k in ("x", "v", "vstar", "q", "c", "ids", "latched", "f"):
                setattr(self, k, getattr(self, k)[:-1])
        while len(self.x) < self._n_target():
            xn, vn, vsn = self._spawn(self.rngs["respawn"])
            qn = self.rngs["q"].uniform(0.0, 1.0)
            cn = self.cmin + qn * (self.cmax - self.cmin)
            fn = self._draw_drv(1)                         # RB-01
            self.x, self.v, self.vstar = np.r_[xn, self.x], np.r_[vn, self.v], np.r_[vsn, self.vstar]
            self.q, self.c = np.r_[qn, self.q], np.r_[cn, self.c]
            self.ids, self.latched = np.r_[self.next_id, self.ids], np.r_[False, self.latched]
            self.f = np.vstack([fn, self.f])
            ev = {"type": "spawn", "id": int(self.next_id), "t": t, "x": float(xn),
                  "v0": float(vn), "c": float(cn), "q": float(qn)}
            if cfg.tv_param_spread > 0:
                ev["drv"] = fn[0].tolist()
            self.events.append(ev)
            self.next_id += 1

    @property
    def y(self):
        return np.full(len(self.x), self.cfg.main_y)

    @property
    def psi(self):
        return np.zeros(len(self.x))

    # --- scenario hooks (merge: TVs on y = main_y moving +x, so the arc length x is the world x) -----------
    dpsi_ref = 0.0                    # §5.2 relative TV heading is wrapped to [dpsi_ref - pi, dpsi_ref + pi)

    def _av_gap(self, av, dx_av):
        """IDM distance and speed of the AV as leader: D-04 Euclidean centre distance, AV speed."""
        return np.hypot(dx_av, av[1] - self.lane_y), av[3]

    def _may_yield(self):
        """TVs that may take the AV as leader at all (merge: every TV)."""
        return True

    def _yield_brake(self):
        """Constant deceleration [m/s^2] a TV applies (at least) while the AV is its leader; 0 = IDM only (merge)."""
        return 0.0

    def _n_target(self):
        """Number of TVs kept on the road (respawn up to it)."""
        return self.cfg.n_tv

    def _spawn(self, r):
        """(x, v0, v*) of a TV respawned behind the last one (D-06: v0 = v*, gap U(tv_gap))."""
        xn = self.x[0] - r.uniform(*self.cfg.tv_gap)
        vn = r.uniform(*self.cfg.tv_speed)
        return xn, vn, vn

    @property
    def lane_y(self):
        """TV lane centre: P-IDM lateral reference (Def. 3) and D-04 distance."""
        return self.cfg.main_y

    def av_long(self, av):
        """AV position in the TV arc-length coordinate (main-road frame, paper Fig. 3)."""
        return av[0]

    def long_offset(self, av):
        """> 0: TV ahead of the AV in the TVs' direction of travel (§5.2 leader / follower)."""
        return self.x - self.av_long(av)

    def pose(self):
        """World (x, y, psi) of all TVs."""
        return self.x, self.y, self.psi


def _band_x(poly, y0, y1):
    """AEB-01: x-range (lo, hi) of the part of convex polygon poly (k, 2) with y0 <= y <= y1, or None if empty."""
    pts = [p for p in poly if y0 <= p[1] <= y1]
    for k in range(len(poly)):
        p, q = poly[k], poly[(k + 1) % len(poly)]
        for yb in (y0, y1):
            if (p[1] - yb) * (q[1] - yb) < 0:              # edge crosses the band boundary
                pts.append(p + (yb - p[1]) / (q[1] - p[1]) * (q - p))
    if not pts:
        return None
    xs = [float(p[0]) for p in pts]
    return min(xs), max(xs)
