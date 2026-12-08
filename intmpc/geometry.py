"""merge-v0 road geometry (§9.1, §12, D-01, D-02, D-03, D-10, D-11).

Coordinates are highway-env's: x along the main road, y pointing to the ramp side (y grows
downward in the rendering). Lanes used (highway_env/envs/merge_env.py, MergeEnv._make_road):
  main lane 1 (target):  y = 4, x in [0, 460], width 4
  ramp ("j","k",0):      straight y = 14.5, x in [0, 150]
  ramp ("k","b",0):      sine x in [150, 230], from y = 14.5 to y = 8
  ramp ("b","c",2):      acceleration lane y = 8, x in [230, 230 + merge_len] (D-19: 40 m, merge-v0: 80 m)
Main lane 0 (y = 0) is not drivable for the AV (D-02).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from .config import EnvConfig

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def make_network(cfg: EnvConfig):
    """merge-v0 road (highway_env MergeEnv._make_road) with the acceleration lane length set to
    cfg.merge_len (D-19). Returns (RoadNetwork, acceleration-lane end position)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from highway_env.road.lane import LineType, SineLane, StraightLane
        from highway_env.road.road import RoadNetwork
    ends = [150.0, cfg.merge_start - 150.0, cfg.merge_len, cfg.road_end - cfg.merge_end]
    net = RoadNetwork()
    c, s, n = LineType.CONTINUOUS_LINE, LineType.STRIPED, LineType.NONE
    y = [0, StraightLane.DEFAULT_WIDTH]
    line_type, line_type_merge = [[c, s], [n, c]], [[c, s], [n, s]]
    for i in range(2):
        net.add_lane("a", "b", StraightLane([0, y[i]], [sum(ends[:2]), y[i]], line_types=line_type[i]))
        net.add_lane("b", "c", StraightLane([sum(ends[:2]), y[i]], [sum(ends[:3]), y[i]],
                                            line_types=line_type_merge[i]))
        net.add_lane("c", "d", StraightLane([sum(ends[:3]), y[i]], [sum(ends), y[i]], line_types=line_type[i]))
    amplitude = 3.25
    ljk = StraightLane([0, 6.5 + 4 + 4], [ends[0], 6.5 + 4 + 4], line_types=[c, c], forbidden=True)
    lkb = SineLane(ljk.position(ends[0], -amplitude), ljk.position(sum(ends[:2]), -amplitude), amplitude,
                   2 * np.pi / (2 * ends[1]), np.pi / 2, line_types=[c, c], forbidden=True)
    lbc = StraightLane(lkb.position(ends[1], 0), lkb.position(ends[1], 0) + [ends[2], 0],
                       line_types=[n, c], forbidden=True)
    net.add_lane("j", "k", ljk)
    net.add_lane("k", "b", lkb)
    net.add_lane("b", "c", lbc)
    return net, lbc.position(ends[2], 0)


def merge_lanes(cfg: EnvConfig):
    net, _ = make_network(cfg)
    return {"jk": net.get_lane(("j", "k", 0)), "kb": net.get_lane(("k", "b", 0)),
            "bc": net.get_lane(("b", "c", 2)), "main": net.get_lane(("a", "b", 1))}


class Road:
    """Drivable region D = ramp U acceleration lane U target lane, and lane centrelines."""

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        L = merge_lanes(cfg)
        jk, kb, bc = L["jk"], L["kb"], L["bc"]
        self.jk = (float(jk.start[0]), float(jk.end[0]), float(jk.start[1]), jk.width_at(0) / 2)
        self.kb = (float(kb.start[0]), float(kb.end[0]), float(kb.start[1]), kb.width_at(0) / 2,
                   float(kb.amplitude), float(kb.pulsation), float(kb.phase))
        self.bc = (float(bc.start[0]), float(bc.end[0]), float(bc.start[1]), bc.width_at(0) / 2)
        assert abs(self.bc[0] - cfg.merge_start) < 1e-9 and abs(self.bc[1] - cfg.merge_end) < 1e-9
        assert abs(float(L["main"].start[1]) - cfg.main_y) < 1e-9
        self.main = (0.0, cfg.road_end, cfg.main_y, cfg.lane_width / 2)
        # dense ramp centreline (+ straight extension past the lane end for pure pursuit)
        pts, hds = [], []
        for ln in (jk, kb, bc):
            for s in np.arange(0.0, ln.length, 0.05):
                pts.append(ln.position(s, 0)); hds.append(ln.heading_at(s))
        end = bc.position(bc.length, 0)
        for d in np.arange(0.0, 60.0, 0.05):
            pts.append(end + [d, 0.0]); hds.append(0.0)
        self.ramp_xy = np.array(pts)
        self.ramp_hd = np.array(hds)
        seg = np.linalg.norm(np.diff(self.ramp_xy, axis=0), axis=1)
        self.ramp_s = np.r_[0.0, np.cumsum(seg)]

    # --- region membership -------------------------------------------------------------
    def inside(self, px, py):
        """Point(s) inside the drivable region D (D-02/D-03). Boundaries count as inside."""
        px, py = np.asarray(px, float), np.asarray(py, float)
        x0, x1, y, hw = self.jk
        ok = (px >= x0) & (px <= x1) & (np.abs(py - y) <= hw)
        x0, x1, y, hw, amp, pul, ph = self.kb
        s = px - x0
        ok |= (s >= 0) & (px <= x1) & (np.abs(py - y - amp * np.sin(pul * s + ph)) <= hw)
        x0, x1, y, hw = self.bc
        ok |= (px >= x0) & (px <= x1) & (np.abs(py - y) <= hw)
        x0, x1, y, hw = self.main
        ok |= (px >= x0) & (px <= x1) & (np.abs(py - y) <= hw)
        return ok

    def rect_corners(self, x, y, psi):
        cfg = self.cfg
        c, s = np.cos(psi), np.sin(psi)
        hl, hw = cfg.veh_length / 2, cfg.veh_width / 2
        loc = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
        return np.c_[x + loc[:, 0] * c - loc[:, 1] * s, y + loc[:, 0] * s + loc[:, 1] * c]

    def offroad(self, x, y, psi):
        """D-03: any AV rectangle corner outside D."""
        cr = self.rect_corners(x, y, psi)
        return not bool(np.all(self.inside(cr[:, 0], cr[:, 1])))

    def in_target_lane(self, x, y, psi):
        """§12.2 success condition 2: whole rectangle inside the target lane boundaries."""
        cr = self.rect_corners(x, y, psi)
        hw = self.cfg.lane_width / 2
        return bool(np.all(np.abs(cr[:, 1] - self.cfg.main_y) <= hw))

    def success(self, av):
        """§12.2: x >= merge_end + goal_margin, whole rectangle in the target lane, heading within 5 deg."""
        cfg = self.cfg
        return (av[0] >= cfg.x_goal and self.in_target_lane(av[0], av[1], av[2])
                and abs(float(wrap(av[2]))) <= math.radians(cfg.goal_heading_deg))

    def cache_key(self):
        """Road description for the D-11 table cache key."""
        return [self.jk, self.kb, self.bc, self.main]

    # --- AV initial state (§12.1, D-15) -------------------------------------------------
    def av_initial(self):
        cfg = self.cfg
        x = cfg.av_start_x                                 # ramp centreline x is monotonic
        y = np.interp(x, self.ramp_xy[:, 0], self.ramp_xy[:, 1])
        psi = np.interp(x, self.ramp_xy[:, 0], self.ramp_hd)
        return np.array([x, y, psi, cfg.av_v0])

    # --- fallback pure pursuit (§10, D-10) -------------------------------------------
    def fallback_steer(self, x, y, psi, v):
        cfg = self.cfg
        lw = cfg.fb_wheelbase
        ld = max(cfg.fb_ld_min, v * cfg.fb_ld_time)
        rx, ry = x - cfg.lr * np.cos(psi), y - cfg.lr * np.sin(psi)    # rear axle
        if abs(y - cfg.main_y) <= cfg.lane_width / 2:                  # D-10: main lane
            tx, ty = rx + ld, cfg.main_y
        else:                                                          # ramp centreline
            i = int(np.argmin((self.ramp_xy[:, 0] - rx) ** 2 + (self.ramp_xy[:, 1] - ry) ** 2))
            st = self.ramp_s[i] + ld
            tx = np.interp(st, self.ramp_s, self.ramp_xy[:, 0])
            ty = np.interp(st, self.ramp_s, self.ramp_xy[:, 1])
        alpha = float(wrap(np.arctan2(ty - ry, tx - rx) - psi))
        return float(np.clip(np.arctan(2 * lw * np.sin(alpha) / ld), -cfg.ud_max, cfg.ud_max))


class RefPath:
    """D-01 reference path parameterised by arc length lam, with D-11 disc bounds.

    The dense centreline comes from road.ref_dense() when the road provides it (left turn, LT-08), else from
    the merge construction (ramp -> Hermite bridge -> main lane)."""

    def __init__(self, cfg: EnvConfig, road, x_start: float = 140.0):
        self.cfg, self.road = cfg, road
        dense, dh = road.ref_dense() if hasattr(road, "ref_dense") else self._merge_dense(x_start)
        self._build(dense, dh)

    def _merge_dense(self, x_start):
        cfg, road = self.cfg, self.road
        xs, xe = cfg.ref_bridge
        r = road.ramp_xy[:, 0]
        m = (r >= x_start) & (r <= xs)                    # ramp x is monotonic
        rp, rh = road.ramp_xy[m], road.ramp_hd[m]
        mx = np.arange(xe, cfg.road_end - 10.0 + 1e-9, 0.05)    # discs must fit before x=460
        mp, mh = np.c_[mx, np.full_like(mx, cfg.main_y)], np.zeros_like(mx)
        # bridge: cubic Hermite between ramp (xs) and main lane (xe), end tangents = lane tangents
        a, b = rp[-1], mp[0]
        chord = float(np.linalg.norm(b - a))
        br = CubicHermiteSpline([0.0, chord], np.vstack([a, b]),
                                np.vstack([[np.cos(rh[-1]), np.sin(rh[-1])], [1.0, 0.0]]))
        tb = np.linspace(0.0, chord, 4001)[1:-1]
        db = br(tb, 1)
        dense = np.r_[rp, br(tb), mp]
        dh = np.r_[rh, np.arctan2(db[:, 1], db[:, 0]), mh]
        return dense, dh

    def _build(self, dense, dh):
        cfg = self.cfg
        d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
        # §9.1: waypoints every 2 m of arc length, exact tangents, cubic Hermite spline
        sw = np.r_[np.arange(0.0, d[-1], cfg.ref_ds), d[-1]]
        if sw[-1] - sw[-2] < 0.5 * cfg.ref_ds:
            sw = np.delete(sw, -2)
        wp = np.c_[np.interp(sw, d, dense[:, 0]), np.interp(sw, d, dense[:, 1])]
        wh = np.interp(sw, d, dh)
        dw = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(wp, axis=0), axis=1))]
        self.waypoints, self.wp_heading = wp, wh
        spl = CubicHermiteSpline(dw, wp, np.c_[np.cos(wh), np.sin(wh)])
        # arc length of the spline -> lam tables
        tt = np.linspace(0.0, dw[-1], int(dw[-1] / 0.01) + 1)
        pp = spl(tt)
        ss = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pp, axis=0), axis=1))]
        self.length = float(ss[-1])
        self.lam = np.arange(0.0, self.length + 1e-9, cfg.lam_grid)
        tl = np.interp(self.lam, ss, tt)
        p, dp, ddp = spl(tl), spl(tl, 1), spl(tl, 2)
        self.xr, self.yr = p[:, 0], p[:, 1]
        th = np.unwrap(np.arctan2(dp[:, 1], dp[:, 0]))
        self.theta, self.cos, self.sin = th, np.cos(th), np.sin(th)
        self.kappa = (dp[:, 0] * ddp[:, 1] - dp[:, 1] * ddp[:, 0]) / np.linalg.norm(dp, axis=1) ** 3
        # fine tables for projection
        self.lam_f = np.arange(0.0, self.length + 1e-9, 0.05)
        tf = np.interp(self.lam_f, ss, tt)
        pf = spl(tf)
        self.xf, self.yf = pf[:, 0], pf[:, 1]
        self.e_lo, self.e_hi = self._disc_bounds()

    # --- numpy evaluation --------------------------------------------------------------
    def at(self, lam):
        lam = np.clip(lam, 0.0, self.length)
        return (np.interp(lam, self.lam, self.xr), np.interp(lam, self.lam, self.yr),
                np.interp(lam, self.lam, self.theta))

    def project(self, x, y, lam_prev=None):
        """§9.1 nearest-point projection. Returns (lam, valid).

        lam_prev=None: whole path. Otherwise only lam_prev +- proj_window; the projection is
        invalid when the minimum sits on a window edge that is not a path end.
        """
        n = len(self.lam_f)
        if lam_prev is None:
            i0, i1 = 0, n
        else:
            w = self.cfg.proj_window
            i0 = max(0, int(np.floor((lam_prev - w) / 0.05)))
            i1 = min(n, int(np.ceil((lam_prev + w) / 0.05)) + 1)
        d2 = (self.xf[i0:i1] - x) ** 2 + (self.yf[i0:i1] - y) ** 2
        k = int(np.argmin(d2))
        i = i0 + k
        valid = True
        if lam_prev is not None and ((k == 0 and i0 > 0) or (k == i1 - i0 - 1 and i1 < n)):
            valid = False
        # refine on the neighbouring segments
        best_lam, best_d = self.lam_f[i], d2[k]
        for j in (i - 1, i):
            if 0 <= j < n - 1:
                ax, ay = self.xf[j], self.yf[j]
                bx, by = self.xf[j + 1] - ax, self.yf[j + 1] - ay
                t = np.clip(((x - ax) * bx + (y - ay) * by) / (bx * bx + by * by), 0.0, 1.0)
                dd = (ax + t * bx - x) ** 2 + (ay + t * by - y) ** 2
                if dd < best_d:
                    best_lam, best_d = self.lam_f[j] + t * (self.lam_f[j + 1] - self.lam_f[j]), dd
        return float(np.clip(best_lam, 0.0, self.length)), valid

    def errors(self, x, y, lam):
        """(e_c, e_l): contour error along the left normal n = (-sin, cos), lag along t."""
        xr, yr, th = self.at(lam)
        dx, dy = x - xr, y - yr
        return -np.sin(th) * dx + np.cos(th) * dy, np.cos(th) * dx + np.sin(th) * dy

    def disc_lam_e(self, x, y, psi, lam):
        """D-11: per-disc arc length and contour offset, both from the tangent line at lam
        (same approximation as the MPCC; curvature error <= kappa*1.67^2/2 ~ 2 cm)."""
        off = np.asarray(self.cfg.disc_offsets)
        px, py = x + off * np.cos(psi), y + off * np.sin(psi)
        xr, yr, th = self.at(lam)
        lc = np.clip(lam + np.cos(th) * (px - xr) + np.sin(th) * (py - yr), 0.0, self.length)
        ec = -np.sin(th) * (px - xr) + np.cos(th) * (py - yr)
        return lc, ec

    # --- D-11 bounds: e range where a disc of radius r_disc lies inside D ---------------
    def _disc_bounds(self):
        cfg = self.cfg
        key = json.dumps({"x": self.xr[::40].round(6).tolist(), "y": self.yr[::40].round(6).tolist(),
                          "n": len(self.lam), "r": cfg.r_disc + cfg.road_margin,
                          "road": self.road.cache_key()}, sort_keys=True)
        h = hashlib.sha1(key.encode()).hexdigest()[:12]
        f = CACHE_DIR / f"disc_bounds_{h}.npz"
        if f.exists():
            with np.load(f) as z:
                return z["lo"], z["hi"]
        r = cfg.r_disc + 3e-3 + cfg.road_margin            # + chord sagitta of 48 samples
        es = np.arange(-8.0, 8.0 + 1e-9, 0.02)
        i0 = int(np.argmin(np.abs(es)))
        ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        circ = np.c_[np.r_[0.0, r * np.cos(ang)], np.r_[0.0, r * np.sin(ang)]]   # centre + rim
        lo, hi = np.empty(len(self.lam)), np.empty(len(self.lam))
        nx, ny = -self.sin, self.cos
        for c0 in range(0, len(self.lam), 100):
            sl = slice(c0, c0 + 100)
            qx = self.xr[sl, None] + es[None, :] * nx[sl, None]           # (L, E)
            qy = self.yr[sl, None] + es[None, :] * ny[sl, None]
            ok = self.road.inside(qx[..., None] + circ[:, 0], qy[..., None] + circ[:, 1]).all(-1)
            for j, row in enumerate(ok):
                if not row[i0]:
                    raise RuntimeError(f"disc at path centre not drivable at lam={self.lam[c0 + j]:.2f}")
                a = i0
                while a > 0 and row[a - 1]:
                    a -= 1
                b = i0
                while b < len(es) - 1 and row[b + 1]:
                    b += 1
                lo[c0 + j], hi[c0 + j] = es[a], es[b]
        CACHE_DIR.mkdir(exist_ok=True)
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp")   # atomic: parallel workers may build it at once
        with open(tmp, "wb") as fh:
            np.savez(fh, lo=lo, hi=hi)
        try:
            os.replace(tmp, f)
        except OSError:                                   # Windows: f is open in another process (same content)
            tmp.unlink(missing_ok=True)
        return lo, hi
