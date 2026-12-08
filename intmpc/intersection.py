"""Unprotected left turn (paper VI-B2, Fig. 4b, 6c) on the highway-env intersection-v0 road (LT-01..LT-08).

Coordinates as in highway-env (y grows downward in the rendering). Everything not listed here is shared with the
merge scenario (vehicle, MPCC, fallback, reward, SAC, TV generator, P-IDM, settings, seeds).

LT-01 road: highway_env IntersectionEnv._make_road (lane width 4, right-turn radius 9, left-turn radius 13, outer
      distance 11, node names "o" / "ir" / "il" + corner) rotated by +90 deg so that the main road is horizontal
      as in Fig. 4b:
        corner 0 west arm : AV incoming lane y = +2 (bottom lane, heading +x)       ("o0", "ir0")
        corner 1 north arm: AV exit lane x = +2 (heading -y, up in the rendering)   ("il1", "o1")
        corner 2 east arm : TV incoming lane y = -2 (top lane, heading -x)          ("o2", "ir2") -> ("ir2", "il0") -> ("il0", "o0")
        corner 3 south arm: unused (the paper has two perpendicular roads)
LT-02 access length 219 m (stock 100): main road 2 (219 + 11) = 460 m = merge road_end, so the TV generator
      (n_tv, tv_first_x, tv_gap, tv_speed, respawn) is unchanged and the AV path crosses the TV lane centre at
      TV arc length s = 228.3 m (merge: acceleration lane x 230..270).
LT-03 TVs only on the main road's top lane, straight through ("the main road is populated with the other vehicles
      (on the top lane)"). Traffic.x is the arc length s along that lane, world x = 230 - s, psi = pi.
LT-04 P-IDM unchanged (Def. 3, ||y_H|| < c_i, CV over pidm_horizon): lateral = world y relative to the top lane
      centre (footnote 2: current lane = top lane, adjacent lane = bottom lane, centre distance 4 m = w_max);
      the AV is ahead of TV i iff x_AV < x_i; leader distance Euclidean (D-04).
LT-05 AV start: bottom lane, lt_av_start = 13 m before the junction entry (x = -24), v = av_v0, heading 0
      (path distance to the TV lane centre 27.5 m).
LT-06 drivable region D (D-02 analogue) = AV incoming lane U junction box |x|, |y| <= 11 without the corner curbs
      (discs of radius 9 - 2 = 7 m around (+-11, +-11) = inner edge of the right-turn lanes) U AV exit lane.
LT-07 success (§12.2 analogue): whole rectangle in the exit lane, centre y <= -(11 + goal_margin), heading within
      goal_heading_deg of -pi/2.
LT-08 reference path (Fig. 4b: the AV drives straight into the junction and turns into the left road): incoming
      lane ("o0","ir0") -> straight on y = +2 to x = 2 - R -> arc of radius R = lt_turn_radius (6 m) -> straight
      on x = +2 -> exit lane ("il1","o1"), from 20 m behind the AV start to 10 m before the exit-lane end, §9.1
      waypoints. The stock left-turn lane ("ir0","il1", R = 13 m) starts turning at the junction entry and cuts the
      corner. R = 6 (2026-12-03, was 4.5 < the AV's minimum turning radius 5.31 m at ud_max 0.5, not followable):
      turn starts at x = -4, TV lane crossed at x = 1.69 with heading -72 deg, steering 0.447 rad (89% of ud_max).
      Observation (§5.2) unchanged except leader / follower
      = nearest TV ahead / behind in the TVs' direction (Fig. 3 main-road frame), relative heading wrapped to
      [0, 2 pi) (TVs head opposite to the AV), D-14 scaling config.LT_OBS_OFFSET / LT_OBS_SCALE.
LT-09 TV stop line (2026-12-03, lt_tv_stopline, lt_stopline_offset): a stop line on the TV lane 2 m past the
      junction entry (x = 9, lt_stopline_offset -2). A TV whose centre is past it no longer takes the AV as leader and
      drives through; a TV before it that yields (P-IDM, D-30) brakes for a stopped virtual leader one vehicle length
      past the line, so its centre rests s0 = 2 m before the line (room for the ~1-1.5 m IDM overshoot). Without it
      the D-04 distance to an AV inside the junction is long, the TV brakes late, enters the junction and stops next
      to the AV's crossing point.
LT-10 cooperation (2026-12-03, lt_c_offset): every TV's c_i is the setting's draw + 1 m (cooperative U(3, 5), mixed
      U(1, 5), noncooperative U(1, 3)); with c_i > 4 a TV yields to an AV still in its own lane (offset 4 m). Screen labels
      and colours keep the setting's draw (scripts/render_episode.c_shown).
LT-11 firm yield braking (2026-12-04, lt_yield_brake = 3 m/s^2): a TV that takes the AV as leader applies the stronger
      of its IDM deceleration and -3 m/s^2, so it stops within ~2 m (v 3.5 m/s) of recognising the AV instead of
      creeping up to the stop line (IDM alone, whatever a_max / b, keeps driving to its virtual leader); once the AV is no
      longer its leader, plain IDM resumes.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from .config import EnvConfig
from .geometry import wrap
from .traffic import Traffic

ROTATION_DEG = 90.0                    # LT-01


def _dims(cfg: EnvConfig):
    lw = cfg.lane_width                # highway-env AbstractLane.DEFAULT_WIDTH = 4
    right_r = lw + 5.0
    left_r = right_r + lw
    outer = right_r + lw / 2
    return lw, right_r, left_r, outer


def make_intersection_network(cfg: EnvConfig):
    """highway_env IntersectionEnv._make_road with access_length = cfg.lt_access_length, rotated by ROTATION_DEG."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from highway_env.road.lane import CircularLane, LineType, StraightLane
        from highway_env.road.road import RoadNetwork
    lw, right_r, left_r, outer = _dims(cfg)
    access = cfg.lt_access_length
    net = RoadNetwork()
    n, c, s = LineType.NONE, LineType.CONTINUOUS, LineType.STRIPED
    for corner in range(4):
        angle = np.radians(90 * corner + ROTATION_DEG)
        priority = 3 if corner % 2 else 1
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        # incoming
        start, end = rot @ np.array([lw / 2, access + outer]), rot @ np.array([lw / 2, outer])
        net.add_lane("o" + str(corner), "ir" + str(corner),
                     StraightLane(start, end, line_types=[s, c], priority=priority, speed_limit=10.0))
        # right turn
        net.add_lane("ir" + str(corner), "il" + str((corner - 1) % 4),
                     CircularLane(rot @ np.array([outer, outer]), right_r, angle + np.radians(180),
                                  angle + np.radians(270), line_types=[n, c], priority=priority, speed_limit=10.0))
        # left turn
        net.add_lane("ir" + str(corner), "il" + str((corner + 1) % 4),
                     CircularLane(rot @ np.array([-left_r + lw / 2, left_r - lw / 2]), left_r, angle,
                                  angle + np.radians(-90), clockwise=False, line_types=[n, n],
                                  priority=priority - 1, speed_limit=10.0))
        # straight
        start, end = rot @ np.array([lw / 2, outer]), rot @ np.array([lw / 2, -outer])
        net.add_lane("ir" + str(corner), "il" + str((corner + 2) % 4),
                     StraightLane(start, end, line_types=[s, n], priority=priority, speed_limit=10.0))
        # exit
        start = rot @ np.flip([lw / 2, access + outer], axis=0)
        end = rot @ np.flip([lw / 2, outer], axis=0)
        net.add_lane("il" + str((corner - 1) % 4), "o" + str((corner - 1) % 4),
                     StraightLane(end, start, line_types=[n, c], priority=priority, speed_limit=10.0))
    return net


class IntersectionRoad:
    """Drivable region D (LT-06), AV route (LT-08), initial state (LT-05) and success (LT-07)."""

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        lw, right_r, _, outer = _dims(cfg)
        self.lw, self.outer, self.r_curb = lw, outer, right_r - lw / 2
        self.L = outer + cfg.lt_access_length                 # half length of each road
        assert abs(2 * self.L - cfg.road_end) < 1e-9, "LT-02: main road length must equal road_end"
        net = make_intersection_network(cfg)
        self.lanes = [net.get_lane(k) for k in (("o0", "ir0", 0), ("ir0", "il1", 0), ("il1", "o1", 0))]
        inc, _, ext = self.lanes
        tv_in = net.get_lane(("o2", "ir2", 0))
        assert np.allclose(inc.start, [-self.L, lw / 2]) and np.allclose(inc.end, [-outer, lw / 2])
        assert np.allclose(ext.start, [lw / 2, -outer]) and np.allclose(ext.end, [lw / 2, -self.L])
        assert np.allclose(tv_in.start, [self.L, -lw / 2]) and np.allclose(tv_in.end, [outer, -lw / 2])
        self.av_y, self.exit_x, self.tv_y = lw / 2, lw / 2, -lw / 2
        # LT-08 route: incoming lane -> straight into the junction to x = exit_x - R -> arc of radius R -> straight
        # to the exit lane -> exit lane (paper Fig. 4b; the stock left-turn lane, R = 13 m, cuts the corner)
        from highway_env.road.lane import CircularLane, StraightLane
        R = cfg.lt_turn_radius
        assert 0 < R <= outer + self.exit_x, "LT-08: turn radius must fit inside the junction"
        x0, y1 = self.exit_x - R, self.av_y - R
        route = [inc]
        if x0 > -outer + 1e-9:
            route.append(StraightLane([-outer, self.av_y], [x0, self.av_y]))
        route.append(CircularLane([x0, y1], R, np.radians(90), np.radians(0), clockwise=False))
        if y1 > -outer + 1e-9:
            route.append(StraightLane([self.exit_x, y1], [self.exit_x, -outer]))
        route.append(ext)
        self.route_lanes = route
        pts, hds = [], []
        for ln in route:
            for t in np.arange(0.0, ln.length, 0.05):
                pts.append(ln.position(t, 0)); hds.append(ln.heading_at(t))
        pts.append(ext.position(ext.length, 0)); hds.append(ext.heading_at(ext.length))
        self.route_xy, self.route_hd = np.array(pts), np.unwrap(np.array(hds))
        self.route_s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.route_xy, axis=0), axis=1))]

    # --- region membership -------------------------------------------------------------
    def inside(self, px, py):
        """Point(s) inside D (LT-06). Boundaries count as inside."""
        px, py = np.asarray(px, float), np.asarray(py, float)
        lw, o, L = self.lw, self.outer, self.L
        ok = (px >= -L) & (px <= -o) & (np.abs(py - self.av_y) <= lw / 2)            # AV incoming lane
        ok |= (py >= -L) & (py <= -o) & (np.abs(px - self.exit_x) <= lw / 2)         # AV exit lane
        box = (np.abs(px) <= o) & (np.abs(py) <= o)
        curb = (np.abs(px) - o) ** 2 + (np.abs(py) - o) ** 2 < self.r_curb ** 2
        return ok | (box & ~curb)

    def rect_corners(self, x, y, psi):
        cfg = self.cfg
        c, s = np.cos(psi), np.sin(psi)
        hl, hw = cfg.veh_length / 2, cfg.veh_width / 2
        loc = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
        return np.c_[x + loc[:, 0] * c - loc[:, 1] * s, y + loc[:, 0] * s + loc[:, 1] * c]

    def offroad(self, x, y, psi):
        cr = self.rect_corners(x, y, psi)
        return not bool(np.all(self.inside(cr[:, 0], cr[:, 1])))

    def in_target_lane(self, x, y, psi):
        cr = self.rect_corners(x, y, psi)
        return bool(np.all(np.abs(cr[:, 0] - self.exit_x) <= self.lw / 2))

    def success(self, av):
        cfg = self.cfg
        return (av[1] <= -(self.outer + cfg.goal_margin) and self.in_target_lane(av[0], av[1], av[2])
                and abs(float(wrap(av[2] + math.pi / 2))) <= math.radians(cfg.goal_heading_deg))

    def cache_key(self):
        return ["left_turn", self.L, self.outer, self.r_curb, self.lw, self.av_y, self.exit_x]

    # --- AV ---------------------------------------------------------------------------
    def av_initial(self):
        cfg = self.cfg
        return np.array([-self.outer - cfg.lt_av_start, self.av_y, 0.0, cfg.av_v0])

    def ref_dense(self):
        """LT-08: dense route centreline + headings for RefPath."""
        s_av = self.av_initial()[0] + self.L                  # route arc length at the AV start
        m = (self.route_s >= s_av - 20.0) & (self.route_s <= self.route_s[-1] - 10.0)
        return self.route_xy[m], self.route_hd[m]

    def fallback_steer(self, x, y, psi, v):
        """fb_mode "lane": pure pursuit on the AV route centreline (D-10 analogue)."""
        cfg = self.cfg
        ld = max(cfg.fb_ld_min, v * cfg.fb_ld_time)
        rx, ry = x - cfg.lr * np.cos(psi), y - cfg.lr * np.sin(psi)
        i = int(np.argmin((self.route_xy[:, 0] - rx) ** 2 + (self.route_xy[:, 1] - ry) ** 2))
        st = self.route_s[i] + ld
        tx, ty = np.interp(st, self.route_s, self.route_xy[:, 0]), np.interp(st, self.route_s, self.route_xy[:, 1])
        alpha = float(wrap(np.arctan2(ty - ry, tx - rx) - psi))
        return float(np.clip(np.arctan(2 * cfg.fb_wheelbase * np.sin(alpha) / ld), -cfg.ud_max, cfg.ud_max))


class LeftTurnTraffic(Traffic):
    """LT-03 / LT-04: TVs on the main road's top lane moving -x. self.x = arc length s, world x = L - s."""

    dpsi_ref = math.pi                 # LT-08: relative heading of oncoming TVs in [0, 2 pi)

    def __init__(self, cfg: EnvConfig, road: IntersectionRoad):
        super().__init__(cfg)
        self.x_east, self._lane_y = road.L, road.tv_y
        self.stop_x = road.outer + cfg.lt_stopline_offset  # LT-09: stop line on the TV lane (world x = 9)
        self.s_line = road.L - self.stop_x                 # same in the TV arc-length coordinate

    def reset(self, rngs, coop):
        """LT-10: cooperation range shifted by lt_c_offset (initial TVs and respawns)."""
        off = self.cfg.lt_c_offset
        super().reset(rngs, (coop[0] + off, coop[1] + off))

    def _yield_brake(self):
        """LT-11: firm braking once the AV is recognised (RB-01: per-TV factor)."""
        return self.cfg.lt_yield_brake * self.f[:, 5]

    def _before_line(self):
        return self.x <= self.s_line                                       # TV centre not past the stop line

    def _may_yield(self):
        """LT-09: a TV whose centre is past the stop line no longer yields to the AV (it drives through)."""
        return self._before_line() if self.cfg.lt_tv_stopline else True

    def _av_gap(self, av, dx_av):
        """LT-09: a TV yielding to the AV (centre necessarily before the stop line) brakes for a stopped virtual
        leader one vehicle length past the line: IDM rests L + s0 behind it, so the centre stops s0 = 2 m before the
        line, room for the ~1-1.5 m IDM overshoot of the 0.1 s held acceleration without the centre crossing it."""
        d, v = super()._av_gap(av, dx_av)
        if not self.cfg.lt_tv_stopline:
            return d, v
        s_obj = self.s_line + self.cfg.veh_length
        return np.minimum(d, s_obj - self.x), np.zeros_like(self.x)

    @property
    def lane_y(self):
        return self._lane_y

    @property
    def y(self):
        return np.full(len(self.x), self._lane_y)

    @property
    def psi(self):
        return np.full(len(self.x), math.pi)

    def av_long(self, av):
        return self.x_east - av[0]

    def pose(self):
        return self.x_east - self.x, self.y, self.psi
