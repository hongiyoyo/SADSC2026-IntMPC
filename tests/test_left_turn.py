"""Unprotected left turn (paper VI-B2, intmpc/intersection.py LT-01..LT-08)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from intmpc.config import EnvConfig  # noqa: E402
from intmpc.env import Geometry, MergeEnv, eval_seed_seq  # noqa: E402
from intmpc.intersection import LeftTurnTraffic  # noqa: E402

CFG = EnvConfig(scenario="left_turn")


@pytest.fixture(scope="module")
def geo():
    return Geometry(CFG)


def test_geometry(geo):
    road, path = geo.road, geo.path
    assert (road.av_y, road.exit_x, road.tv_y, road.L) == (2.0, 2.0, -2.0, 230.0)
    assert abs(path.theta[0]) < 1e-9 and abs(path.theta[-1] + math.pi / 2) < 1e-9      # +x -> -y (left turn)
    arc = np.abs(path.kappa) > 0.03
    assert abs(np.median(np.abs(path.kappa[arc])) * CFG.lt_turn_radius - 1) < 0.03      # LT-08 arc radius (2 m waypoints)
    assert np.all(path.e_lo < 0) and np.all(path.e_hi > 0)                                # D-11 tables exist
    av = road.av_initial()
    lam0, _ = path.project(av[0], av[1])
    i = np.flatnonzero(path.yr <= road.tv_y)[0]                                           # TV lane centre crossing
    assert abs(path.xr[i] - 1.69) < 0.05 and abs(road.L - path.xr[i] - 228.3) < 0.1      # LT-02 (R = 6)
    assert abs(np.degrees(path.theta[i]) + 72) < 1.5                                      # steep crossing (Fig. 4b)
    assert abs(path.lam[i] - lam0 - 27.5) < 0.3                                           # LT-05
    assert not road.offroad(*av[:3])
    assert road.offroad(av[0], road.tv_y, 0.0)                                            # TV lane is not in D
    assert road.success(np.array([2.0, -30.0, -math.pi / 2, 3.0]))
    assert not road.success(np.array([2.0, -20.0, -math.pi / 2, 3.0]))                    # before y = -26
    assert not road.success(np.array([2.0, -30.0, -math.pi / 2 + 0.2, 3.0]))              # heading off


def _traffic(geo, x_world):
    tr = LeftTurnTraffic(CFG, geo.road)
    rngs = {k: np.random.default_rng(i) for i, k in enumerate(("pos", "speed", "q", "respawn"))}
    tr.reset(rngs, (0.0, 4.0))
    s = np.sort(geo.road.L - np.asarray(x_world, float))
    n = len(s)
    tr.x, tr.v, tr.vstar = s, np.full(n, 3.5), np.full(n, 3.5)
    tr.c, tr.ids, tr.latched = np.full(n, 3.0), np.arange(n), np.zeros(n, bool)
    tr.f = np.ones((n, tr.f.shape[1]))                      # RB-01: nominal driver parameters
    return tr


def test_pose_and_pidm(geo):
    tr = _traffic(geo, [40.0, 30.0, -20.0])                 # s ascending: x = 40, 30, -20 (TVs move -x)
    px, py, ps = tr.pose()
    assert np.allclose(px, [40.0, 30.0, -20.0]) and np.allclose(py, -2.0) and np.allclose(ps, math.pi)
    # AV waiting in its lane heading +x: |y_H| = 4 >= c -> no TV takes the AV as leader
    _, leader = tr.pidm(np.array([-12.0, 2.0, 0.0, 0.0]))
    assert not (leader == -2).any()
    # AV stopped on the TV lane centre at x = 0: only the nearest TV east of it (x = 30, before the stop line)
    # follows the AV; the TV at x = -20 has passed it
    _, leader = tr.pidm(np.array([0.0, -2.0, -math.pi / 2, 0.0]))
    assert leader.tolist()[1] == -2 and leader[0] != -2 and leader[2] != -2
    # leader / follower order in the main-road frame: ahead = west of the AV
    assert np.allclose(tr.long_offset(np.array([0.0, 0.0, 0.0, 0.0])), [-40.0, -30.0, 20.0])


def test_env_runs(geo):
    env = MergeEnv(CFG, "mixed", collision=True, geometry=geo)
    obs = env.reset(eval_seed_seq(0))
    assert obs.shape == (14,) and np.allclose(obs[:4], [-24.0, 2.0, 0.0, 3.5])
    for _ in range(20):
        obs, r, done, info = env.step(2.0)
        assert np.isfinite(obs).all() and np.isfinite(r)
        for base, m in ((4, 12), (8, 13)):                  # oncoming TVs: relative heading near pi, no +-pi flip
            if obs[m]:
                assert math.pi - 0.6 < obs[base + 2] < 1.5 * math.pi + 0.6
        if done:
            break


@pytest.mark.parametrize("stopline", [True, False])
def test_yielding_tv_stop_line(geo, stopline):
    """LT-09: a TV yielding to an AV inside the junction stops with its front at the junction entry (x = +11)."""
    import dataclasses
    cfg = dataclasses.replace(CFG, lt_tv_stopline=stopline, lt_yield_brake=0.0)   # stop line alone (LT-11 off)
    tr = LeftTurnTraffic(cfg, geo.road)
    rngs = {k: np.random.default_rng(i) for i, k in enumerate(("pos", "speed", "q", "respawn"))}
    tr.reset(rngs, (0.0, 4.0))
    tr.x, tr.v, tr.vstar = np.array([geo.road.L - 40.0]), np.array([3.5]), np.array([3.5])   # world x = 40
    tr.c, tr.ids, tr.latched = np.array([3.0]), np.array([0]), np.zeros(1, bool)
    tr.f = np.ones((1, tr.f.shape[1]))                      # RB-01: nominal driver parameters
    av = np.array([0.0, -1.0, -math.pi / 2, 0.0])                # stopped on the TV lane, 1 m from its centre
    xs = []
    for _ in range(300):
        a, leader = tr.pidm(av)
        assert leader[0] == -2
        for _ in range(cfg.n_sub):
            tr.substep(a, cfg.dt_sub)
        xs.append(tr.pose()[0][0])
    front_min = min(xs) - cfg.veh_length / 2                     # TVs move -x: front = centre - L/2
    if stopline:                                                 # centre stopped before the stop line (x = 9)
        assert min(xs) >= tr.stop_x and tr.v[0] < 0.01
    else:
        assert front_min < geo.road.outer - 1.0                  # without LT-09 it enters the junction


def test_tv_past_stop_line_drives_through(geo):
    """LT-09: a TV whose centre is past the stop line does not take the AV as leader."""
    stop_x = geo.road.outer + CFG.lt_stopline_offset
    tr = _traffic(geo, [stop_x - 1.0, 30.0])                      # TV 0 centre past the stop line, TV 1 before it
    _, leader = tr.pidm(np.array([0.0, -1.0, -math.pi / 2, 0.0]))
    order = np.argsort(tr.pose()[0])                              # world x ascending: [TV past line, TV before]
    may = np.broadcast_to(tr._may_yield(), tr.x.shape)
    assert not may[order[0]] and may[order[1]]
    assert leader[order[0]] != -2                                 # drives through


def test_cooperation_offset(geo):
    """LT-10: c_i ~ U(setting) + lt_c_offset."""
    tr = LeftTurnTraffic(CFG, geo.road)
    rngs = {k: np.random.default_rng(i) for i, k in enumerate(("pos", "speed", "q", "respawn"))}
    tr.reset(rngs, CFG.coop["mixed"])
    off = CFG.lt_c_offset
    assert np.all((tr.c >= off) & (tr.c <= 4.0 + off)) and tr.c.max() > 4.0
    assert (tr.cmin, tr.cmax) == (off, 4.0 + off)                  # respawns use the same range



def test_firm_yield_braking(geo):
    """LT-11: a TV recognising the AV 25 m before the stop line stops within v^2 / (2 b) + small of that point."""
    tr = _traffic(geo, [CFG.lt_stopline_offset + geo.road.outer + 25.0])
    x0 = tr.pose()[0][0]
    av = np.array([0.0, -1.0, -math.pi / 2, 0.0])
    amin = 0.0
    for _ in range(100):
        a, leader = tr.pidm(av)
        assert leader[0] == -2
        amin = min(amin, a[0])
        for _ in range(CFG.n_sub):
            tr.substep(a, CFG.dt_sub)
    travelled = x0 - tr.pose()[0][0]
    assert tr.v[0] == 0.0 and amin <= -CFG.lt_yield_brake + 1e-9
    assert travelled <= 3.5 ** 2 / (2 * CFG.lt_yield_brake) + 0.5


def test_left_turn_config():
    """LT-12: left-turn traffic preset used by train / evaluate / render / play."""
    from intmpc.config import env_config_for
    c = env_config_for("left_turn")
    assert (c.scenario, c.tv_gap, c.n_tv, c.lt_turn_radius) == ("left_turn", (12.0, 15.0), 25, 6.0)
    assert (c.lt_stopline_offset, c.lt_c_offset, c.lt_yield_brake) == (-2.0, 1.0, 3.0)
    assert env_config_for("merge").tv_gap == (7.0, 10.0) and env_config_for("merge").n_tv == 30
