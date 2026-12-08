"""Unit tests for geometry, vehicle, traffic, MPCC, env and SAC. Run: .venv/Scripts/python -m pytest -q"""
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from intmpc.config import EnvConfig  # noqa: E402
from intmpc.env import Geometry, MergeEnv, eval_seed_seq  # noqa: E402
from intmpc.traffic import Traffic  # noqa: E402
from intmpc.vehicle import (bicycle_step, bicycle_step_sym, corners, min_disc_distance,  # noqa: E402
                            sat_overlap)

CFG = EnvConfig()


@pytest.fixture(scope="module")
def geo():
    return Geometry(CFG)


def rngs(seed):
    names = ("pos", "speed", "q", "respawn")
    return {k: np.random.default_rng(s) for k, s in zip(names, eval_seed_seq(seed).spawn(4))}


# --- geometry ------------------------------------------------------------------------------
def test_path_follows_lanes(geo):
    p, r = geo.path, geo.road
    seg = np.hypot(np.diff(p.xr), np.diff(p.yr))
    assert np.allclose(seg, CFG.lam_grid, atol=2e-3)                     # arc-length parameter
    on_ramp = p.xr <= CFG.ref_bridge[0] - 1
    assert np.allclose(p.yr[on_ramp], np.interp(p.xr[on_ramp], r.ramp_xy[:, 0], r.ramp_xy[:, 1]), atol=2e-3)
    on_main = p.xr >= CFG.ref_bridge[1] + 1
    assert np.allclose(p.yr[on_main], CFG.main_y, atol=1e-3)
    assert np.all(p.e_lo < 0) and np.all(p.e_hi > 0)


def test_disc_bounds_regions(geo):
    p = geo.path
    y_lo, y_hi = p.yr + p.e_lo * p.cos, p.yr + p.e_hi * p.cos
    after = p.xr >= CFG.merge_end + 0.5                                   # target lane only
    assert np.all(y_hi[after] <= CFG.main_y + 2 - CFG.r_disc + 1e-9)
    zone = (p.xr > CFG.merge_start + 2) & (p.xr < CFG.merge_end - 3)       # lane 1 U acceleration lane
    assert np.all(y_lo[zone] < 3.5) and np.all(y_hi[zone] > 8.5)
    # a disc whose rim passes the acceleration-lane end is not drivable
    ang = np.linspace(0, 2 * np.pi, 64)
    assert not geo.road.inside(CFG.merge_end - 0.5 + CFG.r_disc * np.cos(ang), 8 + CFG.r_disc * np.sin(ang)).all()


def test_projection(geo):
    p = geo.path
    for lam in (5.0, 80.0, 140.0, 170.0, 250.0):
        x, y, _ = p.at(lam)
        l2, ok = p.project(float(x), float(y), lam + 1.0)
        assert ok and abs(l2 - lam) < 1e-3
    lam, _ = p.project(250.0, 7.5)
    assert p.project(250.0, 7.5, lam + 6.0)[1] is False                 # minimum on the window edge


def test_offroad_and_start(geo):
    r = geo.road
    av = r.av_initial()
    assert not r.offroad(*av[:3])
    assert r.offroad(CFG.merge_end - 1.0, 8.0, 0.0)                                     # front past the lane end
    assert r.offroad(250.0, 0.0, 0.0)                                     # main lane 0 is not drivable
    assert not r.offroad(250.0, 6.0, 0.0)                                 # straddling lane 1 / acc. lane
    assert r.in_target_lane(330.0, 4.0, 0.0) and not r.in_target_lane(330.0, 5.5, 0.0)


# --- vehicle -------------------------------------------------------------------------------
def test_sat():
    a = corners(0.0, 0.0, 0.0, CFG)[0]
    b = corners(np.array([4.0, 5.0, 5.0 + 1e-6, 0.0]), np.array([0.0, 0.0, 0.0, 2.0]),
                np.zeros(4), CFG)
    assert sat_overlap(a, b).tolist() == [True, True, False, True]        # touching counts
    assert sat_overlap(a, corners(3.2, 2.2, math.pi / 4, CFG)).tolist() == [True]   # corner inside
    assert sat_overlap(a, corners(4.5, 3.0, math.pi / 4, CFG)).tolist() == [False]  # separated on u


def test_bicycle_numpy_equals_casadi():
    import casadi as ca
    s, u = np.array([1.0, 2.0, 0.3, 4.0]), np.array([0.7, -0.2])
    S, U = ca.SX.sym("s", 4), ca.SX.sym("u", 2)
    sym = np.asarray(ca.Function("f", [S, U], [bicycle_step_sym(S, U, CFG)])(s, u)).ravel()
    assert np.allclose(bicycle_step(s, u, CFG, clamp=False), sym, atol=1e-12)


def test_ellipse_is_conservative():
    """D-16: a disc centre on the enlarged ellipse never reaches the TV rectangle."""
    t = np.linspace(0, np.pi / 2, 100001)
    al = CFG.ell_a + CFG.r_disc + CFG.ell_delta
    be = CFG.ell_b + CFG.r_disc + CFG.ell_delta
    px, py = al * np.cos(t), be * np.sin(t)
    d = np.hypot(np.maximum(px - CFG.veh_length / 2, 0), np.maximum(py - CFG.veh_width / 2, 0))
    assert d.min() >= CFG.r_disc


def test_disc_distance():
    d = min_disc_distance(np.array([0.0, 0.0, 0.0, 0.0]), np.array([10.0]), np.array([0.0]), np.array([0.0]), CFG)
    assert abs(d - (10 - 10 / 3)) < 1e-9


# --- traffic -------------------------------------------------------------------------------
def test_traffic_reset_and_crn():
    t1, t2 = Traffic(CFG), Traffic(CFG)
    t1.reset(rngs(3), CFG.coop["cooperative"])
    t2.reset(rngs(3), CFG.coop["noncooperative"])
    assert len(t1.x) == CFG.n_tv and t1.x[0] == CFG.tv_first_x
    gaps = np.diff(t1.x)
    assert gaps.min() >= 7 and gaps.max() <= 10 and t1.x[-1] < CFG.road_end
    assert np.array_equal(t1.v, t1.vstar) and 3 <= t1.v.min() and t1.v.max() <= 4      # D-06
    assert np.array_equal(t1.x, t2.x) and np.array_equal(t1.q, t2.q)                   # CRN
    assert np.allclose(t1.c, 2 + 2 * t1.q) and np.allclose(t2.c, 2 * t2.q)


def test_pidm_leader_and_latch():
    t = Traffic(CFG)
    t.reset(rngs(0), (0.0, 4.0))
    t.c[:] = 3.0
    i = 20
    av = np.array([t.x[i] + 0.4 * (t.x[i + 1] - t.x[i]), 7.0, 0.0, 3.0])    # predicted |y_H| = 3
    _, leader = t.pidm(av)
    assert leader[i] == t.ids[i + 1]                                       # 3 < c fails -> TV
    t.c[:] = 3.5
    _, leader = t.pidm(av)
    assert leader[i] == -2 and leader[i - 1] == t.ids[i]                   # only the TV behind yields
    a, leader = t.pidm(np.array([0.0, 14.5, 0.0, 3.0]))
    assert leader[-1] == -1 and a[-1] == 0.0 and t.latched[-1]             # head TV: no leader, latched


def test_traffic_long_run_respawn():
    t = Traffic(CFG)
    t.reset(rngs(5), (0.0, 4.0))
    parked = np.array([180.0, 12.5, 0.0, 0.0])
    for k in range(600):
        a, _ = t.pidm(parked)
        for _ in range(CFG.n_sub):
            t.substep(a, CFG.dt_sub)
        t.end_of_cycle((k + 1) * CFG.dt)
        assert len(t.x) == CFG.n_tv and np.diff(t.x).min() > CFG.veh_length    # no TV overlap
    spawns = [e for e in t.events if e["type"] == "spawn" and e["t"] > 0]
    assert len(spawns) > 0 and t.order_fixes == 0


# --- MPCC + env ----------------------------------------------------------------------------
def test_mpcc_train_and_eval(geo):
    cfg = dataclasses.replace(CFG, solver_deadline=5.0)
    from intmpc.mpcc import MPCC
    s = geo.road.av_initial()
    lam, _ = geo.path.project(s[0], s[1])
    mp = MPCC(cfg, geo.path, collision=False)
    r = mp.solve(s, lam, 4.0)
    assert r.feasible and r.plan.shape == (CFG.horizon_n + 1, 5)
    U = mp.prev[0]
    for k in range(CFG.horizon_n):                                       # plan follows the model
        assert np.allclose(bicycle_step(r.plan[k, :4], U[:, k], cfg, clamp=False), r.plan[k + 1, :4],
                           atol=CFG.tol_dyn)
    mp = MPCC(cfg, geo.path, collision=True)
    ob = np.array([[s[0] + 9.0, s[1], s[2], 0.0]])                         # parked TV ahead on the ramp
    r = mp.solve(s, lam, 4.0, ob)
    assert r.feasible
    vals = [float(np.min(mp.coll_fun(st[:4], ob[0]))) for st in r.plan[1:]]
    assert min(vals) >= 1 + CFG.tol_coll
    U_prev = mp.prev[0].copy()
    r = mp.solve(s, lam, 4.0, np.array([[s[0] + 1.0, s[1], s[2], 0.0]]))
    assert not r.feasible and r.reason == "k0_collision"
    assert np.allclose(mp.prev[0][:, :-1], U_prev[:, 1:])                # D-22: shifted warm start kept
    assert np.allclose(mp.plan_tail(), U_prev[:, 1])                     # D-24: next input of the last plan
    mp = MPCC(dataclasses.replace(cfg, fb_warm_start=False), geo.path, collision=True)
    mp.solve(s, lam, 4.0, ob)
    mp.solve(s, lam, 4.0, np.array([[s[0] + 1.0, s[1], s[2], 0.0]]))
    assert mp.prev is None
    eps = 0.05                                                           # D-25: planning margin at k >= 2
    mp = MPCC(dataclasses.replace(cfg, coll_margin=eps), geo.path, collision=True)
    npc = 9 if CFG.coll_shape == "discs" else 3                          # constraints per TV and stage
    lb = mp.solver_for(2)["lbg"][-npc * 2 * CFG.horizon_n:]
    assert np.allclose(lb[:2 * npc], 1 + 2 * CFG.tol_coll) and np.allclose(lb[2 * npc:], 1 + eps)
    r = mp.solve(s, lam, 4.0, ob)                                        # bound is active at the horizon end
    assert r.feasible
    vals = [float(np.min(mp.coll_fun(st[:4], ob[0]))) for st in r.plan[2:]]
    assert 1 + eps - 1e-5 <= min(vals) < 1 + 2 * eps


def test_env_determinism_reward_obs(geo):
    e1 = MergeEnv(CFG, "mixed", collision=False, geometry=geo)
    o1 = e1.reset(eval_seed_seq(7))
    o2 = MergeEnv(CFG, "mixed", collision=False, geometry=geo).reset(eval_seed_seq(7))
    assert np.array_equal(o1, o2) and o1.shape == (14,)
    assert o1[12] == 1 and o1[13] == 1 and o1[4] > o1[8]                 # AV-frame: leader ahead of follower
    _, r, done, info = e1.step(3.0)
    expect = e1.av[3] + CFG.r_infeasible * info["infeasible"] + CFG.r_near * info["near"]
    assert not done and abs(r - expect) < 1e-9


def test_outcome_priority(geo):
    e = MergeEnv(CFG, "mixed", collision=False, geometry=geo)
    e.reset(eval_seed_seq(1))
    goal = np.array([CFG.x_goal + 5, CFG.main_y, 0.0, 3.0])
    assert e._check(goal) in ("success", "collision")
    e.traffic.x[0] = goal[0]                                              # TV on top of the AV
    e.traffic.x = np.sort(e.traffic.x)
    assert e._check(goal) == "collision"
    e.traffic.x[:] = np.linspace(0, 100, CFG.n_tv)
    assert e._check(goal) == "success"
    assert e._check(np.array([CFG.merge_end - 1.0, 8.0, 0.0, 1.0])) == "offroad"


# --- SAC -----------------------------------------------------------------------------------
def test_sac_logprob_and_update():
    import torch
    from torch.distributions import AffineTransform, Normal, TanhTransform, TransformedDistribution
    from intmpc.config import SACConfig
    from intmpc.sac import SAC, Replay
    torch.manual_seed(0)
    cfg = dataclasses.replace(SACConfig(), batch_size=64, hidden=32)
    ag = SAC(cfg, 14, 5.0)
    obs = torch.randn(256, 14)
    torch.manual_seed(1)
    v, logp = ag.actor.sample(obs)
    mu, log_std = ag.actor(obs)
    ref = TransformedDistribution(Normal(mu, log_std.exp()), [TanhTransform(), AffineTransform(2.5, 2.5)])
    inner = (v > 0.05) & (v < 4.95)
    assert torch.allclose(logp[inner], ref.log_prob(v)[inner], atol=1e-3)
    assert torch.allclose(ag.actor.deterministic(obs), 2.5 * (torch.tanh(mu) + 1))
    rb = Replay(100, 14, "cpu")
    for _ in range(30):
        rb.add(np.random.randn(7, 14), np.random.rand(7) * 5, np.random.randn(7), np.random.randn(7, 14),
               np.zeros(7))
    assert rb.n == 100
    t0 = [p.clone() for p in ag.target.parameters()]
    m = ag.update(rb.sample(64))
    assert all(np.isfinite(list(m.values())))
    assert any(not torch.equal(a, b) for a, b in zip(t0, ag.target.parameters()))
