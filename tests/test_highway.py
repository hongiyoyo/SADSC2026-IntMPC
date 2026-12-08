"""Multi-regime merge, scenario "highway" (intmpc/highway.py HW-01..HW-08)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from intmpc.config import highway_config  # noqa: E402
from intmpc.env import Geometry, eval_seed_seq, make_env, obs_dim  # noqa: E402
from intmpc.highway import HW_OBS_DIM, PATHS, s_eq  # noqa: E402

CFG = highway_config()


@pytest.fixture(scope="module")
def env():
    return make_env(CFG, "mixed", collision=False, geometry=Geometry(CFG))


def test_equilibrium_gap():
    assert abs(s_eq(CFG, 1.0) - 8.6) < 0.05 and abs(s_eq(CFG, 10.0) - 23.8) < 0.05 and abs(s_eq(CFG, 19.0) - 86.8) < 0.1


def test_traffic_law(env):
    env.reset(eval_seed_seq(1))
    tr = env.traffic
    assert CFG.hw_vtr[0] <= tr.v_tr <= CFG.hw_vtr[1]
    g = np.diff(tr.x)
    assert np.all(g >= tr.gap[0] - 1e-9) and np.all(g <= tr.gap[1] + 1e-9)
    assert np.allclose(tr.v, tr.v_tr) and np.all((tr.vstar >= 18) & (tr.vstar <= 22))
    assert tr.x[-1] < CFG.road_end and len(tr.x) == tr.n_target
    env.reset(eval_seed_seq(1), v_tr=19.0)                        # evaluation grid: fixed v_tr
    assert env.traffic.v_tr == 19.0 and np.isclose(np.mean(env.traffic.gap), s_eq(CFG, 19.0))


@pytest.mark.parametrize("v_tr,path", [(3.0, "C"), (10.0, "M"), (19.0, "F")])
def test_path_rule_and_action(env, v_tr, path):
    obs = env.reset(eval_seed_seq(0), v_tr=v_tr)
    assert obs.shape == (HW_OBS_DIM,) == (obs_dim(CFG),) and obs[5] == 1.0          # P0 one-hot
    v0 = max(v_tr, CFG.hw_v0_min)                                # HW-03 entry speed
    assert np.allclose(env.av, [CFG.hw_av_x, 8.0, 0.0, v0]) and env.v0 == v0
    x_half = CFG.merge_start + CFG.hw_decide_frac * CFG.merge_len
    while True:                                                   # HW-04: entry speed until the lane half
        obs, r, done, info = env.step(0.5)
        assert not done and np.isfinite(obs).all()
        if info["control"]:
            break
        assert env.path_id == "P0" and info["vref"] == pytest.approx(v0)
    assert env.record["t_decide"] > 0 and env.av[0] >= x_half - v0 * CFG.dt - 1e-6
    assert env.path_id == path == env.record["path"] and obs[5 + PATHS.index(path)] == 1.0 and obs[5] == 0.0
    assert info["vref"] == pytest.approx(min(0.5 * max(env.record["v_flow_decide"], 2.5), CFG.v_lim))
    for _ in range(5):
        obs, r, done, info = env.step(0.5)
        assert info["control"]
    assert env.path_id == path                                   # kept to the end of the episode


def test_success_needs_path(env):
    env.reset(eval_seed_seq(0), v_tr=10.0)
    assert not env._success(np.array([450.0, 4.0, 0.0, 10.0]))   # still on P0
    env.path_id = "C"                                            # bridge end 382: success from x = 400
    assert env._success(np.array([401.0, 4.0, 0.0, 10.0])) and not env._success(np.array([399.0, 4.0, 0.0, 10.0]))
