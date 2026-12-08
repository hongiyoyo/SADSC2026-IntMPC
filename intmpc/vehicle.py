"""AV kinematic bicycle (§8), rectangle SAT collision (§11.2) and 3-disc geometry (§9.3, §11.2).

The same discrete model (input held, n_sub Forward Euler steps) is used by the simulator and
the MPCC (`bicycle_step` / `bicycle_step_sym`).
"""
from __future__ import annotations

import math

import numpy as np

from .config import EnvConfig


def slip(ud, cfg: EnvConfig):
    return math.atan(cfg.lr / (cfg.lf + cfg.lr) * math.tan(ud))


def bicycle_step(s, u, cfg: EnvConfig, clamp=True):
    """One control cycle. s = [x, y, psi, v], u = [ua, ud]. Position uses the pre-update speed.

    clamp=True (simulator) keeps 0 <= v <= v_lim after every sub-step; the MPCC enforces the
    same range as a state constraint instead.
    """
    x, y, psi, v = (float(t) for t in s)
    ua, ud = float(u[0]), float(u[1])
    beta = slip(ud, cfg)
    h = cfg.dt_sub
    for _ in range(cfg.n_sub):
        x, y, psi, v = (x + v * math.cos(psi + beta) * h, y + v * math.sin(psi + beta) * h,
                        psi + v / cfg.lr * math.sin(beta) * h, v + ua * h)
        if clamp:
            v = min(max(v, 0.0), cfg.v_lim)
    return np.array([x, y, psi, v])


def bicycle_substep(s, u, cfg: EnvConfig):
    """One Forward Euler sub-step (simulator, clamped), used when collisions are checked per sub-step."""
    x, y, psi, v = (float(t) for t in s)
    beta = slip(float(u[1]), cfg)
    h = cfg.dt_sub
    v_new = min(max(v + float(u[0]) * h, 0.0), cfg.v_lim)
    return np.array([x + v * math.cos(psi + beta) * h, y + v * math.sin(psi + beta) * h,
                     psi + v / cfg.lr * math.sin(beta) * h, v_new])


def bicycle_step_sym(s, u, cfg: EnvConfig):
    """CasADi version of one control cycle (no clamping). s: 4-vector, u: 2-vector."""
    import casadi as ca
    x, y, psi, v = s[0], s[1], s[2], s[3]
    beta = ca.atan(cfg.lr / (cfg.lf + cfg.lr) * ca.tan(u[1]))
    h = cfg.dt_sub
    for _ in range(cfg.n_sub):
        x, y, psi, v = (x + v * ca.cos(psi + beta) * h, y + v * ca.sin(psi + beta) * h,
                        psi + v / cfg.lr * ca.sin(beta) * h, v + u[0] * h)
    return ca.vertcat(x, y, psi, v)


# --- rectangles ------------------------------------------------------------------------------
def corners(x, y, psi, cfg: EnvConfig):
    """Corners of k rectangles: x, y, psi arrays (k,) -> (k, 4, 2)."""
    x, y, psi = np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(psi)
    hl, hw = cfg.veh_length / 2, cfg.veh_width / 2
    loc = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    c, s = np.cos(psi)[:, None], np.sin(psi)[:, None]
    return np.stack([x[:, None] + loc[:, 0] * c - loc[:, 1] * s,
                     y[:, None] + loc[:, 0] * s + loc[:, 1] * c], -1)


def sat_overlap(a, bs):
    """SAT for one rectangle a (4, 2) against k rectangles bs (k, 4, 2).

    Returns (k,) bool: True when they overlap or touch (§11.2: touching is a collision).
    """
    k = len(bs)
    if k == 0:
        return np.zeros(0, bool)
    ea = a[[1, 2]] - a[[0, 1]]                                   # 2 edge directions of a
    eb = bs[:, [1, 2]] - bs[:, [0, 1]]                           # (k, 2, 2)
    axes = np.concatenate([np.broadcast_to(ea, (k, 2, 2)), eb], 1)  # (k, 4, 2)
    pa = np.einsum("kad,cd->kac", axes, a)                       # (k, 4 axes, 4 corners)
    pb = np.einsum("kad,kcd->kac", axes, bs)
    separated = (pa.max(2) < pb.min(2)) | (pb.max(2) < pa.min(2))
    return ~separated.any(1)


def disc_centres(x, y, psi, cfg: EnvConfig):
    """3 disc centres along the heading: arrays (k,) -> (k, 3, 2)."""
    x, y, psi = np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(psi)
    off = np.asarray(cfg.disc_offsets)
    return np.stack([x[:, None] + off * np.cos(psi)[:, None],
                     y[:, None] + off * np.sin(psi)[:, None]], -1)


def min_disc_distance(av, tx, ty, tpsi, cfg: EnvConfig):
    """§11.2 d_min: min distance between the AV's and the TVs' disc centres."""
    if len(tx) == 0:
        return np.inf
    pa = disc_centres(av[0], av[1], av[2], cfg)[0]               # (3, 2)
    pt = disc_centres(tx, ty, tpsi, cfg)                         # (k, 3, 2)
    d = pt[:, :, None, :] - pa[None, None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).min())
