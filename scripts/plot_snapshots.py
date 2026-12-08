"""Report snapshot figures (top-down, replayed episodes; deterministic ideal solver).

  fig_fault.pdf     dense merge collisions: (a) ours, mixed seed 15 (TV-caused), (b) RL-only, mixed seed 54 (at-fault)
  fig_fault_lt.pdf  left-turn collisions: (a) ours, mixed seed 12 (at-fault, both move), (b) RL-only, mixed seed 36
  fig_regime.pdf    multi-regime case study, ours, mixed seed 3: (a) v_tr = 2, (b) 10, (c) 19 m/s

  python scripts/plot_snapshots.py [--out reports]
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon  # noqa: E402

from intmpc.config import env_config_for  # noqa: E402
from intmpc.env import Geometry, eval_seed_seq, make_env  # noqa: E402
from intmpc.sac import Actor  # noqa: E402

MERGE_CKPT = ROOT / "weights/merge_actor_10M.pt"
LT_CKPT = ROOT / "weights/left_turn_ckpt_7M.pt"
HW_CKPT = ROOT / "weights/multiregime_actor_20M.pt"
OUT = ROOT / "reports"
EGO, HIT, TV, PATH = "#2a78d6", "#eb6834", "#a3a8ad", "#1baf7a"
ROAD, LINE = "#e6e7e9", "#ffffff"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 8, "legend.fontsize": 7})


def replay(scenario, ckpt, collision, setting, seed, v_tr=None, timeout=None):
    """Replay one evaluation episode; frames = (t, av, ids, px, py, psi) after every sub-step."""
    torch.set_num_threads(1)
    over = {"timeout": timeout} if timeout else {}
    cfg = env_config_for(scenario, **over)
    env = make_env(cfg, setting, collision=collision, geometry=Geometry(cfg))
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ac = ck.get("agent", ck)
    actor = Actor(**ac["actor_kwargs"])
    actor.load_state_dict(ac["actor"])
    actor.eval()
    tr, frames, orig = env.traffic, [], env._check

    def chk(av):
        px, py, ps = tr.pose()
        n = len(tr.ids)
        frames.append((env.t, av.copy(), tr.ids.copy(), np.broadcast_to(px, n).copy(),
                       np.broadcast_to(py, n).copy(), np.broadcast_to(ps, n).copy()))
        return orig(av)
    env._check = chk
    obs = env.reset(eval_seed_seq(seed), setting) if v_tr is None else env.reset(eval_seed_seq(seed), setting, v_tr=v_tr)
    done = False
    while not done:
        with torch.no_grad():
            obs, _, done, _ = env.step(float(actor.deterministic(torch.as_tensor(obs)[None])[0]))
    return env, frames, env.episode_record()


def corners(x, y, psi, L=5.0, W=2.0):
    c, s = np.cos(psi), np.sin(psi)
    loc = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    return np.c_[x + loc[:, 0] * c - loc[:, 1] * s, y + loc[:, 0] * s + loc[:, 1] * c]


def clip(subj, clipper):
    """Sutherland-Hodgman intersection of two convex polygons (contact region)."""
    def area(p):
        return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area(clipper) < 0:
        clipper = clipper[::-1]
    out = list(subj)
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        inside = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0  # noqa: E731
        inp, out = out, []
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            if inside(q) != inside(p):
                d1, d2 = q - p, b - a
                t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / (d1[0] * d2[1] - d1[1] * d2[0])
                out.append(p + t * d1)
            if inside(q):
                out.append(q)
        if not out:
            return np.zeros((0, 2))
    return np.array(out)


def draw_road(ax, road, cfg, x0, x1, y0, y1):
    xs, ys = np.linspace(x0, x1, 900), np.linspace(y0, y1, 240)
    X, Y = np.meshgrid(xs, ys)
    ax.contourf(X, Y, road.inside(X, Y).astype(float), levels=[0.5, 1.5], colors=[ROAD], zorder=0)
    a, b = max(x0, cfg.merge_start), min(x1, cfg.merge_start + cfg.merge_len)
    if a < b:                                                  # acceleration lane | main lane
        ax.plot([a, b], [cfg.main_y + cfg.lane_width / 2] * 2, ls=(0, (6, 6)), color=LINE, lw=1.2, zorder=1)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)                                        # highway-env screen frame: y down (ramp below)
    ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)


def box(ax, x, y, psi, color, fill=True, alpha=1.0, ls="-", z=3):
    ax.add_patch(Polygon(corners(x, y, psi), closed=True, fc=color if fill else "none", ec=color if not fill else "none",
                         lw=0.9, ls=ls, alpha=alpha, zorder=z))


def frame_at(frames, t):
    return frames[int(np.argmin([abs(f[0] - t) for f in frames]))]


def fault_figure(cases, name, height):
    """Two collision snapshots side by side at first contact, with the ego vehicle's and the colliding TV's poses
    1 s and 2 s earlier. Merge: window ending just past the colliding TV; left turn: window around the contact, with
    the ego reference path and the TV stop line."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, height))
    for ax, (sc, ck, coll, setting, seed, title) in zip(axes, cases):
        env, frames, rec = replay(sc, ck, coll, setting, seed)
        assert rec["outcome"] == "collision"
        tid = rec["collision"]["tv_id"]
        t_c, av, ids, px, py, ps = frames[-1]
        j = int(np.flatnonzero(ids == tid)[0])
        if sc == "merge":
            x1 = max(av[0] + 7.0, float(px[j]) + 4.0)          # keep the colliding TV in view
            x0, y0, y1 = x1 - 28.0, 1.5, 10.5
        else:
            cx, cy = (av[0] + px[j]) / 2, (av[1] + py[j]) / 2
            x0, x1, y0, y1 = cx - 14.0, cx + 14.0, cy - 5.5, cy + 5.5
        draw_road(ax, env.road, env.cfg, x0, x1, y0, y1)
        if sc == "left_turn":
            tr = env.traffic
            hw = env.cfg.lane_width / 2                        # TV lane (outside the ego's drivable region)
            ax.fill_between([x0, x1], tr.lane_y - hw, tr.lane_y + hw, color=ROAD, lw=0, zorder=0)
            ax.plot(env.path.xr, env.path.yr, color="#9a9fa5", lw=0.8, ls=(0, (3, 2)), zorder=1)
            ax.plot([tr.stop_x] * 2, [tr.lane_y - hw, tr.lane_y + hw], color="#555555", lw=1.2, zorder=1)
            ax.text(tr.stop_x, tr.lane_y - hw - 0.2, "stop line", ha="center", va="bottom", fontsize=6.5,
                    color="#555555", zorder=6)
        for back, al in ((2.0, 0.35), (1.0, 0.7)):             # earlier poses of the ego vehicle and the colliding TV
            _, a2, i2, x2, y2, p2 = frame_at(frames, t_c - back)
            box(ax, *a2[:3], EGO, fill=False, alpha=al, ls="--")
            if tid in i2:
                k = int(np.flatnonzero(i2 == tid)[0])
                box(ax, x2[k], y2[k], p2[k], HIT, fill=False, alpha=al, ls="--")
        for k in range(len(ids)):
            if x0 - 3 < px[k] < x1 + 3 and y0 - 3 < py[k] < y1 + 3:
                box(ax, px[k], py[k], ps[k], HIT if ids[k] == tid else TV, z=4)
        box(ax, *av[:3], EGO, z=5)
        poly = clip(corners(*av[:3]), corners(px[j], py[j], ps[j]))
        if len(poly):
            cx, cy = poly.mean(0)
            ax.plot(cx, cy, marker="*", ms=9, mfc="black", mec="white", mew=0.6, zorder=6)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left")
        if sc == "merge":
            ax.text(x1 - 0.3, 2.2, "traffic $\\rightarrow$", ha="right", va="top", fontsize=7, color="#555555", zorder=6)
        else:
            ax.text(x0 + 0.3, y0 + 0.3, "$\\leftarrow$ traffic", ha="left", va="top", fontsize=7, color="#555555", zorder=6)
        ax.set_xlabel("$x$ [m]")
    handles = [Patch(fc=EGO, label="ego vehicle"), Patch(fc=HIT, label="colliding TV"), Patch(fc=TV, label="other TVs"),
               Line2D([], [], color="#555555", ls="--", lw=0.9, label="1 s and 2 s before contact"),
               Line2D([], [], marker="*", color="none", mfc="black", mec="white", ms=9, label="first contact")]
    if cases[0][0] == "left_turn":
        handles.append(Line2D([], [], color="#9a9fa5", lw=0.8, ls=(0, (3, 2)), label="ego reference path"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.5)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_fault():
    fault_figure([("merge", MERGE_CKPT, True, "mixed", 15, "(a) Ours (mixed, seed 15): TV-caused"),
                  ("merge", MERGE_CKPT, False, "mixed", 54, "(b) RL-only (mixed, seed 54): at-fault")],
                 "fig_fault", 1.95)


def fig_fault_lt():
    fault_figure([("left_turn", LT_CKPT, True, "mixed", 12, "(a) Ours (mixed, seed 12): at-fault (both move)"),
                  ("left_turn", LT_CKPT, False, "mixed", 36, "(b) RL-only (mixed, seed 36): at-fault")],
                 "fig_fault_lt", 2.3)


def fig_regime():
    seed, setting = 3, "mixed"
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 3.25), sharex=True)
    for ax, v_tr, lab in zip(axes, (2.0, 10.0, 19.0), ("(a)", "(b)", "(c)")):
        env, frames, rec = replay("highway", HW_CKPT, True, setting, seed, v_tr=v_tr, timeout=90.0)
        assert rec["outcome"] == "success"
        cfg, geo = env.cfg, env.geo
        x0, x1 = 298.0, 412.0
        draw_road(ax, env.road, cfg, x0, x1, 1.5, 12.2)
        for name in ("F", "M", "C"):
            p = geo.paths[name]
            m = (p.xr >= x0) & (p.xr <= x1)
            chosen = name == rec["path"]
            ax.plot(p.xr[m], p.yr[m], color=PATH if chosen else "#9a9fa5", lw=1.4 if chosen else 0.8,
                    ls="-" if chosen else (0, (3, 2)), zorder=2)
            xs = dict(zip(("C", "M", "F"), (q[0] for q in cfg.hw_paths)))[name]
            ax.text(xs, 10.3, name, ha="center", va="top", fontsize=7, color=PATH if chosen else "#6b7075",
                    fontweight="bold" if chosen else "normal")
        traj = np.array([f[1][:2] for f in frames])
        m = traj[:, 0] >= x0
        ax.plot(traj[m, 0], traj[m, 1], color=EGO, lw=0.8, alpha=0.6, zorder=2)
        k_in = next(i for i, f in enumerate(frames) if f[1][1] <= cfg.main_y + cfg.lane_width / 2)
        t_in, av_in, ids, px, py, ps = frames[k_in]
        for k in range(len(ids)):
            if x0 - 3 < px[k] < x1 + 3:
                box(ax, px[k], py[k], ps[k], TV, z=4)
        for t, filled in ((rec["t_decide"], False), (t_in, True)):
            _, a, *_ = frame_at(frames, t)
            box(ax, *a[:3], EGO, fill=filled, alpha=1.0 if filled else 0.8, ls="-" if filled else "--", z=5)
        ax.set_aspect("equal")                             # true scale (a non-uniform scale shears rotated boxes)
        ax.set_title(f"{lab} $v_{{\\mathrm{{tr}}}}={v_tr:.0f}$ m/s, TV centre gaps {rec['gap'][0]:.0f}--{rec['gap'][1]:.0f} m: "
                     f"path {rec['path']} chosen at {rec['t_decide']:.1f} s, lane entry at {t_in:.1f} s, "
                     f"goal at {rec['t_end']:.1f} s", loc="left")
    axes[-1].set_xlabel("$x$ [m]")
    for ax in axes[:-1]:                                       # shared x axis: no axis line under the upper panels
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(bottom=False)
    handles = [Patch(fc=EGO, label="ego vehicle at lane entry"),
               Line2D([], [], color=EGO, ls="--", lw=0.9, label="ego at path choice"),
               Patch(fc=TV, label="TVs at lane entry"), Line2D([], [], color=PATH, lw=1.4, label="chosen path"),
               Line2D([], [], color="#9a9fa5", lw=0.8, ls=(0, (3, 2)), label="other paths")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.0)
    fig.savefig(OUT / "fig_regime.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_regime.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="report snapshot figures")
    ap.add_argument("--out", default=str(OUT), help="output folder (default: reports)")
    OUT = Path(ap.parse_args().out)
    OUT.mkdir(parents=True, exist_ok=True)
    fig_fault()
    fig_fault_lt()
    fig_regime()
