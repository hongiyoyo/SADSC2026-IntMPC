"""Render one episode as a GIF with the highway-env viewer.

AV: yellow, MPCC plan: light blue dots, reference path: pink line. TVs: red (c=0) -> green (c=4), label =
round(25 c) (0..100 as in the paper's Fig. 4).

  python scripts/render_episode.py --vref 2.0 --setting mixed            # random seed
  python scripts/render_episode.py --ckpt runs/k1/actor.pt --seed 3       # learned policy
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import types
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from intmpc.config import EnvConfig  # noqa: E402
from intmpc.env import eval_seed_seq, make_env  # noqa: E402

AV_COLOR = (255, 215, 0)
PLAN_COLOR = (90, 170, 255)
PATH_COLOR = (255, 80, 200)


ELL_OK = (235, 235, 235)        # collision ellipse, all AV discs outside
ELL_BAD = (255, 40, 40)         # some AV disc centre inside (k=0 check fails -> fallback)
YIELD_COLOR = (0, 230, 255)      # follower takes the AV as leader
IGNORE_COLOR = (255, 120, 0)     # follower ignores the AV


def c_shown(cfg, c):
    """Cooperation shown on screen (labels 25 c, colours): the setting's draw, i.e. without LT-10's lt_c_offset."""
    return c - cfg.lt_c_offset if cfg.scenario == "left_turn" else c


def coop_color(c):
    f = float(np.clip(c / 4.0, 0, 1))
    return (int(220 * (1 - f) + 30 * f), int(40 * (1 - f) + 170 * f), 40)


def follower_info(env):
    """P-IDM view of the AV's follower (nearest TV behind the AV in the TVs' direction of travel): CV prediction of
    the AV at t + pidm_horizon and whether |y_pred - lane_y| < c_i, i.e. the follower takes the AV as leader (Def. 3).
    Main road along x in every scenario (merge: TVs move +x, left turn: -x)."""
    cfg, tr, av = env.cfg, env.traffic, env.av
    ds = tr.long_offset(av)
    idx = np.flatnonzero(ds <= 0)
    if len(idx) == 0:
        return None
    i = int(idx[np.argmax(ds[idx])])
    px, py, ps = tr.pose()
    h = cfg.pidm_horizon * float(tr.f[i, 4])                                   # RB-01: this TV's horizon
    xp, yp = av[0] + h * av[3] * np.cos(av[2]), av[1] + h * av[3] * np.sin(av[2])
    off = yp - tr.lane_y
    may = bool(np.broadcast_to(tr._may_yield(), tr.x.shape)[i])                 # LT-09: past the stop line -> passes
    within = abs(off) < tr.c[i]
    yes = bool(within and may and not tr.latched[i])
    text = (f"follower TV coop {round(25 * c_shown(cfg, tr.c[i]))} (id {int(tr.ids[i])}): AV predicted at +{h:g}s y={yp:.2f}, "
            f"offset {abs(off):.2f} m {'<' if within else '>='} c={tr.c[i]:.2f} m -> "
            + ("AV = leader (yields)" if yes else ("past the stop line: drives through" if within and not may else "ignores AV")))
    return dict(x=float(px[i]), y=float(py[i]), tpsi=float(ps[i]), lane_y=float(tr.lane_y), c=float(tr.c[i]),
                xp=float(xp), yp=float(yp), psi=float(av[2]), side=1.0 if av[1] >= tr.lane_y else -1.0, yes=yes, text=text,
                stop_x=getattr(tr, "stop_x", None) if getattr(cfg, "lt_tv_stopline", False) else None)   # LT-09


def ellipse_info(env):
    """§9.3 collision ellipses of the TVs the MPCC considers (same selection as MergeEnv.step) at the current
    state: per TV the min ellipse value over the 3 AV discs (< 1 = violated) and the true body gap."""
    from intmpc.vehicle import corners, sat_overlap
    cfg, tr, av = env.cfg, env.traffic, env.av
    al, be = cfg.ell_alpha, cfg.ell_beta
    tx, ty, tp = tr.pose()
    d = np.hypot(tx - av[0], ty - av[1])
    near = np.flatnonzero(d <= cfg.obs_radius)
    near = near[np.argsort(d[near], kind="stable")][:cfg.max_obstacles]
    discs = [(av[0] + o * np.cos(av[2]), av[1] + o * np.sin(av[2])) for o in cfg.disc_offsets]
    A = corners(av[0], av[1], av[2], cfg)[0]

    def seg(p, a, b):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
        return float(np.linalg.norm(p - (a + t * ab)))

    out = []
    for i in near:
        co, so = np.cos(tp[i]), np.sin(tp[i])
        g = min(((co * (dx - tx[i]) + so * (dy - ty[i])) / al) ** 2
                + ((-so * (dx - tx[i]) + co * (dy - ty[i])) / be) ** 2 for dx, dy in discs)
        B = corners(tx[i], ty[i], tp[i], cfg)[0]
        gap = 0.0 if sat_overlap(A, B[None])[0] else min(
            seg(P[k], Q[j], Q[(j + 1) % 4]) for P, Q in ((A, B), (B, A)) for k in range(4) for j in range(4))
        out.append(dict(x=float(tx[i]), y=float(ty[i]), psi=float(tp[i]), g=float(g), gap=gap,
                        id=int(tr.ids[i]), bad=bool(g < 1 + cfg.tol_coll)))
    return dict(al=al, be=be, discs=discs, tvs=out)


class Viewer:
    def __init__(self, cfg: EnvConfig, width=1200, height=230, scaling=5.5, offscreen=False):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import gymnasium as gym
            import highway_env  # noqa: F401
            lt = cfg.scenario == "left_turn"
            self.env = gym.make("intersection-v0" if lt else "merge-v0", render_mode="rgb_array",
                                config={"screen_width": width, "screen_height": height, "offscreen_rendering": offscreen,
                                        "scaling": scaling, "centering_position": [0.5, 0.5]})
            self.env.reset(seed=0)
        from highway_env.road.road import Road as HERoad
        from highway_env.vehicle.kinematics import Vehicle
        from highway_env.vehicle.objects import Obstacle
        self.Vehicle = Vehicle
        self.base = self.env.unwrapped
        if lt:
            from intmpc.intersection import make_intersection_network
            road = HERoad(network=make_intersection_network(cfg), np_random=self.base.np_random, record_history=False)
            self.center = np.array([0.0, -8.0])
        else:
            from intmpc.geometry import make_network
            net, end = make_network(cfg)                           # D-19 road, not stock merge-v0
            road = HERoad(network=net, np_random=self.base.np_random, record_history=False)
            road.objects.append(Obstacle(road, end))
            self.center = np.array([430.0, 7.0] if cfg.scenario == "highway" else [cfg.merge_end + 5.0, 7.0])
        self.base.road = road

    def frame(self, env: MergeEnv, lines, plan=None, follower=False, ellipse=False):
        from PIL import Image, ImageDraw, ImageFont
        road, tr = self.base.road, env.traffic
        fol = follower_info(env) if follower else None
        if fol is not None:
            lines = lines + [fol["text"]]
        ell = ellipse_info(env) if ellipse else None
        if ell is not None:
            t = (f"collision ellipse alpha={ell['al']:.2f} beta={ell['be']:.2f} (disc r={env.cfg.r_disc:.2f} in AV, "
                 f"{len(ell['tvs'])} TVs within {env.cfg.obs_radius:g} m)")
            if ell["tvs"]:
                w = min(ell["tvs"], key=lambda e: e["g"])
                t += (f"   closest: g={w['g']:.2f} ({'VIOLATED -> k0 fallback' if w['bad'] else 'ok'}), "
                      f"true body gap {w['gap']:.2f} m")
            lines = lines + [t]
        ego = self.Vehicle(road, env.av[:2].copy(), float(env.av[2]), float(env.av[3]))
        ego.color = AV_COLOR
        tvs = []
        tx, ty, tp = tr.pose()
        for x, y, p, c in zip(tx, ty, tp, c_shown(env.cfg, tr.c)):
            v = self.Vehicle(road, np.array([x, y]), float(p), 0.0)
            v.color = coop_color(c)
            tvs.append(v)
        road.vehicles[:] = [ego] + tvs
        self.base.vehicle = ego
        self.env.render()                                          # creates the viewer
        self.base.viewer.enabled = True                            # highway-env disables drawing under SDL "dummy"
        self.base.viewer.observer_vehicle = types.SimpleNamespace(position=self.center)
        scene = Image.fromarray(self.env.render())
        surf = self.base.viewer.sim_surface
        head = 18 * len(lines) + 6
        img = Image.new("RGB", (scene.width, scene.height + head), "white")
        img.paste(scene, (0, head))
        draw = ImageDraw.Draw(img)
        font, small = ImageFont.load_default(size=13), ImageFont.load_default(size=10)
        for i, t in enumerate(lines):
            draw.text((6, 3 + 18 * i), t, fill="black", font=font)
        path = [surf.pos2pix(x, y) for x, y in zip(env.path.xr[::4], env.path.yr[::4])]   # 1 m steps
        draw.line([(px, py + head) for px, py in path], fill=PATH_COLOR, width=1)
        for x, y, c in zip(tx, ty, c_shown(env.cfg, tr.c)):
            px, py = surf.pos2pix(x, y)
            if 0 <= px < scene.width and 0 <= py < scene.height:
                draw.text((px - 6, py + head - 6), f"{round(25 * c)}", fill="white", font=small)
        if plan is not None:
            for x, y in plan[:, :2]:
                px, py = surf.pos2pix(x, y)
                draw.ellipse((px - 2, py + head - 2, px + 2, py + head + 2), fill=PLAN_COLOR)
        if fol is not None:
            self._draw_follower(draw, surf, env, fol, head, font)
        if ell is not None:
            self._draw_ellipses(draw, surf, env, ell, head)
        return img

    @staticmethod
    def _draw_ellipses(draw, surf, env, ell, head):
        def pix(x, y):
            px, py = surf.pos2pix(x, y)
            return px, py + head

        th = np.linspace(0, 2 * np.pi, 73)
        for e in sorted(ell["tvs"], key=lambda e: e["bad"]):          # violated on top
            c, s = np.cos(e["psi"]), np.sin(e["psi"])
            ax, by = ell["al"] * np.cos(th), ell["be"] * np.sin(th)
            pts = [pix(e["x"] + c * a - s * b, e["y"] + s * a + c * b) for a, b in zip(ax, by)]
            draw.line(pts, fill=ELL_BAD if e["bad"] else ELL_OK, width=2 if e["bad"] else 1)
        r = env.cfg.r_disc
        for x, y in ell["discs"]:                                     # AV discs: circle + centre
            draw.line([pix(x + r * np.cos(t), y + r * np.sin(t)) for t in th], fill=AV_COLOR, width=1)
            cx, cy = pix(x, y)
            draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=(0, 0, 0))

    @staticmethod
    def _draw_follower(draw, surf, env, fol, head, font):
        cfg = env.cfg
        col = YIELD_COLOR if fol["yes"] else IGNORE_COLOR

        def pix(x, y):
            px, py = surf.pos2pix(x, y)
            return px, py + head

        def box(x, y, psi, length, width):
            c, s = np.cos(psi), np.sin(psi)
            pts = [(+length / 2, +width / 2), (+length / 2, -width / 2), (-length / 2, -width / 2), (-length / 2, +width / 2)]
            return [pix(x + c * a - s * b, y + s * a + c * b) for a, b in pts]

        fx, fy, ly0 = fol["x"], fol["y"], fol["lane_y"]
        if fol.get("stop_x") is not None:                         # LT-09 stop line of a yielding TV
            sx = fol["stop_x"]
            draw.line([pix(sx, ly0 - cfg.lane_width / 2), pix(sx, ly0 + cfg.lane_width / 2)],
                      fill=YIELD_COLOR if fol["yes"] else (235, 235, 235), width=4 if fol["yes"] else 1)
        x_lo = min(fx, fol["xp"], env.av[0]) - 3.0
        x_hi = max(fx, fol["xp"], env.av[0]) + 3.0
        for k, y_thr in enumerate((ly0 + fol["side"] * fol["c"], ly0 - fol["side"] * fol["c"])):   # |y_H - lane| < c
            for xa in np.arange(x_lo, x_hi, 1.6):              # dashed: threshold, not a lane marking
                draw.line([pix(xa, y_thr), pix(min(xa + 0.9, x_hi), y_thr)], fill=col, width=2 if k == 0 else 1)
        tx, ty = pix(x_hi + 0.5, ly0 + fol["side"] * fol["c"])
        draw.text((tx, ty - 7), f"c={fol['c']:.1f}m", fill=col, font=font)
        draw.line([pix(env.av[0], env.av[1]), pix(fol["xp"], fol["yp"])], fill=col, width=1)
        draw.line([pix(fx, fy), pix(fol["xp"], fol["yp"])], fill=col, width=2)
        draw.polygon(box(fx, fy, fol["tpsi"], cfg.veh_length + 1.2, cfg.veh_width + 1.2), outline=col, width=3)
        lx, ly = pix(fx, fy - cfg.veh_width / 2 - 0.8)
        draw.text((lx - 4, ly - 15), "F", fill=col, font=font)
        draw.polygon(box(fol["xp"], fol["yp"], fol["psi"], cfg.veh_length, cfg.veh_width), outline=col, width=3)
        cx, cy = pix(fol["xp"], fol["yp"])
        draw.line([(cx - 5, cy), (cx + 5, cy)], fill=col, width=2)
        draw.line([(cx, cy - 5), (cx, cy + 5)], fill=col, width=2)


VIEW = {"left_turn": {"width": 1000, "height": 520}, "highway": {"width": 1600, "scaling": 3.4}}   # Viewer per scenario


def render_replay(traj, out, skip=2):
    """GIF of an episode recorded by scripts/train.py (dict with cfg, title and per-cycle frames). Runs in a
    separate process during training. Without a display (Linux servers) SDL uses the "dummy" video driver;
    drawing is offscreen in both cases (Viewer.frame re-enables highway-env's viewer under "dummy")."""
    import os
    if os.name != "nt" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    from intmpc.env import Geometry
    cfg, frames = traj["cfg"], traj["frames"]
    geo = Geometry(cfg)
    paths = getattr(geo, "paths", {None: geo.path})                 # highway: path library, frame["path"] = id
    view = Viewer(cfg, offscreen=True, **VIEW.get(cfg.scenario, {}))
    images, last = [], len(frames) - 1
    for k, fr in enumerate(frames):
        if k % skip and k != last:
            continue
        tr = types.SimpleNamespace(pose=lambda fr=fr: (fr["tx"], fr["ty"], fr["tp"]), c=fr["c"])
        env = types.SimpleNamespace(cfg=cfg, av=fr["av"], path=paths.get(fr.get("path"), geo.path), traffic=tr)
        av = fr["av"]
        lines = [traj["title"],
                 f"t={fr['t']:5.1f}s  v={av[3]:.2f} m/s  " + (f"v_ref={fr['vref']:.2f}  " if fr["vref"] is not None else "")
                 + f"x={av[0]:.1f}  y={av[1]:.1f}  MPCC: {fr['reason']}  outcome: {fr['outcome'] or '-'}"]
        images.append(view.frame(env, lines, fr["plan"]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:] + [images[-1]] * 10, duration=int(100 * skip), loop=0)
    return str(out)


def load_policy(path, scenario="merge"):
    """Deterministic policy from actor.pt or ckpt_*.pt / final.pt / latest.pt (scenario must match training)."""
    import torch
    from intmpc.sac import Actor
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sc = ck.get("meta", {}).get("scenario", "merge")
    assert sc == scenario, f"{path} was trained on scenario {sc!r}: add --scenario {sc}"
    ac = ck.get("agent", ck)
    actor = Actor(**ac["actor_kwargs"])
    actor.load_state_dict(ac["actor"])
    actor.eval()
    return lambda obs: float(actor.deterministic(torch.as_tensor(obs)[None])[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="evaluation seed (default: random)")
    ap.add_argument("--setting", default="mixed", choices=["cooperative", "mixed", "noncooperative"])
    ap.add_argument("--vref", type=float, default=2.0, help="constant v_ref when no --ckpt (highway: g = v_ref / v_base)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--train-mode", action="store_true", help="MPCC without collision constraints")
    ap.add_argument("--deadline", type=float, default=None, help="override solver deadline [s]")
    ap.add_argument("--qv", type=float, default=None, help="override MPCC velocity weight q_v")
    ap.add_argument("--cfg", default=None, help='EnvConfig overrides as JSON, e.g. \'{"idm_s0": 3.0}\'')
    ap.add_argument("--scenario", default="merge", choices=["merge", "left_turn", "highway"], help="paper VI-B1 / VI-B2 / multi-regime merge")
    ap.add_argument("--skip", type=int, default=1, help="render every n-th step")
    ap.add_argument("--scale", type=float, default=5.5, help="pixels per metre")
    ap.add_argument("--follower", action="store_true", help="draw the follower's P-IDM prediction of the AV")
    ap.add_argument("--ellipse", action="store_true", help="draw the collision ellipses of the considered TVs and the AV discs")
    ap.add_argument("--vtr", type=float, default=None, help="highway: traffic speed of the episode (as in evaluate.py --vtr)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else int(np.random.SeedSequence().entropy % 1_000_000)
    from intmpc.config import env_config_for
    cfg = env_config_for(a.scenario)
    if a.deadline is not None:
        cfg = dataclasses.replace(cfg, solver_deadline=a.deadline)
    if a.qv is not None:
        cfg = dataclasses.replace(cfg, q_v=a.qv)
    if a.cfg:
        ovr = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(a.cfg).items()}
        cfg = dataclasses.replace(cfg, **ovr)
    env = make_env(cfg, a.setting, collision=not a.train_mode)
    policy = load_policy(a.ckpt, a.scenario) if a.ckpt else (lambda obs: a.vref)
    obs = env.reset(eval_seed_seq(seed)) if a.vtr is None else env.reset(eval_seed_seq(seed), v_tr=a.vtr)
    view = Viewer(cfg, offscreen=True, **{"scaling": a.scale, **VIEW.get(a.scenario, {})})   # no window: a pygame
    # window event could close the highway-env viewer mid-episode
    frames, info, done = [], {"plan": None, "reason": "-", "outcome": None}, False
    mode = "eval (collision constraints on)" if not a.train_mode else "train (collision constraints off)"
    while True:
        act = None if done else policy(obs)                        # v_ref used for the next cycle
        if env.steps % a.skip == 0 or done:
            lines = [f"{a.scenario}  seed {seed}  {a.setting}  MPCC {mode}  deadline {cfg.solver_deadline:.2f}s  "
                     + (f"policy {Path(a.ckpt).parent.name}/{Path(a.ckpt).name}" if a.ckpt else f"{'g' if a.scenario == 'highway' else 'v_ref'}={a.vref:g} const")
                     + f"  q_v={cfg.q_v:g}  s0={cfg.idm_s0:g}"
                     + ("" if a.scenario == "highway" else f"  tv_gap={cfg.tv_gap[0]:g}-{cfg.tv_gap[1]:g}")
                     + f"  P-IDM H={cfg.pidm_horizon:g}s"
                     + (f"  ellipse override a={cfg.ell_alpha:.2f} b={cfg.ell_beta:.2f}" if cfg.ell_alpha_ovr or cfg.ell_beta_ovr else ""),
                     f"t={env.t:5.1f}s  v={env.av[3]:.2f} m/s  " + (f"{'g' if a.scenario == 'highway' else 'v_ref'}={act:.2f}  " if act is not None else "")
                     + f"x={env.av[0]:.1f}  "
                     f"MPCC: {info['reason']}  outcome: {info['outcome'] or '-'}"]
            if a.scenario == "highway":                       # HW: traffic state, chosen path, v_ref = g v_base
                rec = env.record
                lines.insert(1, f"v_tr {rec['v_tr']:.1f} m/s (TV gaps {rec['gap'][0]:.1f}-{rec['gap'][1]:.1f} m, {rec['n_tv']} TVs)  "
                                f"path {env.path_id}" + (f" chosen at t={rec['t_decide']:.1f}s from v_flow {rec['v_flow_decide']:.1f}" if rec['path'] else " (P0 at entry speed until the lane half x=307.5)")
                                + f"  v_flow {env.v_flow:.1f}  v_base {env.v_base:.1f}" + (f"  g {act:.2f} -> v_ref {env._to_vref(act):.1f}" if act is not None else ""))
            frames.append(view.frame(env, lines, info["plan"], follower=a.follower, ellipse=a.ellipse))
        if done:
            break
        obs, r, done, info = env.step(act)
    tag = (Path(a.ckpt).stem if a.ckpt else f"vref{a.vref:g}") + f"_qv{cfg.q_v:g}"
    pre = "lt_" if a.scenario == "left_turn" else ""
    out = Path(a.out or f"figures/{pre}episode_{a.setting}_seed{seed}_{tag}.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:] + [frames[-1]] * 10,
                   duration=int(100 * a.skip), loop=0)
    rec = env.episode_record()
    print(f"{out}  outcome={rec['outcome']}  t_end={rec['t_end']:.1f}s  mpcc={rec['mpcc']['reasons']}")


if __name__ == "__main__":
    main()
