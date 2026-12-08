"""Play a scenario by hand: the keyboard replaces the policy. You only set the policy's action (v_ref; highway: g),
the MPCC steers and accelerates along the reference path exactly as during training / evaluation. If a person can
get through this way, the task is learnable with the same action interface.

  python scripts/play.py                                   # left turn, cooperative, seed 0, wide gaps U(12, 15), training
  python scripts/play.py --gap 7 10                        # paper gaps U(7, 10)
  python scripts/play.py --radius 8                        # left-turn path radius (game default 6 m = config)
  python scripts/play.py --setting mixed --seed 3 --collision          # evaluation condition (collision constraints on)
  python scripts/play.py --scenario merge --rate 5                     # merge, slower (5 control cycles per second)
  python scripts/play.py --cfg '{"lt_turn_radius": 4.5}' --record      # config override, save each round as a GIF

Keys: Up / W hold = accelerator (action rises), Down / S hold = brake (action falls), release = keep the action,
      Space = action 0, R = restart the same seed, N = next seed, P = pause, Esc = quit.
Screen: header = state and keys; the follower TV's P-IDM view is drawn (AV predicted at +H, its |y_H| < c_i boundary,
cyan = it takes the AV as leader / yields, orange = it ignores the AV). Every finished round is appended to
results/play_log.jsonl.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="left_turn", choices=["merge", "left_turn", "highway"])
    ap.add_argument("--setting", default="cooperative", choices=["cooperative", "mixed", "noncooperative"])
    ap.add_argument("--seed", type=int, default=0, help="evaluation seed (N moves to the next one)")
    ap.add_argument("--collision", action="store_true", help="MPCC collision constraints on (evaluation); default off (training)")
    ap.add_argument("--gap", type=float, nargs=2, default=[12.0, 15.0], metavar=("LO", "HI"),
                    help="TV centre gap U(LO, HI) [m] for merge / left turn (default wide 12 15; paper 7 10)")
    ap.add_argument("--cfg", default=None, help='EnvConfig overrides as JSON, e.g. \'{"lt_turn_radius": 4.5}\'')
    ap.add_argument("--rate", type=float, default=10.0, help="control cycles per second (10 = real time)")
    ap.add_argument("--pedal", type=float, default=None, help="action change per second while a pedal is held "
                    "(default: 1/2 of the action range per second)")
    ap.add_argument("--record", action="store_true", help="save each round as figures2/play_*.gif")
    ap.add_argument("--no-follower", action="store_true", help="do not draw the follower TV's P-IDM view")
    ap.add_argument("--n-tv", type=int, default=25, help="left turn: number of TVs (config 30). Placement starts at the "
                    "upstream end, so 25 = the 30-TV layout without its 5 lead TVs (those past the junction on the AV side)")
    ap.add_argument("--radius", type=float, default=6.0, help="left turn: reference-path arc radius [m] (config default 6; "
                    "below the AV's minimum turning radius 5.31 m the MPCC cannot follow it exactly)")
    ap.add_argument("--zoom", type=float, default=None, help="screen zoom (default: left turn 2, merge 1.3, highway 1)")
    ap.add_argument("--autotest", type=int, default=0, help="(check) run this many cycles with scripted keys, no window")
    a = ap.parse_args()
    if a.autotest:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    warnings.simplefilter("ignore")
    import pygame
    from render_episode import VIEW, Viewer
    from intmpc.config import env_config_for
    from intmpc.env import eval_seed_seq, make_env

    cfg = env_config_for(a.scenario)
    if a.scenario != "highway":                                           # highway: gaps follow v_tr (HW-02)
        cfg = dataclasses.replace(cfg, tv_gap=tuple(a.gap))
    if a.scenario == "left_turn":
        cfg = dataclasses.replace(cfg, lt_turn_radius=a.radius, n_tv=a.n_tv)
    if a.cfg:
        cfg = dataclasses.replace(cfg, **{k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(a.cfg).items()})
    env = make_env(cfg, a.setting, collision=a.collision)
    hw = a.scenario == "highway"
    act_max = cfg.hw_g_max if hw else cfg.vref_max
    pedal = a.pedal or act_max / 2
    vkw = dict(VIEW.get(a.scenario, {}))
    zoom = a.zoom or {"left_turn": 2.0, "merge": 1.3}.get(a.scenario, 1.0)
    vkw["scaling"] = vkw.get("scaling", 5.5) * zoom
    view = Viewer(cfg, offscreen=True, **vkw)
    log_path = ROOT / "results" / "play_log.jsonl"
    log_path.parent.mkdir(exist_ok=True)

    pygame.init()
    pygame.display.set_caption(f"IntMPC play: {a.scenario}")
    clock = pygame.time.Clock()
    big = pygame.font.Font(None, 56)
    screen = None
    seed = a.seed

    def reset(s):
        env.reset(eval_seed_seq(s), a.setting)
        act0 = 1.0 if hw else min(float(env.av[3]), act_max)          # start at the entry speed
        return act0, {"plan": None, "reason": "-", "outcome": None, "vref": act0}, 0.0, False, []

    act, info, ret, done, frames = reset(seed)
    paused, logged, quit_, n = False, False, False, 0
    cond = "ON (evaluation)" if a.collision else "OFF (training condition)"
    while not quit_:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                quit_ = True
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    quit_ = True
                elif ev.key == pygame.K_SPACE:
                    act = 0.0
                elif ev.key == pygame.K_p:
                    paused = not paused
                elif ev.key in (pygame.K_r, pygame.K_n):
                    seed += ev.key == pygame.K_n
                    act, info, ret, done, frames = reset(seed)
                    logged = False
        dt = 1.0 / a.rate
        if a.autotest:                                                    # scripted keys for a headless check
            keys_up, keys_down = n < 30, 60 <= n < 70
        else:
            k = pygame.key.get_pressed()
            keys_up, keys_down = k[pygame.K_UP] or k[pygame.K_w], k[pygame.K_DOWN] or k[pygame.K_s]
        if not paused and not done:
            act = float(np.clip(act + pedal * dt * (keys_up - keys_down), 0.0, act_max))
            _, r, done, info = env.step(act)
            ret += r
        vref = info.get("vref", act)
        name = "g" if hw else "v_ref"
        gap = ("" if hw else f"  TV gap U({cfg.tv_gap[0]:g}, {cfg.tv_gap[1]:g}) m")             + (f"  path R {cfg.lt_turn_radius:g} m  {cfg.n_tv} TVs" if a.scenario == "left_turn" else "")
        lines = [f"{a.scenario}  {a.setting}  seed {seed}{gap}  collision constraints {cond}  |  Up/W accelerator  Down/S brake  "
                 f"Space stop  R restart  N next seed  P pause  Esc quit",
                 f"t={env.t:5.1f}s  v={env.av[3]:.2f} m/s  {name}={act:.2f} (max {act_max:g})"
                 + (f" -> v_ref={vref:.2f}" if hw else "") + f"  return {ret:.1f}  MPCC: {info['reason']}  "
                 f"outcome: {info['outcome'] or ('PAUSED' if paused else '-')}"]
        img = view.frame(env, lines, info.get("plan"), follower=not a.no_follower)
        if a.record and not paused and (not frames or not done or not logged):
            frames.append(img)
        if screen is None:
            screen = pygame.display.set_mode(img.size)
        screen.blit(pygame.image.fromstring(img.tobytes(), img.size, img.mode), (0, 0))
        if done:
            col = (40, 200, 90) if info["outcome"] == "success" else (230, 60, 60)
            txt = big.render(f"{info['outcome'].upper()}  t={env.t:.1f}s   R: again   N: next seed", True, col)
            screen.blit(txt, txt.get_rect(center=(img.size[0] // 2, img.size[1] - 40)))
            if not logged:
                rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "scenario": a.scenario, "setting": a.setting,
                       "seed": seed, "collision": a.collision, "cfg": a.cfg, "outcome": info["outcome"],
                       "t_end": env.t, "return": ret, "autotest": bool(a.autotest)}
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"seed {seed}: {info['outcome']} t={env.t:.1f}s return {ret:.1f}", flush=True)
                if a.record and frames:
                    out = ROOT / "figures2" / f"play_{a.scenario}_{a.setting}_seed{seed}_{info['outcome']}.gif"
                    frames[0].save(out, save_all=True, append_images=frames[1:] + [frames[-1]] * 10,
                                   duration=int(1000 / a.rate), loop=0)
                    print(f"saved {out}", flush=True)
                logged = True
        pygame.display.flip()
        n += 1
        if a.autotest and (n >= a.autotest or (done and logged)):
            print(f"autotest: {n} cycles, t={env.t:.1f}s, action {act:.2f}, outcome {info['outcome']}", flush=True)
            break
        clock.tick(a.rate if not a.autotest else 0)
    pygame.quit()


if __name__ == "__main__":
    main()
