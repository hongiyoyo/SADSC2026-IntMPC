"""SAC training of the v_ref policy (§6, U-17): Mixed traffic, MPCC without collision constraints.

  python scripts/train.py --K 1 --out runs/k1                    # full run (20M transitions)
  python scripts/train.py --K 2 --out runs/k2
  python scripts/train.py --K 1 --out runs/smoke --total 20000   # smoke test
  python scripts/train.py --K 1 --out runs/k1 --resume           # continue from runs/k1/latest.pt
  python scripts/train.py --K 2 --out runs/lt_k2 --scenario left_turn   # unprotected left turn (paper VI-B2)

GIFs: one training episode per milestone (gif_milestones) is recorded by the worker that resets first after the
milestone and rendered in a separate process to <out>/gifs/t<milestone>_w<worker>_ep<episode>_<outcome>.gif.

Collection: n_workers synchronous subprocess envs. Every vector step stores n_workers transitions
and, once the replay holds learning_starts transitions, runs n_workers gradient updates (one per
new transition). The policy is queried at episode steps 0, K, 2K, ... and the last v_ref is held
(and stored as the action) in between. Scenario "highway": cycles before the path choice (HW-04) ignore the
action and are not stored (no update for them); --total still counts all environment steps.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def gif_milestones(total):
    """Transition counts at which a training-episode GIF is queued: every 200 up to 1k, 1k up to 10k,
    10k up to 100k, 100k up to 1M, then every 1M (20M transitions -> 51 GIFs)."""
    ms, m = [], 0
    for step, upto in ((200, 1_000), (1_000, 10_000), (10_000, 100_000), (100_000, 1_000_000), (1_000_000, total)):
        while m + step <= min(upto, total):
            m += step
            ms.append(m)
    return ms


def _frame(env, info=None):
    """State needed to redraw one control cycle (scripts/render_episode.render_replay)."""
    tx, ty, tp = env.traffic.pose()
    return {"t": env.t, "av": env.av.copy(), "tx": np.array(tx), "ty": np.array(ty), "tp": np.array(tp),
            "c": env.traffic.c.copy(), "vref": None if info is None else info["vref"],
            "reason": "-" if info is None else info["reason"],
            "outcome": None if info is None else info["outcome"], "plan": None if info is None else info["plan"],
            "path": getattr(env, "path_id", None), "v_flow": getattr(env, "v_flow", None)}


def worker(conn, wid, cfg, train_seed, setting, ep0):
    os.environ["OMP_NUM_THREADS"] = "1"
    from intmpc.env import make_env, train_seed_seq
    env = make_env(cfg, setting, collision=False)
    ep = ep0
    obs = env.reset(train_seed_seq(train_seed, wid, ep))
    ret, times = 0.0, []
    rec = None                                   # episode being recorded for a GIF
    conn.send(obs)
    while True:
        cmd, arg, label = conn.recv()
        if cmd == "close":
            break
        if label is not None and rec is None:   # sent right after a reset: record this episode from t = 0
            rec = {"label": label, "worker": wid, "episode": ep, "cfg": cfg, "frames": [_frame(env)]}
        nobs, r, done, info = env.step(arg)
        ret += r
        times.append(info["solve_time"])
        if rec is not None:
            rec["frames"].append(_frame(env, info))
        reset_obs = summary = traj = None
        if done:
            er = env.episode_record()
            summary = {"worker": wid, "episode": ep, "outcome": er["outcome"], "return": ret,
                       "steps": er["steps"], "t_end": er["t_end"], "infeasible": er["mpcc"]["infeasible"],
                       "solve_ms_median": 1e3 * float(np.median(times)), "reasons": json.dumps(er["mpcc"]["reasons"])}
            if "v_tr" in er:                         # highway: traffic state and chosen path
                summary.update(v_tr=er["v_tr"], path=er["path"])
            if rec is not None:
                rec.update(outcome=er["outcome"], ret=ret, v_tr=er.get("v_tr"), path=er.get("path"))
                traj, rec = rec, None
            ep += 1
            reset_obs = env.reset(train_seed_seq(train_seed, wid, ep))
            ret, times = 0.0, []
        conn.send((nobs, r, done, reset_obs, summary, info["reason"], traj, info.get("control", True)))
    conn.close()


def main():
    from intmpc.config import config_hash, env_config_for, sac_config_for, to_dict
    from intmpc.env import obs_dim
    from intmpc.runinfo import code_hash, versions

    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, required=True, choices=[1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--total", type=int, default=None, help="global transitions (default: config 20M)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save-every", type=int, default=500_000, help="transitions between checkpoints")
    ap.add_argument("--log-every", type=int, default=10_000)
    ap.add_argument("--no-replay", action="store_true", help="do not store the replay in latest.pt")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--scenario", default="merge", choices=["merge", "left_turn", "highway"], help="paper VI-B1 / VI-B2 / multi-regime merge")
    ap.add_argument("--no-gifs", action="store_true", help="do not save training-episode GIFs")
    ap.add_argument("--gif-skip", type=int, default=2, help="GIF: draw every n-th control cycle")
    a = ap.parse_args()

    import torch
    from intmpc.sac import SAC, Replay

    env_cfg = env_config_for(a.scenario)
    over = {k: v for k, v in (("total_transitions", a.total), ("n_workers", a.workers),
                              ("train_seed", a.seed)) if v is not None}
    sac_cfg = sac_config_for(a.scenario, **over)          # D-14 scaling per scenario
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(sac_cfg.train_seed)
    if device == "cpu":
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    D = obs_dim(env_cfg)
    act_max = env_cfg.hw_g_max if a.scenario == "highway" else env_cfg.vref_max   # highway: action g = v_ref / v_base
    agent = SAC(sac_cfg, D, act_max, device)
    replay = Replay(sac_cfg.replay_size, D, device, seed=sac_cfg.train_seed)
    W, K = sac_cfg.n_workers, a.K
    transitions, ep_start = 0, [0] * W
    if a.resume:
        ck = torch.load(out / "latest.pt", map_location=device, weights_only=False)
        agent.load_state_dict(ck["agent"])
        if "replay" in ck:
            replay.load_state_dict(ck["replay"])
        transitions, ep_start = ck["transitions"], ck["episodes"]
        torch.set_rng_state(ck["torch_rng"])
        print(f"resumed at {transitions} transitions, replay {replay.n}")
    meta = {"K_train": K, "scenario": a.scenario, "setting": "mixed", "collision_constraints": False, "device": device,
            "env": to_dict(env_cfg), "sac": to_dict(sac_cfg), "config_hash": config_hash(env_cfg, sac_cfg),
            "code_hash": code_hash(), "versions": versions(),
            "rng": "torch.manual_seed(train_seed); env episode e of worker w: SeedSequence([train_seed, w, e])"}
    (out / ("run_resume.json" if a.resume else "run.json")).write_text(json.dumps(meta, indent=1))

    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for w in range(W):
        p_conn, c_conn = ctx.Pipe()
        pr = ctx.Process(target=worker, args=(c_conn, w, env_cfg, sac_cfg.train_seed, "mixed", ep_start[w]),
                         daemon=True)
        pr.start()
        conns.append(p_conn)
        procs.append(pr)
    obs = np.stack([c.recv() for c in conns])
    episodes = list(ep_start)
    ep_step = np.zeros(W, int)
    held = np.zeros(W)
    f_ep = open(out / "episodes.csv", "a", newline="")
    ep_writer = None
    f_log = open(out / "train_log.csv", "a", newline="")
    log_writer = None
    recent = deque(maxlen=200)
    reasons_win, metrics = {}, {}
    t0, tr0 = time.time(), transitions
    next_log = (transitions // a.log_every + 1) * a.log_every
    next_save = (transitions // a.save_every + 1) * a.save_every
    # training-episode GIFs: at each milestone the next episode that starts records itself; a separate process renders it
    milestones = deque(m for m in ([] if a.no_gifs else gif_milestones(sac_cfg.total_transitions)) if m > transitions)
    gif_queue, label_out, recording = deque(), [None] * W, [False] * W
    renderer = None
    if milestones:
        from concurrent.futures import ProcessPoolExecutor
        renderer = ProcessPoolExecutor(max_workers=1, mp_context=ctx)
        (out / "gifs").mkdir(exist_ok=True)

    def submit_gif(traj):
        from render_episode import render_replay
        extra = f"  v_tr {traj['v_tr']:.1f} m/s  path {traj['path']}" if traj.get("v_tr") is not None else ""
        traj["title"] = (f"{a.scenario}{extra}  TRAINING episode (stochastic policy, K={K}, MPCC without collision constraints)  "
                         f"queued at {traj['label']:,} transitions  worker {traj['worker']} episode {traj['episode']}  "
                         f"return {traj['ret']:.1f}")
        path = out / "gifs" / f"t{traj['label']:08d}_w{traj['worker']}_ep{traj['episode']}_{traj['outcome']}.gif"
        fut = renderer.submit(render_replay, traj, str(path), a.gif_skip)
        fut.add_done_callback(lambda f, p=path: f.exception() and print(f"GIF failed {p.name}: {f.exception()!r}", flush=True))

    def save(name, with_replay):
        d = {"agent": agent.state_dict(), "transitions": transitions, "episodes": episodes,
             "torch_rng": torch.get_rng_state(), "meta": meta}
        if with_replay:
            d["replay"] = replay.state_dict()
        torch.save(d, out / name)

    try:
        while transitions < sac_cfg.total_transitions:
            q = ep_step % K == 0                                      # K-hold
            if q.any():
                held[q] = agent.act(obs[q])
            for w in range(W):
                conns[w].send(("step", float(held[w]), label_out[w]))
                label_out[w] = None
            res = [c.recv() for c in conns]
            nobs = np.stack([r[0] for r in res])
            rew = np.array([r[1] for r in res])
            done = np.array([r[2] for r in res], float)
            ctrl = np.array([r[7] for r in res], bool)           # highway HW-04: cycles before the path choice ignore
            if ctrl.any():                                         # the action -> not stored, no update for them
                replay.add(obs[ctrl], held[ctrl], rew[ctrl], nobs[ctrl], done[ctrl])
            for w, r in enumerate(res):
                reasons_win[r[5]] = reasons_win.get(r[5], 0) + 1
                if r[2]:
                    nobs[w] = r[3]
                    episodes[w] += 1
                    s = r[4]
                    recent.append(s["outcome"])
                    if ep_writer is None:
                        ep_writer = csv.DictWriter(f_ep, fieldnames=list(s))
                        if f_ep.tell() == 0:
                            ep_writer.writeheader()
                    ep_writer.writerow(s)
                    if r[6] is not None:                              # recorded episode finished
                        recording[w] = False
                        submit_gif(r[6])
                    if gif_queue and not recording[w]:               # worker w just reset: record its next episode
                        label_out[w], recording[w] = gif_queue.popleft(), True
            obs = nobs
            ep_step = np.where(done > 0, 0, ep_step + 1)
            transitions += W
            while milestones and milestones[0] <= transitions:
                gif_queue.append(milestones.popleft())
            if replay.n >= sac_cfg.learning_starts:
                for _ in range(int(ctrl.sum())):                  # one update per stored transition
                    metrics = agent.update(replay.sample(sac_cfg.batch_size))
            if transitions >= next_log:
                next_log += a.log_every
                n_r = sum(reasons_win.values())
                row = {"transitions": transitions, "updates": agent.updates, "episodes": sum(episodes),
                       "fps": (transitions - tr0) / (time.time() - t0), "wall_h": (time.time() - t0) / 3600,
                       **{f"rate_{o}": (recent.count(o) / len(recent) if recent else 0.0)
                          for o in ("success", "collision", "offroad", "timeout")},
                       "fallback_rate": 1 - reasons_win.get("ok", 0) / max(n_r, 1),
                       **{k: metrics.get(k, float("nan")) for k in ("loss_q", "loss_pi", "alpha", "entropy", "q")}}
                reasons_win = {}
                if log_writer is None:
                    log_writer = csv.DictWriter(f_log, fieldnames=list(row))
                    if f_log.tell() == 0:
                        log_writer.writeheader()
                log_writer.writerow(row)
                f_log.flush()
                f_ep.flush()
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
                      flush=True)
            if transitions >= next_save:
                next_save += a.save_every
                save(f"ckpt_{transitions}.pt", False)
                save("latest.pt", not a.no_replay)
    finally:
        for c in conns:
            try:
                c.send(("close", None, None))
            except (BrokenPipeError, OSError):
                pass
        for pr in procs:
            pr.join(timeout=5)
        f_ep.close()
        f_log.close()
        if renderer is not None:
            renderer.shutdown(wait=True)                              # finish queued GIFs
    save("final.pt", False)
    save("latest.pt", not a.no_replay)
    torch.save({"actor": agent.actor.state_dict(), "actor_kwargs": agent.actor.kwargs, "meta": meta},
               out / "actor.pt")
    print(f"done: {transitions} transitions, {agent.updates} updates -> {out / 'actor.pt'}")


if __name__ == "__main__":
    main()
