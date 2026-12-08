"""1st-goal evaluation (§3.1, §3.2, §13): each policy x {cooperative, mixed, noncooperative} x
seeds 0..99, deterministic action, policy queried every cycle (K=1), MPCC collision constraints on
(--no-collision: off, the RL-only baseline).

  python scripts/evaluate.py --ckpt runs/k1/actor.pt runs/k2/actor.pt --out results/first --procs 4
  python scripts/evaluate.py --const-vref 2.0 --seeds 3 --out results/pipeline_check    # no policy
  python scripts/evaluate.py --scenario left_turn --ckpt runs/lt_k2/actor.pt --out results/lt_k2

--ckpt takes actor.pt or ckpt_*.pt / final.pt / latest.pt; its training scenario must match --scenario.
Outputs in --out: episodes.jsonl (one §13 record per episode), results.csv, results.md, meta.json.
Default solver_deadline 1000 (ideal solver) makes results independent of --procs; with --deadline 0.1
(real time) use --procs <= physical cores because the deadline is wall clock.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SETTINGS = ("cooperative", "mixed", "noncooperative")
_W = {}


def _init(policies, cfg, collision=True):
    os.environ["OMP_NUM_THREADS"] = "1"
    from intmpc.env import Geometry, make_env
    geo = Geometry(cfg)
    _W["env"] = make_env(cfg, "mixed", collision=collision, geometry=geo)
    _W["pol"] = []
    for p in policies:
        if p["kind"] == "const":
            _W["pol"].append(lambda obs, v=p["vref"]: v)
        else:
            import torch
            torch.set_num_threads(1)
            from intmpc.sac import Actor
            ck = torch.load(p["path"], map_location="cpu", weights_only=False)
            ac = ck.get("agent", ck)                       # actor.pt, or ckpt_*.pt / final.pt / latest.pt
            actor = Actor(**ac["actor_kwargs"])
            actor.load_state_dict(ac["actor"])
            actor.eval()
            _W["pol"].append(lambda obs, a=actor: float(a.deterministic(torch.as_tensor(obs)[None])[0]))


def _episode(job):
    from intmpc.env import eval_seed_seq
    pi, setting, v_tr, seed = job
    env, policy = _W["env"], _W["pol"][pi]
    obs = env.reset(eval_seed_seq(seed), setting) if v_tr is None else env.reset(eval_seed_seq(seed), setting, v_tr=v_tr)
    done = False
    while not done:
        obs, _, done, _ = env.step(policy(obs))
    rec = env.episode_record()
    rec.update({"policy": pi, "seed": seed, "K_eval": 1, "v_tr_grid": v_tr})
    return rec


def main():
    from intmpc.config import config_hash, env_config_for, to_dict
    from intmpc.runinfo import code_hash, file_hash, versions

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", default=[], help="actor.pt / final.pt files")
    ap.add_argument("--const-vref", type=float, nargs="*", default=[],
                    help="constant action without a policy: v_ref [m/s]; highway: g = v_ref / v_base (e.g. 0.57)")
    ap.add_argument("--vtr", type=float, nargs="*", default=None,
                    help="highway: traffic flow speeds to evaluate, each a separate group (default 2 5 10 15 19)")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, default=None,
                    help="override solver_deadline [s] (default 1000 = ideal solver; 0.1 = real time)")
    ap.add_argument("--scenario", default="merge", choices=["merge", "left_turn", "highway"], help="paper VI-B1 / VI-B2 / multi-regime merge")
    ap.add_argument("--cfg", default=None, help='EnvConfig overrides as JSON, e.g. \'{"tv_gap": [12, 15]}\'')
    ap.add_argument("--no-collision", action="store_true",
                    help="MPCC collision constraints off (RL-only baseline: the policy alone keeps distance, as in training)")
    a = ap.parse_args()
    coll = not a.no_collision
    import dataclasses
    cfg = env_config_for(a.scenario)
    if a.deadline is not None:
        cfg = dataclasses.replace(cfg, solver_deadline=a.deadline)
    if a.cfg:
        ovr = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(a.cfg).items()}
        cfg = dataclasses.replace(cfg, **ovr)
    policies = []
    for p in a.ckpt:
        import torch
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sc = ck.get("meta", {}).get("scenario", "merge")
        assert sc == a.scenario, f"{p} was trained on scenario {sc!r}: add --scenario {sc}"
        k = ck.get("meta", {}).get("K_train")
        policies.append({"kind": "ckpt", "path": str(p), "hash": file_hash(p), "K_train": k,
                         "name": f"K={k} ({Path(p).parent.name}/{Path(p).name})" + ("" if coll else " no-coll")})
    for v in a.const_vref:
        policies.append({"kind": "const", "vref": v, "K_train": None,
                         "name": (f"const g={v:g}" if a.scenario == "highway" else f"const v_ref={v:g}") + ("" if coll else " no-coll")})
    assert policies, "give --ckpt and/or --const-vref"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vtrs = (a.vtr or [2.0, 5.0, 10.0, 15.0, 19.0]) if a.scenario == "highway" else [None]
    jobs = [(i, s, v, seed) for i in range(len(policies)) for s in a.settings for v in vtrs for seed in range(a.seeds)]
    meta = {"policies": policies, "settings": a.settings, "v_tr": vtrs, "seeds": [0, a.seeds - 1], "K_eval": 1,
            "collision_constraints": coll, "procs": a.procs, "env": to_dict(cfg),
            "config_hash": config_hash(cfg), "code_hash": code_hash(), "versions": versions(),
            "rng": "episode seed s: SeedSequence([20221010, s]) -> streams pos/speed/q/respawn"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    recs = []
    with mp.get_context("spawn").Pool(a.procs, initializer=_init, initargs=(policies, cfg, coll)) as pool, \
            open(out / "episodes.jsonl", "w") as f:
        for i, rec in enumerate(pool.imap_unordered(_episode, jobs, chunksize=1)):
            p = policies[rec["policy"]]
            rec.update({"policy_name": p["name"], "K_train": p["K_train"], "ckpt_hash": p.get("hash"),
                        "config_hash": meta["config_hash"]})
            f.write(json.dumps(rec) + "\n")
            f.flush()
            recs.append(rec)
            vt = f" v_tr {rec['v_tr_grid']:g}" if rec["v_tr_grid"] is not None else ""
            print(f"[{i + 1}/{len(jobs)}] {p['name']} {rec['setting']}{vt} seed {rec['seed']}: "
                  f"{rec['outcome']} t={rec['t_end']:.1f}s", flush=True)
    outs = ("success", "collision", "offroad", "timeout") + (("tv_overlap",) if (cfg.tv_param_spread > 0 or cfg.tv_model != "pidm") else ())  # RB-02/RB-03
    rows = []
    for i, p in enumerate(policies):
        for s in a.settings:
            for v in vtrs:
                rs = [r for r in recs if r["policy"] == i and r["setting"] == s and r["v_tr_grid"] == v]
                n = len(rs)
                cnt = {o: sum(r["outcome"] == o for r in rs) for o in outs}
                ttg = np.array([r["t_end"] for r in rs if r["outcome"] == "success"])
                rows.append({"policy": p["name"], "setting": s, **({"v_tr": v} if v is not None else {}), "n": n,
                             **{f"{o}_%": 100 * c / n for o, c in cnt.items()},
                             "ttg_mean": float(ttg.mean()) if len(ttg) else None,
                             "ttg_std": float(ttg.std(ddof=1)) if len(ttg) > 1 else None, "n_success": len(ttg)})
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: "N/A" if v is None else f"{v:.1f}"  # noqa: E731
    hv = vtrs != [None]
    md = ["| policy | setting |" + (" v_tr |" if hv else "") + "".join(f" {o} % |" for o in outs) + " TTG [s] (n) |",
          "|---|---|" + ("---|" if hv else "") + "---|" * len(outs) + "---|"]
    for r in rows:
        md.append(f"| {r['policy']} | {r['setting']} |" + (f" {r['v_tr']:g} |" if hv else "")
                  + "".join(f" {r[o + '_%']:.0f} |" for o in outs)
                  + f" {fmt(r['ttg_mean'])} ± {fmt(r['ttg_std'])} ({r['n_success']}) |")
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
