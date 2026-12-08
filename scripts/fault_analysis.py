"""At-fault collision analysis (report Sec. 2.1, criterion).

  python scripts/fault_analysis.py results/repro/merge_on results/repro/merge_rl results/repro/lt_on results/repro/lt_rl \
      --out results/repro/fault.csv

Every collision episode in the given evaluation folders (written by scripts/evaluate.py) is replayed with the same
policy, seed, setting and configuration (meta.json), recording the ego vehicle and the colliding TV after every
sub-step; the replay must reproduce the stored outcome and end time. Counterfactual test: hold one vehicle at its pose
TAU = 1 s before contact and replay the other's recorded motion; "contact" = footprints within TOL = 10 cm (the recorded
motion ends at first contact). TV-caused if the TV's motion alone reaches contact and the ego's motion alone does not;
otherwise at-fault (ego motion alone, or both needed).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
import warnings
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

TAU, TOL = 1.0, 0.10
SETTINGS = ("cooperative", "mixed", "noncooperative")


def config_from_meta(meta):
    """EnvConfig of an evaluation run from meta.json (lists back to tuples)."""
    from intmpc.config import EnvConfig, env_config_for
    env = meta["env"]
    base = env_config_for(env["scenario"])
    names = {f.name for f in dataclasses.fields(EnvConfig)}

    def tup(v):
        if isinstance(v, list):
            return tuple(tup(x) for x in v)
        if isinstance(v, dict):
            return {k: tup(x) for k, x in v.items()}
        return v
    over = {k: tup(v) for k, v in env.items() if k in names and tup(v) != getattr(base, k)}
    return dataclasses.replace(base, **over)


def method_of(meta, policy):
    p = meta["policies"][policy]
    if p["kind"] == "const":
        return "MPCC"
    return "IntMPC" if meta["collision_constraints"] else "RL-only"


def rect(x, y, psi, L, W):
    c, s = np.cos(psi), np.sin(psi)
    loc = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    return np.c_[x + loc[:, 0] * c - loc[:, 1] * s, y + loc[:, 0] * s + loc[:, 1] * c]


def gap(A, B):
    """Distance between two convex quadrilaterals (0 if they overlap)."""
    def seg(p, a, b):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
        return float(np.linalg.norm(p - (a + t * ab)))
    for P in (A, B):
        for i in range(4):
            e = P[(i + 1) % 4] - P[i]
            u = np.array([-e[1], e[0]])
            a, b = A @ u, B @ u
            if a.max() < b.min() or b.max() < a.min():
                return min(seg(p, Q[i], Q[(i + 1) % 4]) for R, Q in ((A, B), (B, A)) for p in R for i in range(4))
    return 0.0


def replay(job):
    import torch
    from intmpc.env import Geometry, eval_seed_seq, make_env
    from intmpc.sac import Actor
    torch.set_num_threads(1)
    folder, ref = job
    meta = json.loads((Path(folder) / "meta.json").read_text())
    cfg = config_from_meta(meta)
    pol = meta["policies"][ref["policy"]]
    env = make_env(cfg, ref["setting"], collision=bool(meta["collision_constraints"]), geometry=Geometry(cfg))
    if pol["kind"] == "const":
        act = lambda o: float(pol["vref"])                                          # noqa: E731
    else:
        ck = torch.load(ROOT / pol["path"], map_location="cpu", weights_only=False)
        ac = ck.get("agent", ck)
        actor = Actor(**ac["actor_kwargs"])
        actor.load_state_dict(ac["actor"])
        actor.eval()
        act = lambda o: float(actor.deterministic(torch.as_tensor(o)[None])[0])     # noqa: E731
    tr, sub, orig = env.traffic, [], env._check

    def chk(av):
        px, py, ps = tr.pose()
        n = len(tr.ids)
        sub.append((env.t, av.copy(), tr.ids.copy(), np.broadcast_to(px, n).copy(), np.broadcast_to(py, n).copy(),
                    np.broadcast_to(ps, n).copy()))
        return orig(av)
    env._check = chk
    v_tr = ref.get("v_tr_grid")
    obs = env.reset(eval_seed_seq(ref["seed"]), ref["setting"]) if v_tr is None else \
        env.reset(eval_seed_seq(ref["seed"]), ref["setting"], v_tr=v_tr)
    done = False
    with torch.no_grad():
        while not done:
            obs, _, done, _ = env.step(act(obs))
    rec = env.episode_record()
    ok = rec["outcome"] == ref["outcome"] and rec["t_end"] == ref["t_end"]
    tid = rec["collision"]["tv_id"] if rec["outcome"] == "collision" else ref["collision"]["tv_id"]
    L, W = cfg.veh_length, cfg.veh_width
    h = []
    for t, av, ids, px, py, ps in sub:
        if tid in ids:
            j = int(np.flatnonzero(ids == tid)[0])
            h.append((t, av[:3], (px[j], py[j], ps[j])))
    k0 = int(np.argmin([abs(t - (h[-1][0] - TAU)) for t, _, _ in h]))
    ego0, tv0 = rect(*h[k0][1], L, W), rect(*h[k0][2], L, W)
    d_ego = min(gap(rect(*e, L, W), tv0) for _, e, _ in h[k0:])                # ego moves, TV held
    d_tv = min(gap(ego0, rect(*v, L, W)) for _, _, v in h[k0:])                # TV moves, ego held
    a, b = d_ego <= TOL, d_tv <= TOL
    cause = {(False, True): "TV", (True, False): "ego", (True, True): "either alone", (False, False): "both needed"}[(a, b)]
    return {"scenario": cfg.scenario, "method": method_of(meta, ref["policy"]), "setting": ref["setting"],
            "seed": ref["seed"], "t_coll": round(ref["t_end"], 2), "cause": cause, "at_fault": int(cause != "TV"),
            "min_gap_ego_alone_m": round(d_ego, 3), "min_gap_tv_alone_m": round(d_tv, 3), "replay_ok": int(ok)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+", help="evaluation folders (meta.json + episodes.jsonl)")
    ap.add_argument("--out", required=True, help="per-collision CSV; a summary JSON is written next to it")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    jobs = []
    for f in a.folders:
        for line in open(Path(f) / "episodes.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["outcome"] == "collision":
                jobs.append((f, r))
    print(f"{len(jobs)} collision episodes")
    with Pool(a.procs) as p:
        rows = p.map(replay, jobs)
    rows.sort(key=lambda r: (r["scenario"], r["method"], r["setting"], r["seed"]))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for sc in sorted({r["scenario"] for r in rows}):
        for m in sorted({r["method"] for r in rows if r["scenario"] == sc}):
            summary.setdefault(sc, {})[m] = {s: sum(r["at_fault"] for r in rows if r["scenario"] == sc and
                                                     r["method"] == m and r["setting"] == s) for s in SETTINGS}
    (out.with_suffix(".json")).write_text(json.dumps(summary, indent=1))
    bad = [r for r in rows if not r["replay_ok"]]
    for sc, d in summary.items():
        for m, c in d.items():
            print(f"{sc:9s} {m:7s} at-fault (coop / mixed / noncoop): {c['cooperative']} / {c['mixed']} / {c['noncooperative']}"
                  f"   causes {dict(Counter(r['cause'] for r in rows if r['scenario'] == sc and r['method'] == m))}")
    print(f"replays matching the stored outcome: {len(rows) - len(bad)} / {len(rows)}")


if __name__ == "__main__":
    main()
