"""MPCC timing / feasibility on real episodes with constant v_ref (PLAN step 5, design §15-2).

  python scripts/bench_mpcc.py --mode eval --vref 2 4 --seeds 3 --steps 300 --procs 1
  python scripts/bench_mpcc.py --mode train --procs 7          # 7 concurrent workers (load test)
  --deadline 10   measure the unconstrained solve-time distribution (no timeouts)
"""
from __future__ import annotations

import argparse
import dataclasses
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from intmpc.config import EnvConfig
    from intmpc.env import MergeEnv, eval_seed_seq
    mode, path_mode, deadline, vrefs, seeds, steps, wid = args
    over = {}
    if path_mode:
        over["path_mode"] = path_mode
    if deadline:
        over["solver_deadline"] = deadline
    cfg = dataclasses.replace(EnvConfig(), **over)
    env = MergeEnv(cfg, "mixed", collision=(mode == "eval"))
    times, iters, reasons, nobs = [], [], {}, []
    for vref in vrefs:
        for s in seeds:
            env.reset(eval_seed_seq(1000 * wid + s))
            for _ in range(steps):
                _, _, done, info = env.step(vref)
                reasons[info["reason"]] = reasons.get(info["reason"], 0) + 1
                if info["reason"] not in ("k0_road", "k0_collision", "projection"):
                    times.append(info["solve_time"])
                if done:
                    break
    return times, reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="eval", choices=["eval", "train"])
    ap.add_argument("--path-mode", default=None, choices=["poly", "bspline"], help="default: config")
    ap.add_argument("--vref", type=float, nargs="+", default=[2.0, 4.0])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--deadline", type=float, default=None)
    a = ap.parse_args()
    jobs = [(a.mode, a.path_mode, a.deadline, a.vref, list(range(a.seeds)), a.steps, w)
            for w in range(a.procs)]
    if a.procs == 1:
        res = [run(jobs[0])]
    else:
        with mp.get_context("spawn").Pool(a.procs) as pool:
            res = pool.map(run, jobs)
    times = np.concatenate([np.asarray(t) for t, _ in res]) * 1e3
    reasons = {}
    for _, r in res:
        for k, v in r.items():
            reasons[k] = reasons.get(k, 0) + v
    total = sum(reasons.values())
    print(f"mode={a.mode} path={a.path_mode or 'cfg'} procs={a.procs} deadline={a.deadline or 'cfg'} "
          f"cycles={total}")
    print("solve ms: median %.1f  p90 %.1f  p99 %.1f  max %.1f" % tuple(np.percentile(times, [50, 90, 99, 100])))
    print("reasons:", {k: f"{v} ({100 * v / total:.1f}%)" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])})


if __name__ == "__main__":
    main()
