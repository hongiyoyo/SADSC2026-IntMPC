"""Reproduce every quantitative table, figure and GIF of the report with one command (no training).

  python scripts/reproduce.py                  # full run (about 6-8 h with 8 processes)
  python scripts/reproduce.py --procs 16
  python scripts/reproduce.py --quick          # pipeline check: 3 seeds per cell (2 per traffic speed), minutes
  python scripts/reproduce.py --skip-eval      # rebuild tables / figures / GIFs from existing evaluations in --out

Steps (outputs under --out, default results/repro):
  1. scripts/evaluate.py: dense merge and left turn (MPCC v_ref = 2, RL-only, ours; 3 cooperation settings x 100 seeds),
     the same with highway-env IDM traffic (mixed), and the multi-regime merge (ours, mixed, 5 traffic speeds x 50 seeds)
  2. scripts/fault_analysis.py: at-fault / TV-caused classification of every collision (Tables 1-2)
  3. scripts/report_tables.py: Tables 1-4 -> report_tables.md, compared with results/expected_report_tables.md
  4. scripts/plot_snapshots.py: Figures 2-4 -> figures/
  5. scripts/render_episode.py: GIFs of the episodes shown in Figures 2-4 -> gifs/
Evaluation seeds: np.random.SeedSequence([20221010, seed]), seed = 0..99 (multi-regime 0..49 per traffic speed);
solver without time limit (deterministic). Trained weights: weights/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
W_MERGE, W_LT, W_HW = "weights/merge_actor_10M.pt", "weights/left_turn_ckpt_7M.pt", "weights/multiregime_actor_20M.pt"
IDM_MERGE = json.dumps({"tv_model": "he_idm", "tv_gap": [9.45, 13.5]})     # Sec. 3: merge gaps x 1.35
IDM_LT = json.dumps({"tv_model": "he_idm"})
HW_CFG = json.dumps({"timeout": 90.0})                                       # Sec. 4: changed criterion

EVALS = [  # (folder, evaluate.py arguments, seeds)
    ("merge_on", ["--scenario", "merge", "--ckpt", W_MERGE, "--const-vref", "2.0"], 100),
    ("merge_rl", ["--scenario", "merge", "--ckpt", W_MERGE, "--no-collision"], 100),
    ("lt_on", ["--scenario", "left_turn", "--ckpt", W_LT, "--const-vref", "2.0"], 100),
    ("lt_rl", ["--scenario", "left_turn", "--ckpt", W_LT, "--no-collision"], 100),
    ("idm_merge_on", ["--scenario", "merge", "--ckpt", W_MERGE, "--const-vref", "2.0", "--settings", "mixed", "--cfg", IDM_MERGE], 100),
    ("idm_merge_rl", ["--scenario", "merge", "--ckpt", W_MERGE, "--no-collision", "--settings", "mixed", "--cfg", IDM_MERGE], 100),
    ("idm_lt_on", ["--scenario", "left_turn", "--ckpt", W_LT, "--const-vref", "2.0", "--settings", "mixed", "--cfg", IDM_LT], 100),
    ("idm_lt_rl", ["--scenario", "left_turn", "--ckpt", W_LT, "--no-collision", "--settings", "mixed", "--cfg", IDM_LT], 100),
    ("hw_on", ["--scenario", "highway", "--ckpt", W_HW, "--settings", "mixed", "--vtr", "2", "5", "10", "15", "19",
               "--cfg", HW_CFG], 50),
]
GIFS = [  # (file, render_episode.py arguments): the episodes of Figures 2-4
    ("merge_ours_mixed_seed15.gif", ["--scenario", "merge", "--ckpt", W_MERGE, "--seed", "15"]),
    ("merge_rlonly_mixed_seed54.gif", ["--scenario", "merge", "--ckpt", W_MERGE, "--seed", "54", "--train-mode"]),
    ("leftturn_ours_mixed_seed12.gif", ["--scenario", "left_turn", "--ckpt", W_LT, "--seed", "12"]),
    ("leftturn_rlonly_mixed_seed36.gif", ["--scenario", "left_turn", "--ckpt", W_LT, "--seed", "36", "--train-mode"]),
] + [(f"multiregime_ours_mixed_seed3_vtr{v}.gif", ["--scenario", "highway", "--ckpt", W_HW, "--seed", "3", "--vtr", v,
                                                   "--cfg", HW_CFG]) for v in ("2", "10", "19")]


def run(cmd, log=None):
    t0 = time.time()
    print("  $ " + " ".join(cmd), flush=True)
    with open(log, "w", encoding="utf-8") if log else subprocess.DEVNULL as fh:
        r = subprocess.run(cmd, cwd=ROOT, stdout=fh if log else None, stderr=subprocess.STDOUT if log else None)
    if r.returncode != 0:
        sys.exit(f"failed ({r.returncode}): {' '.join(cmd)}" + (f"\nsee {log}" if log else ""))
    print(f"    done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/repro")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="3 seeds per cell (2 per traffic speed): pipeline check only")
    ap.add_argument("--skip-eval", action="store_true", help="reuse the evaluations already in --out")
    a = ap.parse_args()
    out = (ROOT / a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not a.skip_eval:
        print("[1/5] evaluations")
        for name, args, seeds in EVALS:
            n = (2 if name == "hw_on" else 3) if a.quick else seeds
            run([PY, "scripts/evaluate.py", *args, "--seeds", str(n), "--procs", str(a.procs), "--out", str(out / name)],
                log=out / f"{name}.log")
    print("[2/5] at-fault analysis")
    run([PY, "scripts/fault_analysis.py", *[str(out / n) for n in ("merge_on", "merge_rl", "lt_on", "lt_rl")],
         "--out", str(out / "fault.csv"), "--procs", str(a.procs)], log=out / "fault.log")
    print("[3/5] tables")
    run([PY, "scripts/report_tables.py", "--root", str(out)], log=out / "tables.log")
    print("[4/5] figures")
    run([PY, "scripts/plot_snapshots.py", "--out", str(out / "figures")], log=out / "figures.log")
    print("[5/5] GIFs")
    (out / "gifs").mkdir(exist_ok=True)
    for name, args in GIFS:
        run([PY, "scripts/render_episode.py", *args, "--setting", "mixed", "--follower", "--skip", "2",
             "--out", str(out / "gifs" / name)], log=out / "gifs" / (name + ".log"))
    got = (out / "report_tables.md").read_text(encoding="utf-8")
    exp = (ROOT / "results/expected_report_tables.md").read_text(encoding="utf-8")
    print(f"\nTables: {out / 'report_tables.md'}\nFigures: {out / 'figures'}\nGIFs: {out / 'gifs'}")
    if a.quick:
        print("quick run: tables use 3 seeds per cell and are not compared with the report")
    else:
        bad = [(e, g) for e, g in zip(exp.splitlines(), got.splitlines()) if e != g]
        print("tables match the report" if not bad and len(exp.splitlines()) == len(got.splitlines()) else
              "tables differ from the report:\n" + "\n".join(f"  report: {e}\n  now:    {g}" for e, g in bad))
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
