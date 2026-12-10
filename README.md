# IntMPC: interaction-aware MPC with learned velocity guidance

Code for the final report *Interaction-aware MPC with learned velocity guidance* (`reports/final_report_draft.pdf`; the graded commit hash is written in the report). A soft actor-critic policy chooses a velocity reference, and an MPCC (CasADi + IPOPT) turns it into a feasible, collision-free motion, for a dense ramp merge, an unprotected left turn and a multi-regime merge.

## Reproduce the report (one command, no training)

```bash
git clone -b final-submission https://github.com/hongiyoyo/SADSC2026-IntMPC.git && cd SADSC2026-IntMPC
uv sync                                       # Python >= 3.11, locked dependencies (uv.lock)
uv run python scripts/reproduce.py            # all tables, figures and GIFs; about 6-8 h with 8 processes
uv run python scripts/reproduce.py --quick    # pipeline check, 3 seeds per cell, about 30 min
```

Outputs go to `results/repro/`:

| Output | Report |
|---|---|
| `report_tables.md` | Tables 1-4; compared automatically with `results/expected_report_tables.md` |
| `figures/fig_merge_cases.pdf`, `fig_lt_cases.pdf`, `fig_regime.pdf` | Figures 2-4 |
| `gifs/*.gif` | the episodes shown in Figures 2-4 |
| `<scenario>/episodes.jsonl`, `results.csv`, `meta.json` | per-episode logs and configuration of every evaluation |

Figure 1 (computation time of the week-4 scenario-tree SMPC) comes from the week-4 SMPC code, not from this package.

**Scenarios and seeds.** Evaluation seed `s` initialises all randomness through `np.random.SeedSequence([20221010, s])`; training uses `SeedSequence([train_seed, worker, episode])`, so the sets are disjoint. The solver runs without a time limit, so a seed replays bit-identically on one machine; floating-point differences in IPOPT on other hardware can change individual episodes.

| Report | Scenario | Methods | Cooperation settings | Seeds |
|---|---|---|---|---|
| Table 1, Fig. 2 | dense merge, TV emergency braking (`tv_aeb`) | MPCC (v_ref = 2), RL, ours | cooperative, mixed, non-cooperative | 0-99 |
| Table 2, Fig. 3 | unprotected left turn | MPCC (v_ref = 2), RL, ours | cooperative, mixed, non-cooperative | 0-99 |
| Table 3 | both, TVs = highway-env IDM (merge gaps x 1.35) | MPCC (v_ref = 2), RL, ours | mixed | 0-99 |
| Table 4, Fig. 4 | multi-regime merge, v_tr = 2, 5, 10, 15, 19 m/s, `tv_aeb` | ours | mixed | 0-49 per speed |

**Trained weights** (`weights/`): `merge_actor_10M.pt` (dense merge, 10M transitions), `left_turn_ckpt_7M.pt` (left turn, 7M), `multiregime_actor_20M.pt` (multi-regime, 20M).

## Module structure

```
intmpc/                 simulator, planner and learner (one configuration in config.py)
  config.py             all parameters (EnvConfig, SACConfig) and the scenario configurations
  env.py                closed-loop environment: one control cycle per step(v_ref), observation, reward, outcome
  geometry.py           merge road, reference path, drivable-region bounds
  intersection.py       left-turn road and path, oncoming TVs with stop line
  highway.py            multi-regime merge: traffic regimes, lane-change paths C/M/F, flow-scaled action
  traffic.py            TVs: predictive IDM (training), emergency braking (evaluation), highway-env IDM (robustness), spawn and removal
  mpcc.py               MPCC (CasADi + IPOPT) and braking fallback
  sac.py                soft actor-critic
  vehicle.py            kinematic bicycle, footprint, collision test
  runinfo.py            run metadata (configuration hash, versions)
scripts/
  reproduce.py          the one command above
  evaluate.py           closed-loop evaluation of a policy or a constant v_ref
  report_tables.py      Tables 1-4 from the evaluation folders
  plot_snapshots.py     Figures 2-4
  render_episode.py     episode GIFs
  train.py              training (not needed to reproduce the report)
  plot_training.py, bench_mpcc.py, play.py   training curves, solver benchmark, keyboard game
tests/                  unit tests: uv run python -m pytest -q
reports/                report and design-review sources, figures
PLAN.md                 decision log (Korean)
```
