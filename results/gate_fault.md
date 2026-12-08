# At-fault collision gate (nominal P-IDM, 100 episodes per cell)

Gate (user, set beforehand): per cooperation setting, IntMPC at-fault collisions < baseline,
or equal and IntMPC success >= baseline.
At-fault = AV-caused + joint. Counterfactual test: hold one vehicle at its pose 1 s before contact and replay
the other's recorded motion; contact = footprints within 10 cm (the recorded motion ends at first contact).
TV-caused only if the TV's motion alone brings them within 10 cm and the ego's motion alone does not (PLAN RB-04).
Per-case data: `results/fault_nominal.csv`.

## Merge

| setting | IntMPC at-fault / success | MPCC at-fault / success | RL-only at-fault / success | vs MPCC | vs RL-only |
|---|---|---|---|---|---|
| cooperative | 0 / 96 | 0 / 39 | 0 / 100 | PASS | FAIL |
| mixed | 0 / 70 | 0 / 23 | 1 / 97 | PASS | PASS |
| noncooperative | 0 / 50 | 1 / 6 | 2 / 95 | PASS | PASS |

## Unprotected left turn

| setting | IntMPC at-fault / success | MPCC at-fault / success | RL-only at-fault / success | vs MPCC | vs RL-only |
|---|---|---|---|---|---|
| cooperative | 1 / 99 | 1 / 68 | 2 / 98 | PASS | PASS |
| mixed | 1 / 99 | 3 / 66 | 2 / 97 | PASS | PASS |
| noncooperative | 1 / 99 | 3 / 57 | 2 / 97 | PASS | PASS |

11 / 12 PASS.
