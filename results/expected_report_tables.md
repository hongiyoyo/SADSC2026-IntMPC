# Report tables (success / collision / off-road / timeout [%], TTG [s] on successes)

### Table 1: dense merge

| Method | Cooperative | Mixed | Non-cooperative |
|---|---|---|---|
| MPCC, v_ref = 2 | 39 / 1 / 6 / 54 | 23 / 0 / 4 / 73 | 6 / 8 / 0 / 86 |
| RL-only (no collision constraints) | 100 / 0 / 0 / 0 | 97 / 3 / 0 / 0 | 95 / 5 / 0 / 0 |
| Ours (RL guidance + MPCC) | 96 / 0 / 3 / 1 | 70 / 6 / 9 / 15 | 50 / 9 / 16 / 25 |
| At-fault collisions: MPCC / RL-only / ours | 0 / 0 / 0 | 0 / 1 / 0 | 1 / 2 / 0 |
| TTG: MPCC / RL-only / ours | 22.4 / 26.7 / 26.6 | 23.5 / 26.9 / 27.0 | 28.7 / 27.2 / 28.4 |

### Table 2: unprotected left turn

| Method | Cooperative | Mixed | Non-cooperative |
|---|---|---|---|
| MPCC, v_ref = 2 | 68 / 1 / 0 / 31 | 66 / 7 / 0 / 27 | 57 / 14 / 0 / 29 |
| RL-only (no collision constraints) | 98 / 2 / 0 / 0 | 97 / 3 / 0 / 0 | 97 / 3 / 0 / 0 |
| Ours (RL guidance + MPCC) | 99 / 1 / 0 / 0 | 99 / 1 / 0 / 0 | 99 / 1 / 0 / 0 |
| At-fault collisions: MPCC / RL-only / ours | 1 / 2 / 1 | 3 / 2 / 1 | 3 / 2 / 1 |
| TTG: MPCC / RL-only / ours | 25.7 / 13.0 / 13.1 | 25.7 / 13.0 / 13.1 | 25.8 / 13.0 / 13.1 |

### Table 3: mixed setting, training TV model (predictive IDM) vs. highway-env IDM

| Method | Merge, predictive IDM | Merge, IDM | Left turn, predictive IDM | Left turn, IDM |
|---|---|---|---|---|
| MPCC, v_ref = 2 | 23 / 0 / 4 / 73 | 48 / 1 / 8 / 43 | 66 / 7 / 0 / 27 | 45 / 0 / 0 / 55 |
| RL-only | 97 / 3 / 0 / 0 | 70 / 30 / 0 / 0 | 97 / 3 / 0 / 0 | 86 / 14 / 0 / 0 |
| Ours | 70 / 6 / 9 / 15 | 92 / 0 / 8 / 0 | 99 / 1 / 0 / 0 | 99 / 0 / 0 / 1 |

### Table 4: multi-regime merge, ours, mixed setting

| Traffic speed v_tr [m/s] | 2 | 5 | 10 | 15 | 19 |
|---|---|---|---|---|---|
| TV centre gap [m] | 9--11 | 13--17 | 21--26 | 33--42 | 77--96 |
| Chosen path | C | C | M | F | F |
| Outcome [%] | 88 / 8 / 2 / 2 | 98 / 2 / 0 / 0 | 98 / 0 / 0 / 2 | 100 / 0 / 0 / 0 | 100 / 0 / 0 / 0 |
| TTG [s] | 46.6 | 27.8 | 15.7 | 10.4 | 7.8 |
