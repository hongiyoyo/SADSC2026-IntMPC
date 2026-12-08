"""Training curves from <run>/episodes.csv (paper Fig. 5 style): (a) mean episode return, (b) success and
collision rate, both as trailing means over the last --window episodes, against training transitions.

  python scripts/plot_training.py runs/merge_k2                       # -> runs/merge_k2/training_curves.png
  python scripts/plot_training.py runs/merge_k2 runs/lt_k2 --out curves.png   # several runs on one figure

The transition axis is the cumulative episode length in completion order (it lags the true count by the
episodes still running, at most n_workers x 600 steps). Works while training runs (episodes.csv is flushed at
every log line). Training episodes use the stochastic policy and no collision constraints, so judge policies
with scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # categorical slots 1-6, fixed order
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load(run: Path):
    with open(run / "episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{run}/episodes.csv has no episodes yet")
    steps = np.array([int(r["steps"]) for r in rows])
    out = {"x": np.cumsum(steps) / 1e6, "ret": np.array([float(r["return"]) for r in rows]),
           "outcome": np.array([r["outcome"] for r in rows])}
    meta = {}
    if (run / "run.json").exists():
        meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    out["label"] = f"{run.name} ({meta.get('scenario', 'merge')}, K={meta.get('K_train', '?')})"
    return out


def trailing_mean(v, w):
    """Mean of the last min(i + 1, w) values at every index i."""
    c = np.r_[0.0, np.cumsum(v, dtype=float)]
    i = np.arange(1, len(v) + 1)
    lo = np.maximum(i - w, 0)
    return (c[i] - c[lo]) / (i - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="training output folders (train.py --out)")
    ap.add_argument("--window", type=int, default=200, help="episodes in the trailing mean (train_log.csv uses 200)")
    ap.add_argument("--out", default=None, help="PNG path (default: <run>/training_curves.png for one run)")
    a = ap.parse_args()
    if len(a.runs) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} runs per figure")
    out = Path(a.out) if a.out else (Path(a.runs[0]) / "training_curves.png" if len(a.runs) == 1 else None)
    if out is None:
        raise SystemExit("several runs: give --out")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax_r, ax_o) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True)
    single = len(a.runs) == 1
    title = ""
    for k, run in enumerate(a.runs):
        d = load(Path(run))
        title = d["label"]
        col = COLORS[k]
        s0 = min(a.window, len(d["ret"])) // 4                 # skip means over too few episodes
        ax_r.plot(d["x"][s0:], trailing_mean(d["ret"], a.window)[s0:], color=col, lw=1.0, label=d["label"])
        for o, ls, oc in (("success", "-", COLORS[0]), ("collision", "--", COLORS[1])):
            rate = 100 * trailing_mean((d["outcome"] == o).astype(float), a.window)
            ax_o.plot(d["x"][s0:], rate[s0:], color=oc if single else col, ls=ls, lw=1.0, label=o)
        print(f"{run}: {len(d['ret'])} episodes, {d['x'][-1]:.2f} M transitions, last {a.window}: "
              f"return {d['ret'][-a.window:].mean():.1f}, success {100 * np.mean(d['outcome'][-a.window:] == 'success'):.0f}%, "
              f"collision {100 * np.mean(d['outcome'][-a.window:] == 'collision'):.0f}%")
    ax_r.set_ylabel(f"episode return\n(mean of last {a.window} episodes)")
    ax_r.set_title("(a) average episode reward" + (f": {title}" if single else ""), loc="left", color=INK, fontsize=10)
    ax_o.set_ylabel(f"% of last {a.window} episodes")
    ax_o.set_ylim(0, 100)
    ax_o.set_xlabel("training transitions [M]")
    ax_o.set_title("(b) success (solid) and collision (dashed) rate of training episodes", loc="left", color=INK, fontsize=10)
    for ax in (ax_r, ax_o):
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    if single:                      # colours = outcomes
        ax_o.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    else:                           # colours = runs (line style = outcome, see the title of (b))
        ax_r.legend(frameon=False, fontsize=8, labelcolor=INK, loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
