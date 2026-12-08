"""Report figures from evaluate.py outputs.

  python scripts/plot_report.py            # -> reports/fig_hw.pdf

Multi-regime merge: success and collision rate vs traffic speed v_tr, one panel per cooperation setting,
MPCC (constant g=1), RL-only (collision constraints off) and ours (collision constraints on).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = (("cooperative", "Cooperative"), ("mixed", "Mixed"), ("noncooperative", "Non-cooperative"))
# categorical slots 1-3 in fixed order, plus marker shape so identity is not colour alone
METHODS = (("report_hw_mpcc", "MPCC, $g=1$", "#2a78d6", "o"),
           ("report_hw_rl", "RL-only", "#eb6834", "s"),
           ("report_hw_intmpc", "Ours", "#1baf7a", "D"))
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"


def rates(folder):
    recs = [json.loads(l) for l in open(ROOT / "results" / folder / "episodes.jsonl")]
    out = {}
    for s, _ in SETTINGS:
        for v in sorted({r["v_tr_grid"] for r in recs}):
            rs = [r for r in recs if r["setting"] == s and r["v_tr_grid"] == v]
            out[s, v] = {o: 100 * sum(r["outcome"] == o for r in rs) / len(rs) for o in ("success", "collision")}
    return out


def main():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    data = {m[0]: rates(m[0]) for m in METHODS}
    vtrs = sorted({v for d in data.values() for (_, v) in d})
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 3.3), sharex=True, sharey="row")
    for j, (s, title) in enumerate(SETTINGS):
        for i, (metric, ylab, ylim) in enumerate((("success", "Success [%]", (0, 102)),
                                                  ("collision", "Collision [%]", (0, 25)))):
            a = ax[i, j]
            for folder, label, col, mk in METHODS:
                y = [data[folder][s, v][metric] for v in vtrs]
                a.plot(vtrs, y, color=col, lw=1.5, marker=mk, ms=4.5, mec="white", mew=0.8, label=label, zorder=3)
            a.set_ylim(*ylim)
            a.grid(axis="y", color=GRID, lw=0.6)
            a.set_axisbelow(True)
            if j == 0:
                a.set_ylabel(ylab)
            if i == 0:
                a.set_title(title, color=INK, fontsize=8.5)
            else:
                a.set_xlabel(r"Traffic speed $v_{\mathrm{tr}}$ [m/s]")
                a.set_xticks(vtrs)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.6, w_pad=0.8)
    out = ROOT / "reports" / "fig_hw.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(out)


if __name__ == "__main__":
    main()
