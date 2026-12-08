"""Report Tables 1-4 from the evaluation folders written by scripts/reproduce.py.

  python scripts/report_tables.py --root results/repro

Reads <root>/{merge_on, merge_rl, lt_on, lt_rl, idm_merge_on, idm_merge_rl, idm_lt_on, idm_lt_rl, hw_on}/results.csv
(scripts/evaluate.py), <root>/hw_on/episodes.jsonl and <root>/fault.json (scripts/fault_analysis.py), and writes
<root>/report_tables.md. Cells: success / collision / off-road / timeout [%], TTG [s] = mean over successes.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

SETTINGS = ("cooperative", "mixed", "noncooperative")


def load(root, name):
    p = Path(root) / name / "results.csv"
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else None


def pick(rows, kind, setting, v_tr=None):
    """kind: 'const' (MPCC) or 'K=' (learned policy)."""
    for r in rows or []:
        if r["policy"].startswith(kind) and r["setting"] == setting and (v_tr is None or float(r["v_tr"]) == v_tr):
            return r
    return None


def num(x):
    v = float(x)
    return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}"


def cell(r):
    if r is None:
        return "-"
    return " / ".join(num(r[k]) for k in ("success_%", "collision_%", "offroad_%", "timeout_%"))


def ttg(r):
    return "-" if r is None or not r["ttg_mean"] else f"{float(r['ttg_mean']):.1f}"


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def scenario_table(root, on, rl, sc, fault, title):
    a, b = load(root, on), load(root, rl)
    rows = [["MPCC, v_ref = 2"] + [cell(pick(a, "const", s)) for s in SETTINGS],
            ["RL-only (no collision constraints)"] + [cell(pick(b, "K=", s)) for s in SETTINGS],
            ["Ours (RL guidance + MPCC)"] + [cell(pick(a, "K=", s)) for s in SETTINGS]]
    f = fault.get(sc, {})
    rows.append(["At-fault collisions: MPCC / RL-only / ours"] +
                [" / ".join(str(f.get(m, {}).get(s, 0)) for m in ("MPCC", "RL-only", "IntMPC")) for s in SETTINGS])
    rows.append(["TTG: MPCC / RL-only / ours"] +
                [" / ".join((ttg(pick(a, "const", s)), ttg(pick(b, "K=", s)), ttg(pick(a, "K=", s)))) for s in SETTINGS])
    return f"### {title}\n\n" + md(["Method", "Cooperative", "Mixed", "Non-cooperative"], rows)


def robustness_table(root):
    cols = [("merge_on", "merge_rl"), ("idm_merge_on", "idm_merge_rl"), ("lt_on", "lt_rl"), ("idm_lt_on", "idm_lt_rl")]
    data = [(load(root, on), load(root, rl)) for on, rl in cols]
    rows = [["MPCC, v_ref = 2"] + [cell(pick(on, "const", "mixed")) for on, _ in data],
            ["RL-only"] + [cell(pick(rl, "K=", "mixed")) for _, rl in data],
            ["Ours"] + [cell(pick(on, "K=", "mixed")) for on, _ in data]]
    return ("### Table 3: mixed setting, training TV model (predictive IDM) vs. highway-env IDM\n\n" +
            md(["Method", "Merge, predictive IDM", "Merge, IDM", "Left turn, predictive IDM", "Left turn, IDM"], rows))


def regime_table(root):
    rows_csv = load(root, "hw_on")
    if rows_csv is None:
        return "### Table 4: missing hw_on"
    vtrs = sorted({float(r["v_tr"]) for r in rows_csv if r["setting"] == "mixed"})
    eps = [json.loads(line) for line in open(Path(root) / "hw_on" / "episodes.jsonl", encoding="utf-8")]
    eps = [e for e in eps if e["setting"] == "mixed"]
    gap, path = [], []
    for v in vtrs:
        es = [e for e in eps if e["v_tr_grid"] == v]
        lo = sum(e["gap"][0] for e in es) / len(es)
        hi = sum(e["gap"][1] for e in es) / len(es)
        gap.append(f"{lo:.0f}--{hi:.0f}")
        path.append(Counter(e["path"] for e in es).most_common(1)[0][0])
    rows = [["TV centre gap [m]"] + gap, ["Chosen path"] + path,
            ["Outcome [%]"] + [cell(pick(rows_csv, "K=", "mixed", v)) for v in vtrs],
            ["TTG [s]"] + [ttg(pick(rows_csv, "K=", "mixed", v)) for v in vtrs]]
    return "### Table 4: multi-regime merge, ours, mixed setting\n\n" + md(["Traffic speed v_tr [m/s]"] + [num(v) for v in vtrs], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="results/repro")
    a = ap.parse_args()
    fp = Path(a.root) / "fault.json"
    fault = json.loads(fp.read_text()) if fp.exists() else {}
    text = "\n\n".join([
        "# Report tables (success / collision / off-road / timeout [%], TTG [s] on successes)",
        scenario_table(a.root, "merge_on", "merge_rl", "merge", fault, "Table 1: dense merge"),
        scenario_table(a.root, "lt_on", "lt_rl", "left_turn", fault, "Table 2: unprotected left turn"),
        robustness_table(a.root), regime_table(a.root)]) + "\n"
    out = Path(a.root) / "report_tables.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"written {out}")


if __name__ == "__main__":
    main()
