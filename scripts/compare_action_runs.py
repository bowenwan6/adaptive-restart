"""Per-state comparison of actions across graded runs (main + fresh_restart).

usage: compare_runs.py <main dir> <fresh dir> <states.jsonl>
Prints, per finish and spent position: mean Q for continue / informed restart /
fresh restart / stop (v5 and lenient), with a paired difference and its
standard error across states (problems are clustered; se is per state, so a guide only).
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def load(d):
    d = Path(d)
    g = {json.loads(l)["outcome_id"]: json.loads(l) for l in (d / "grades.jsonl").read_text().splitlines()}
    rows = []
    for l in (d / "outcomes.jsonl").read_text().splitlines():
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if r["status"] == "ok":
            r["_c"] = bool(g[r["outcome_id"]]["correct"])
            r["_l"] = bool(g[r["outcome_id"]].get("correct_lenient"))
            rows.append(r)
    return rows


main_rows, fresh_rows, states_path = load(sys.argv[1]), load(sys.argv[2]), sys.argv[3]
spent = {json.loads(l)["state_id"]: json.loads(l)["spent_tokens"] for l in Path(states_path).read_text().splitlines()}
q = defaultdict(lambda: defaultdict(list))   # (state, finish) -> arm -> [(c, l, tokens)]
for r in main_rows:
    arm = "restart_informed" if r["action"] == "restart" else r["action"]
    fins = ("answer_now", "think_to_budget") if r["action"] == "stop" else (r["finish"],)
    for f in fins:
        q[(r["state_id"], f)][arm].append((r["_c"], r["_l"], r["total_charged_tokens"]))
for r in fresh_rows:
    q[(r["state_id"], r["finish"])]["restart_fresh"].append((r["_c"], r["_l"], r["total_charged_tokens"]))

arms = ("continue", "restart_informed", "restart_fresh", "stop")
for finish in ("answer_now", "think_to_budget"):
    print(f"\n== finish={finish}")
    for pos in sorted({spent[s] for (s, f) in q if f == finish}):
        cells = [v for (s, f), v in q.items() if f == finish and spent[s] == pos and all(a in v for a in arms)]
        if not cells:
            continue
        line = [f"spent={pos:5} states={len(cells):3}"]
        for a in arms:
            qc = sum(sum(x[0] for x in v[a]) / len(v[a]) for v in cells) / len(cells)
            ql = sum(sum(x[1] for x in v[a]) / len(v[a]) for v in cells) / len(cells)
            tok = sum(sum(x[2] for x in v[a]) / len(v[a]) for v in cells) / len(cells)
            line.append(f"{a}: {qc:.3f}/{ql:.3f} ({tok:.0f} tok)")
        diffs = [sum(x[1] for x in v["restart_informed"]) / len(v["restart_informed"])
                 - sum(x[1] for x in v["restart_fresh"]) / len(v["restart_fresh"]) for v in cells]
        m = sum(diffs) / len(diffs)
        se = math.sqrt(sum((d - m) ** 2 for d in diffs) / max(1, len(diffs) - 1) / len(diffs))
        line.append(f"informed-fresh (lenient) = {m:+.3f} ± {se:.3f}")
        print("  " + " | ".join(line))
