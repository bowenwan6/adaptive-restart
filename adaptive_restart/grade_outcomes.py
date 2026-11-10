"""Grade Chen-format outcomes offline and summarise them (CPU; the only place gold is read).

    python -m adaptive_restart.grade_outcomes <run dir> --problems <problems.jsonl with gold> ...

Writes <run dir>/grades.jsonl (outcome_id, final_answer, correct, evaluation_version)
and <run dir>/summary.json. Outcomes are never modified.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .scoring import ExactScorer, TeamScorer


def load_outcomes(path: Path) -> list[dict]:
    rows, seen = [], set()
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue                     # torn last line
        if r["outcome_id"] not in seen:
            seen.add(r["outcome_id"])
            rows.append(r)
    return rows


def grade(rows, problems, scorer) -> list[dict]:
    cache = {}
    out = []
    for r in rows:
        if r["status"] != "ok":
            out.append({"outcome_id": r["outcome_id"], "final_answer": None, "correct": None,
                        "evaluation_version": scorer.version})
            continue
        p = problems[r["problem_id"]]
        key = (r["problem_id"], r["final_text"])
        if key not in cache:
            g = scorer.grade(p["gold"], r["final_text"], p["question"])
            cache[key] = (g.extracted, g.correct)
        extracted, correct = cache[key]
        out.append({"outcome_id": r["outcome_id"], "final_answer": extracted, "correct": correct,
                    "evaluation_version": scorer.version})
    return out


def summarise(rows, grades, states) -> dict:
    g = {x["outcome_id"]: x for x in grades}
    cell = defaultdict(lambda: {"n": 0, "correct": 0, "charged": 0, "infeasible": 0, "reasons": defaultdict(int)})
    per_state = defaultdict(lambda: defaultdict(list))
    for r in rows:
        pos = states[r["state_id"]]["spent_tokens"]
        c = cell[(r["action"], r["finish"], pos)]
        if r["status"] != "ok":
            c["infeasible"] += 1
            continue
        ok = bool(g[r["outcome_id"]]["correct"])
        c["n"] += 1
        c["correct"] += ok
        c["charged"] += r["total_charged_tokens"]
        c["reasons"][r["finish_reason"]] += 1
        per_state[(r["state_id"], r["finish"] if r["action"] != "stop" else "any")][r["action"]].append(ok)
    table = []
    for (action, finish, pos), c in sorted(cell.items()):
        table.append({"action": action, "finish": finish, "spent": pos, "outcomes": c["n"],
                      "accuracy": round(c["correct"] / c["n"], 4) if c["n"] else None,
                      "mean_total_charged": round(c["charged"] / c["n"], 1) if c["n"] else None,
                      "infeasible": c["infeasible"], "finish_reasons": dict(c["reasons"])})
    # Restart vs Continue on the same state, same finish: share of states where Restart's Q is higher.
    versus = defaultdict(lambda: {"states": 0, "restart_better": 0, "continue_better": 0, "tie": 0})
    stop_q = {sid: v["stop"] for (sid, f), v in per_state.items() if f == "any" and "stop" in v}
    for (sid, finish), v in per_state.items():
        if finish == "any" or "restart" not in v or "continue" not in v:
            continue
        qr, qc = sum(v["restart"]) / len(v["restart"]), sum(v["continue"]) / len(v["continue"])
        key = (finish, states[sid]["spent_tokens"])
        versus[key]["states"] += 1
        versus[key]["restart_better" if qr > qc else "continue_better" if qc > qr else "tie"] += 1
    best = defaultdict(lambda: defaultdict(int))
    for (sid, finish), v in per_state.items():
        if finish == "any" or sid not in stop_q:
            continue
        qs = {a: sum(x) / len(x) for a, x in v.items()}
        qs["stop"] = sum(stop_q[sid]) / len(stop_q[sid])
        top = max(qs.values())
        winners = [a for a, q in qs.items() if q == top]
        best[finish]["+".join(sorted(winners))] += 1
    return {"cells": table,
            "restart_vs_continue": [{"finish": f, "spent": p, **v} for (f, p), v in sorted(versus.items())],
            "best_action_by_state": {f: dict(v) for f, v in best.items()}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--problems", type=Path, nargs="+", required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--scorer", choices=["team", "exact"], default="team")
    parser.add_argument("--sc-repo")
    args = parser.parse_args(argv)
    problems = {}
    for path in args.problems:
        for line in path.read_text().splitlines():
            d = json.loads(line)
            problems[d["uid"]] = d
    states = {}
    for line in args.states.read_text().splitlines():
        d = json.loads(line)
        states[d["state_id"]] = {"spent_tokens": d["spent_tokens"], "problem_id": d["problem_id"]}
    rows = load_outcomes(args.run_dir / "outcomes.jsonl")
    scorer = TeamScorer(args.sc_repo) if args.scorer == "team" else ExactScorer()
    grades = grade(rows, problems, scorer)
    with (args.run_dir / "grades.jsonl").open("w") as f:
        for x in grades:
            f.write(json.dumps(x) + "\n")
    summary = {"evaluation_version": scorer.version, "outcomes": len(rows), **summarise(rows, grades, states)}
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["restart_vs_continue"], indent=1))
    print(json.dumps(summary["best_action_by_state"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
