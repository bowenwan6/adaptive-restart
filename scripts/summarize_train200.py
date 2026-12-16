"""One table for the slides: shared train200, Adaptive replay next to the SC summaries.

    python scripts/summarize_train200.py --eval out/eval_natural out/eval_short \\
        --sc-results ../self-consistency/results/team_train200_sc --out out/slide_table.md

Reads pareto.csv (all trajectories, mean over the runs of each problem) and
pareto_j0.csv (trajectory j = 0 only: one run per problem, as SC and BF report)
from each evaluate output. Accuracy is over trajectories; tokens are charged
tokens (thinking + probes + inserted text + answer). These are PAT replay
numbers, not an online run: no latency. CPU only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RULES = [("single_natural", None, "Single, natural end (no forcing)"),
         ("fixed", None, "Forced answer at B"),
         ("forecast", 0.0, "Adaptive, lambda = 0 (team main)"),
         ("forecast", 1e-4, "Adaptive, lambda = 1e-4"),
         ("oracle", None, "Oracle stop (upper bound)")]


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _find(rows, budget, rule, param):
    for r in rows:
        if int(r["budget"]) != budget or r["rule"] != rule:
            continue
        if param is None or (r["param"] not in ("", None) and abs(float(r["param"]) - param) < 1e-12):
            return r
    return None


def table(rows, budgets) -> list[str]:
    head = "| Method | " + " | ".join(f"B={b}" for b in budgets) + " |"
    lines = [head, "|---|" + "---:|" * len(budgets)]
    for rule, param, label in RULES:
        cells = []
        for b in budgets:
            r = _find(rows, b, rule, param)
            cells.append("-" if r is None else
                         f"{100 * float(r['accuracy']):.1f}% / {float(r['mean_tokens']):.0f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--eval", type=Path, nargs="+", required=True)
    parser.add_argument("--sc-results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budgets", default="1024,2048,4096", help="budgets to show (the team's three)")
    args = parser.parse_args(argv)
    wanted = {int(b) for b in args.budgets.split(",") if b.strip()}

    out, data = [], {}
    for directory in args.eval:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        for name, label in (("pareto_j0.csv", "one run per problem (j = 0)"),
                            ("pareto.csv", "mean over all runs of each problem")):
            rows = _read(directory / name)
            budgets = sorted({int(r["budget"]) for r in rows} & wanted)
            n = rows[0]["problems"], rows[0]["trajectories"]
            out.append(f"## answer mode {summary['answer_mode']}, {label}: "
                       f"{n[0]} problems, {n[1]} trajectories")
            out.append("accuracy / mean charged tokens; PAT replay, no latency")
            out += table(rows, budgets) + [""]
            data[f"{summary['answer_mode']}/{name}"] = rows
    if args.sc_results and args.sc_results.exists():
        out.append("## SC (online, Modal 1x L40S, N = 2, B/2 per sample, no forced answer)")
        out.append("| B | correct | accuracy | mean generated tokens | truncation | mean latency |")
        out.append("|---:|---:|---:|---:|---:|---:|")
        for path in sorted(args.sc_results.glob("b*.summary.json")):
            s = json.loads(path.read_text(encoding="utf-8"))
            out.append(f"| {s['total_budget']} | {s['correct']}/{s['problems']} | {100 * s['accuracy']:.1f}% | "
                       f"{s['average_generated_tokens']:.0f} | {100 * s['truncation_rate']:.1f}% | "
                       f"{s['average_request_latency_seconds']:.1f} s |")
        out.append("B = 4096 is not in the SC repository yet (its README: not verified).")
    text = "\n".join(out) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
