"""Train the forecaster on dev PAT, replay every rule on test PAT, build Restart tables. CPU only.

    python -m adaptive_restart.evaluate \\
        --dev runs/pat_dev300/trajectories.graded.jsonl \\
        --test runs/pat_test_10_109/trajectories.graded.jsonl --out results/eval_v1

    # Frozen forecaster (no training, no CV): only the test file is needed
    python -m adaptive_restart.evaluate --forecaster results/eval_v1_short/forecaster.json \\
        --test runs/pat_x/trajectories.graded.jsonl --lambdas 0 --out results/eval_x

Writes forecaster.json, cv_metrics.json (unless frozen), pareto.csv (one row
per budget x rule), pareto_j0.csv (the same on trajectory j=0 only, one run
per problem), outcomes.csv (one row per trajectory x budget x rule),
restart_values_{forced,natural}.csv, restart_summary.json and summary.json.
Thresholds (lambda, confidence) are swept on the test file for the Pareto
plot; choose operating points on dev before quoting a single number.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .forecaster import HORIZONS, Forecaster, build_examples, cross_validate
from .pat import group_by_uid, read_jsonl
from .policy import ConfidenceStop, ForecastStop, NeverStop, OracleStop, replay, single_natural, summarize
from .protocol import Protocol
from .restart import restart_value_rows, summarize_restart


def _floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _protocol_for(path: Path, explicit: Path | None) -> Protocol:
    source = explicit or path.parent / "manifest.json"
    return Protocol.from_json(source)


def pareto_rows(test_trajs, protocol: Protocol, model, lambdas, confidences,
                answer_mode: str = "short") -> list[dict]:
    groups = group_by_uid(test_trajs)
    rules = [("fixed", None, NeverStop()), ("oracle", None, OracleStop())]
    rules += [("confidence", c, ConfidenceStop(protocol, min_prob=c)) for c in confidences]
    rules += [("forecast", lam, ForecastStop(model, lam, protocol)) for lam in lambdas]
    rows = []
    for budget in protocol.budgets:
        entries = [("single_natural", None, lambda t, b=budget: single_natural(t, b))]
        entries += [(name, param, lambda t, b=budget, r=rule: replay(t, b, r, protocol, answer_mode))
                    for name, param, rule in rules]
        for name, param, run in entries:
            outcomes = {uid: [run(t) for t in trajs] for uid, trajs in groups.items()}
            s = summarize(outcomes)
            rows.append({"budget": budget, "rule": name, "param": param, "accuracy": s["accuracy"],
                         "mean_tokens": s["mean_tokens"], "mean_probe_tokens": s["mean_probe_tokens"],
                         "answer_coverage": s["answer_coverage"], "problems": s["problems"],
                         "trajectories": s["trajectories"], "reasons": json.dumps(s["reasons"])})
    return rows


def outcome_rows(test_trajs, protocol: Protocol, model, lambdas, answer_mode: str = "short") -> list[dict]:
    rules = [("fixed", None, NeverStop()), ("oracle", None, OracleStop())]
    rules += [("forecast", lam, ForecastStop(model, lam, protocol)) for lam in lambdas]
    rows = []
    for budget in protocol.budgets:
        for t in test_trajs:
            entries = [("single_natural", None, single_natural(t, budget))]
            entries += [(name, param, replay(t, budget, rule, protocol, answer_mode))
                        for name, param, rule in rules]
            for name, param, o in entries:
                rows.append({"uid": t.uid, "j": t.j, "budget": budget, "rule": name, "param": param,
                             "correct": o.correct, "tokens": o.tokens, "probe_tokens": o.probe_tokens,
                             "stop_position": o.stop_position, "reason": o.reason})
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train forecaster, replay rules, Restart tables")
    parser.add_argument("--dev", type=Path, nargs="*", default=[],
                        help="graded dev trajectories (one or more runs); not needed with --forecaster")
    parser.add_argument("--forecaster", type=Path,
                        help="frozen forecaster.json: no training and no CV on --dev")
    parser.add_argument("--test", type=Path, required=True, help="graded test trajectories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path,
                        help="default: manifest.json next to the first --dev, else next to --test")
    parser.add_argument("--hidden", type=int, default=0, help="0 = logistic, >0 = MLP width")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--lambdas", default="0,1e-5,3e-5,1e-4,3e-4,1e-3")
    parser.add_argument("--confidences", default="0.5,0.7,0.8,0.9,0.95")
    parser.add_argument("--answer-mode", choices=["short", "natural"], default="short",
                        help="answer of a trace that closes </think> itself (see policy.replay)")
    args = parser.parse_args(argv)
    if not args.dev and args.forecaster is None:
        parser.error("--dev is required unless --forecaster is given")

    protocol = _protocol_for(args.dev[0] if args.dev else args.test, args.protocol)
    for path in [*args.dev[1:], args.test]:
        if (path.parent / "manifest.json").exists() and _protocol_for(path, None).hash() != protocol.hash():
            raise SystemExit(f"{path} used a different protocol")
    test = read_jsonl(args.test)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.forecaster is not None:
        model = Forecaster.load(args.forecaster)
        if tuple(model.horizons) != tuple(HORIZONS):
            raise SystemExit(f"frozen forecaster horizons {model.horizons} != {HORIZONS}")
        trained = args.forecaster.parent / "summary.json"      # written when it was trained
        if trained.exists():
            trained_hash = json.loads(trained.read_text(encoding="utf-8")).get("protocol_hash")
            if trained_hash and trained_hash != protocol.hash():
                raise SystemExit(f"forecaster was trained under protocol {trained_hash}, "
                                 f"test uses {protocol.hash()}")
        cv, n_dev = None, None
    else:
        dev = [t for path in args.dev for t in read_jsonl(path)]
        X, Y, M, groups, _ = build_examples(dev, protocol)
        cv = cross_validate(X, Y, M, groups, k=args.folds, hidden=args.hidden)
        model = Forecaster(hidden=args.hidden).fit(X, Y, M)
        n_dev = int(len(X))
        (args.out / "cv_metrics.json").write_text(json.dumps(cv, indent=2), encoding="utf-8")
    model.save(args.out / "forecaster.json")

    lambdas, confidences = _floats(args.lambdas), _floats(args.confidences)
    rows = pareto_rows(test, protocol, model, lambdas, confidences, args.answer_mode)
    _write_csv(args.out / "pareto.csv", rows)
    rows_j0 = pareto_rows([t for t in test if t.j == 0], protocol, model, lambdas, confidences,
                          args.answer_mode)
    _write_csv(args.out / "pareto_j0.csv", rows_j0)
    _write_csv(args.out / "outcomes.csv", outcome_rows(test, protocol, model, lambdas, args.answer_mode))

    restart = {}
    for finish in ("forced", "natural"):
        values = restart_value_rows(test, protocol, finish=finish, answer_mode=args.answer_mode)
        _write_csv(args.out / f"restart_values_{finish}.csv", values)
        restart[finish] = summarize_restart(values) if values else []
    (args.out / "restart_summary.json").write_text(json.dumps(restart, indent=2), encoding="utf-8")

    summary = {
        "protocol_hash": protocol.hash(),
        "answer_mode": args.answer_mode,
        "inputs": {"dev": [{"path": str(p), "sha256": _sha256(p)} for p in args.dev],
                   "test": {"path": str(args.test), "sha256": _sha256(args.test)}},
        "frozen_forecaster": ({"path": str(args.forecaster), "sha256": _sha256(args.forecaster)}
                              if args.forecaster is not None else None),
        "dev_examples": n_dev, "horizons": list(HORIZONS), "hidden": model.hidden,
        "cv_metrics": cv, "restart": restart,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"dev_examples": n_dev, "pareto_rows": len(rows), "cv": cv}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
