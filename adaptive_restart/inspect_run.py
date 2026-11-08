"""Health report for a PAT run -- read this after the first smoke run.

    python -m adaptive_restart.inspect_run runs/smoke_dev5

Prints and saves inspect.json: thinking lengths, natural-end rate, which token
closes thinking, probe accuracy by position and (if graded) how often the
short end-probe answer agrees with the model's own written answer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .features import answer_key, normalize_answer
from .pat import group_by_uid, read_jsonl
from .policy import NeverStop, replay, single_natural, summarize
from .protocol import Protocol


def report(trajs, protocol: Protocol) -> dict:
    lengths = np.array([t.think_len for t in trajs])
    ended = [t for t in trajs if t.ended]
    out = {
        "trajectories": len(trajs),
        "problems": len({t.uid for t in trajs}),
        "think_tokens_quartiles": np.percentile(lengths, [25, 50, 75]).tolist() if len(trajs) else None,
        "natural_end_rate": len(ended) / len(trajs) if trajs else None,
        "missing_think_start": sum(not t.has_think_start for t in trajs),
        "closing_token_ids": sorted({t.gen_ids[-1] for t in ended}),
        "finish_reasons": {r: sum(t.finish_reason == r for t in trajs) for r in {t.finish_reason for t in trajs}},
        "mean_probe_tokens": float(np.mean([len(s.token_ids) for t in trajs for p in t.probes for s in p.samples]))
        if any(t.probes for t in trajs) else None,
    }
    graded = all(s.correct is not None for t in trajs for p in t.probes for s in p.samples)
    out["graded"] = graded
    if not graded:
        return out
    by_position: dict[int, list[float]] = {}
    for t in trajs:
        for p in t.probes:
            if p.kind == "grid":
                by_position.setdefault(p.position, []).append(p.mean_correct())
    out["grid_probe_accuracy"] = {pos: float(np.mean(v)) for pos, v in sorted(by_position.items())}
    pairs = [(t, t.end_probe()) for t in ended if t.answer_correct is not None and t.end_probe()]
    if pairs:
        out["end_probe_vs_natural"] = {
            "n": len(pairs),
            "same_answer": float(np.mean([answer_key(e.samples[0]) == normalize_answer(t.answer_extracted)
                                          for t, e in pairs])),
            "same_correctness": float(np.mean([bool(e.samples[0].correct) == bool(t.answer_correct)
                                               for t, e in pairs])),
        }
    groups = group_by_uid(trajs)
    out["by_budget"] = {}
    for budget in protocol.budgets:
        out["by_budget"][budget] = {
            "single_natural": summarize({u: [single_natural(t, budget) for t in g] for u, g in groups.items()}),
            "fixed_forced": summarize({u: [replay(t, budget, NeverStop(), protocol) for t in g]
                                       for u, g in groups.items()}),
        }
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Health report for a PAT run")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    protocol = Protocol.from_json(args.run_dir / "manifest.json")
    graded = args.run_dir / "trajectories.graded.jsonl"
    source = graded if graded.exists() else args.run_dir / "trajectories.jsonl"
    result = report(read_jsonl(source, allow_partial_tail=True), protocol)
    result["source"] = str(source)
    text = json.dumps(result, indent=2, default=str)
    (args.run_dir / "inspect.json").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
