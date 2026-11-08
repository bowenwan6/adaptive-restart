"""Grade a PAT run on CPU with the team scorer.

    python -m adaptive_restart.grade runs/pat_dev100

Reads problems.jsonl and trajectories.jsonl from the run directory and
writes trajectories.graded.jsonl plus grade.json (scorer provenance, counts).
Probe text is graded as everything after </think>: the forced answer prefix
("\\n\\nFinal answer:") followed by the sampled line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import read_problems
from .pat import read_jsonl, write_jsonl
from .protocol import Protocol
from .scoring import ExactScorer, TeamScorer


def grade_trajectories(trajs, problems_by_uid, scorer, protocol: Protocol):
    cache: dict[tuple[str, str], tuple[str | None, bool]] = {}

    def grade(uid, text):
        key = (uid, text)
        if key not in cache:
            problem = problems_by_uid[uid]
            result = scorer.grade(problem.gold, text, problem.question)
            cache[key] = (result.extracted, result.correct)
        return cache[key]

    for t in trajs:
        for probe in t.probes:
            lead = protocol.after_think_force_text if probe.kind == "end" else protocol.answer_prefix_text
            for sample in probe.samples:
                sample.extracted, sample.correct = grade(t.uid, lead + sample.text)
        if t.answer_text is not None:
            t.answer_extracted, t.answer_correct = grade(t.uid, t.answer_text)
    return trajs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--scorer", choices=["team", "exact"], default="team",
                        help="'exact' is for --fake dry runs only")
    parser.add_argument("--sc-repo", type=Path, help="self_consistency checkout (default: sibling)")
    args = parser.parse_args(argv)

    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    protocol = Protocol.from_dict(manifest["protocol"])
    problems = {p.uid: p for p in read_problems(args.run_dir / "problems.jsonl")}
    trajs = read_jsonl(args.run_dir / "trajectories.jsonl", allow_partial_tail=True)
    scorer = TeamScorer(args.sc_repo) if args.scorer == "team" else ExactScorer()
    grade_trajectories(trajs, problems, scorer, protocol)
    write_jsonl(args.run_dir / "trajectories.graded.jsonl", trajs)

    finished = [t for t in trajs if t.ended]
    summary = {
        "scorer": scorer.name,
        "scorer_version": scorer.version,
        "scorer_provenance": scorer.provenance,
        "trajectories": len(trajs),
        "problems": len({t.uid for t in trajs}),
        "natural_end_rate": len(finished) / len(trajs) if trajs else None,
        "natural_answer_accuracy": (sum(bool(t.answer_correct) for t in finished) / len(finished)
                                    if finished else None),
        "probes": sum(len(t.probes) for t in trajs),
    }
    (args.run_dir / "grade.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
