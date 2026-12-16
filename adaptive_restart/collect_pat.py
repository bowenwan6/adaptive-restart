"""Collect probe-annotated trajectories (PAT) with vLLM, an SGLang server, or the toy engine (--fake).

    # MATH train dev set (forecaster training, threshold selection)
    python -m adaptive_restart.collect_pat --split dev --num-problems 100 --output runs/pat_dev100
    # MATH-500 evaluation slice used by the team (indices 10-109)
    python -m adaptive_restart.collect_pat --split test --start-index 10 --num-problems 100 \\
        --math500-jsonl ../budget_forcing/math500_test.jsonl --output runs/pat_test_10_109

    # Any problems.jsonl through a running SGLang server (check its logprobs first:
    # scripts/check_sglang_logprobs.py)
    python -m adaptive_restart.collect_pat --split test --problems-file problems.jsonl \\
        --engine sglang --sglang-url http://127.0.0.1:30000 --output runs/pat_x

Output directory: manifest.json, problems.jsonl, trajectories.jsonl (appended
per wave), pip_freeze.txt, run_stats.json. Re-running the same command
resumes; any change to code, protocol or problems is refused.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .data import load_math500, load_math_train_dev, read_problems, write_problems
from .manifest import build_manifest, resume_mismatches, write_pip_freeze
from .pat import append_jsonl, collect, read_jsonl, repair_partial_tail
from .protocol import REPO_ROOT, Protocol, load_prompt_template

DEFAULT_CONFIG = REPO_ROOT / "configs" / "qwen3_14b.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Collect probe-annotated trajectories")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-problems", type=int)
    parser.add_argument("--start-index", type=int, default=10,
                        help="test split: first MATH-500 index (the team slice is 10-109)")
    parser.add_argument("--dev-seed", type=int, default=0)
    parser.add_argument("--dev-levels", help="comma list, e.g. 'Level 3,Level 4,Level 5'")
    parser.add_argument("--math500-jsonl", type=Path,
                        help="pinned MATH-500 jsonl, e.g. ../budget_forcing/math500_test.jsonl")
    parser.add_argument("--problems-file", type=Path, help="use this problems.jsonl instead of loading data")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--trajectories", type=int)
    parser.add_argument("--max-think", type=int)
    parser.add_argument("--wave", type=int, default=128)
    parser.add_argument("--probe-group", type=int, default=24)
    parser.add_argument("--max-model-len", type=int, default=10240)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--fake", action="store_true", help="CPU dry run with the toy engine")
    parser.add_argument("--engine", choices=["vllm", "sglang"], default="vllm")
    parser.add_argument("--sglang-url", default="http://127.0.0.1:30000")
    parser.add_argument("--sglang-batch", type=int, default=32, help="requests per POST")
    parser.add_argument("--sglang-workers", type=int, default=16, help="concurrent POSTs")
    parser.add_argument("--logprob-mode", default="unchecked",
                        help="SGLang: logprob semantics found by scripts/check_sglang_logprobs.py "
                             "(recorded in the manifest)")
    args = parser.parse_args(argv)
    if args.problems_file is None and not args.num_problems:
        parser.error("--num-problems is required unless --problems-file is given")
    return args


def load_problems(args):
    if args.problems_file is not None:
        return read_problems(args.problems_file)
    if args.split == "test":
        return load_math500(args.start_index, args.num_problems, jsonl=args.math500_jsonl)
    levels = tuple(s.strip() for s in args.dev_levels.split(",")) if args.dev_levels else None
    return load_math_train_dev(args.num_problems, seed=args.dev_seed, levels=levels,
                               math500_jsonl=args.math500_jsonl)


def generated_tokens(trajs) -> int:
    total = 0
    for t in trajs:
        total += len(t.gen_ids) + len(t.answer_ids or [])
        total += sum(len(s.token_ids) for p in t.probes for s in p.samples)
    return total


def main(argv=None) -> int:
    args = parse_args(argv)
    protocol = Protocol.from_json(args.config) if args.config and args.config.exists() else Protocol()
    protocol = protocol.with_overrides(model_name=args.model, model_revision=args.revision,
                                       trajectories_per_problem=args.trajectories,
                                       max_think_tokens=args.max_think)
    template = load_prompt_template()
    problems = load_problems(args)
    if args.engine == "sglang" and not args.fake:
        engine_info = {"name": "sglang", "batch": args.sglang_batch, "workers": args.sglang_workers,
                       "seeded": False, "logprob_mode": args.logprob_mode}
    else:
        engine_info = {"name": "fake" if args.fake else "vllm", "max_model_len": args.max_model_len,
                       "gpu_memory_utilization": args.gpu_memory_utilization,
                       "max_num_seqs": args.max_num_seqs}

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest_path, traj_path = out / "manifest.json", out / "trajectories.jsonl"
    manifest = build_manifest(protocol, kind=f"pat-{args.split}", problems=problems, engine=engine_info)
    done = set()
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        changed = resume_mismatches(old, manifest)
        if changed:
            raise SystemExit(f"Resume refused, changed: {changed}. Use a new --output directory.")
        repair_partial_tail(traj_path)
        if traj_path.exists():
            done = {t.key for t in read_jsonl(traj_path)}
        old.setdefault("resumed_utc", []).append(manifest["created_utc"])
        manifest = old
    else:
        write_problems(out / "problems.jsonl", problems)
        write_pip_freeze(out / "pip_freeze.txt")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[pat] {len(problems)} problems x {protocol.trajectories_per_problem} trajectories; "
          f"{len(done)} already done; protocol {protocol.hash()}")

    if args.fake:
        from .fake import FakeEngine
        engine = FakeEngine(protocol, template, {p.question: p.gold for p in problems})
    elif args.engine == "sglang":
        from .sglang_engine import SGLangEngine
        engine = SGLangEngine(args.sglang_url, protocol.model_name, revision=protocol.model_revision,
                              temperature=protocol.temperature, top_p=protocol.top_p,
                              top_k=protocol.top_k, template=template, batch=args.sglang_batch,
                              workers=args.sglang_workers, protocol=protocol,
                              logprob_mode=args.logprob_mode)
    else:
        from .engine import VLLMEngine
        engine = VLLMEngine(protocol, template, max_model_len=args.max_model_len,
                            gpu_memory_utilization=args.gpu_memory_utilization,
                            max_num_seqs=args.max_num_seqs)

    start = time.perf_counter()
    new = collect(engine, problems, protocol, wave=args.wave, probe_group=args.probe_group,
                  skip=done, on_wave=lambda trajs: append_jsonl(traj_path, trajs))
    seconds = time.perf_counter() - start
    tokens = generated_tokens(new)
    stats = {
        "new_trajectories": len(new),
        "seconds": seconds,
        "generated_tokens": tokens,
        "generated_tokens_per_second": tokens / seconds if seconds > 0 else None,
        "natural_end_rate": sum(t.ended for t in new) / len(new) if new else None,
        "mean_think_tokens": sum(t.think_len for t in new) / len(new) if new else None,
        "missing_think_start": sum(not t.has_think_start for t in new),
        "engine_stats": getattr(engine, "stats", None),   # prompt vs prefix-cached tokens
    }
    (out / "run_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
