"""Build shared states from PAT trajectories, then collect Chen-format outcomes.

    # 1. states (needs the Qwen3 tokenizer; no gold anywhere)
    python -m adaptive_restart.collect_actions states --pat runs/x/trajectories.jsonl \\
        --problems problems_nogold.jsonl --tokenizer <model dir> --cuts 512,1024,2048 \\
        --budget 4096 --out states.jsonl

    # 2. outcomes from a running SGLang server (resumable; stops starting waves at --deadline)
    python -m adaptive_restart.collect_actions run --states states.jsonl --out <dir> \\
        --tokenizer <model dir> --url http://127.0.0.1:30000 --seeds 0,1,2,3

Outcomes go to <dir>/outcomes.jsonl, one line per (state, action, seed, finish).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .actions import FINISHES, ActionProtocol, Job, run_actions, state_id_for
from .engine import render_prompt_ids
from .protocol import load_prompt_template

MODEL_NAME = "Qwen/Qwen3-14B"
MODEL_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def build_states(args) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    template = load_prompt_template()
    questions = {}
    for line in Path(args.problems).read_text().splitlines():
        row = json.loads(line)
        if "gold" in row:
            raise SystemExit("problems file must not contain gold")
        questions[row["uid"]] = row["question"]
    cuts = [int(c) for c in args.cuts.split(",")]
    think_end = tok.convert_tokens_to_ids("</think>")
    n_written = n_skipped = 0
    seen_uids = []
    with open(args.out, "w") as f:
        for line in Path(args.pat).read_text().splitlines():
            t = json.loads(line)
            if t["j"] != args.j:
                continue
            if t["uid"] not in seen_uids:
                if args.num_problems and len(seen_uids) >= args.num_problems:
                    continue
                seen_uids.append(t["uid"])
            prompt = render_prompt_ids(tok, template, questions[t["uid"]])
            if len(prompt) != t["prompt_len"]:
                raise SystemExit(f"prompt length mismatch for {t['uid']}: {len(prompt)} != {t['prompt_len']}")
            gen = t["gen_ids"]
            for p in cuts:
                prefix = gen[:p]
                if len(gen) <= p or think_end in prefix or p >= args.budget:
                    n_skipped += 1
                    continue
                state = {
                    "state_id": state_id_for(prompt, prefix, args.budget, p),
                    "problem_id": t["uid"], "question": questions[t["uid"]],
                    "prompt_ids": prompt, "prefix_ids": prefix,
                    "total_budget": args.budget, "spent_tokens": p,
                    "model_name": MODEL_NAME, "model_revision": MODEL_REVISION, "enable_thinking": True,
                    "source": {"kind": "pat", "file": Path(args.pat).parent.name, "uid": t["uid"],
                               "j": t["j"], "trajectory_seed": t["seed"], "position": p},
                }
                f.write(json.dumps(state) + "\n")
                n_written += 1
    print(f"states written={n_written} skipped={n_skipped} problems={len(seen_uids)}")
    return 0


def _load_done(path: Path) -> set[str]:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                done.add(json.loads(line)["outcome_id"])
            except (json.JSONDecodeError, KeyError):
                pass          # a torn last line from an interrupted run
    return done


def collect(args) -> int:
    from .actions import outcome_id
    from .sglang_engine import SGLangEngine

    protocol = ActionProtocol(delta=args.delta, finish_reserve=args.finish_reserve,
                              answer_max_tokens=args.answer_max_tokens, restart_mode=args.restart_mode,
                              restart_finish_keeps_earlier=args.restart_finish_keeps_earlier)
    phash = protocol.hash()
    engine = SGLangEngine(args.url, args.tokenizer, temperature=protocol.temperature,
                          top_p=protocol.top_p, top_k=protocol.top_k, batch=args.batch, workers=args.workers)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    states = [json.loads(l) for l in Path(args.states).read_text().splitlines()]
    if args.max_states:
        states = states[:args.max_states]
    actions = args.actions.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    finishes = tuple(args.finishes.split(","))
    outcomes_path = out / "outcomes.jsonl"
    done = _load_done(outcomes_path)
    manifest = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "argv": sys.argv, "action_protocol": protocol.to_dict(), "protocol_hash": phash,
        "states_file": args.states,
        "states_sha256": hashlib.sha256(Path(args.states).read_bytes()).hexdigest(),
        "model_name": MODEL_NAME, "model_revision": MODEL_REVISION, "engine": "sglang-server",
        "seeded": engine.seeded, "git_commit": _git_commit(), "python": platform.python_version(),
    }
    (out / f"manifest_{manifest['created_utc']}.json").write_text(json.dumps(manifest, indent=2))

    def jobs_for(state):
        jobs = []
        for action in actions:
            fins = ("answer_now",) if action == "stop" else finishes
            for seed in seeds:
                ids = [outcome_id(state["state_id"], action, seed, f, phash) for f in fins]
                if not all(i in done for i in ids):
                    jobs.append(Job(state, action, seed, fins))
        return jobs

    deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00")) if args.deadline else None
    lock = threading.Lock()
    waves = [states[i:i + args.wave] for i in range(0, len(states), args.wave)]
    progress = {"waves": 0, "outcomes": 0, "start": time.time()}

    def run_wave(index_and_wave):
        index, wave = index_and_wave
        if deadline and datetime.now(timezone.utc) >= deadline:
            return
        jobs = [j for s in wave for j in jobs_for(s)]
        if not jobs:
            return
        t0 = time.time()
        results = run_actions(engine, protocol, jobs)
        with lock:
            with outcomes_path.open("a") as f:
                for r in results:
                    f.write(json.dumps(r) + "\n")
                f.flush()
            progress["waves"] += 1
            progress["outcomes"] += len(results)
            gen = sum(r["delta_generated_tokens"] for r in results)
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}] wave {index + 1}/{len(waves)} jobs={len(jobs)} "
                  f"outcomes={len(results)} gen_tokens={gen} {time.time() - t0:.0f}s "
                  f"total_outcomes={progress['outcomes']} stats={engine.stats}", flush=True)

    with ThreadPoolExecutor(args.parallel_waves) as pool:
        list(pool.map(run_wave, enumerate(waves)))
    stats = {**engine.stats, "waves_done": progress["waves"], "outcomes_written": progress["outcomes"],
             "seconds": round(time.time() - progress["start"], 1),
             "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (out / f"run_stats_{manifest['created_utc']}.json").write_text(json.dumps(stats, indent=2))
    print("DONE", json.dumps(stats))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("states")
    s.add_argument("--pat", required=True)
    s.add_argument("--problems", required=True)
    s.add_argument("--tokenizer", required=True)
    s.add_argument("--cuts", default="512,1024,2048")
    s.add_argument("--budget", type=int, default=4096)
    s.add_argument("--j", type=int, default=0)
    s.add_argument("--num-problems", type=int)
    s.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--states", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--tokenizer", required=True)
    r.add_argument("--url", default="http://127.0.0.1:30000")
    r.add_argument("--actions", default="restart,continue,stop")
    r.add_argument("--seeds", default="0,1,2,3")
    r.add_argument("--finishes", default=",".join(FINISHES))
    r.add_argument("--delta", type=int, default=512)
    r.add_argument("--finish-reserve", type=int, default=512)
    r.add_argument("--answer-max-tokens", type=int, default=1024)
    r.add_argument("--restart-mode", default="informed")
    r.add_argument("--restart-finish-keeps-earlier", action="store_true",
                   help="let the finish still see the earlier attempt (the 2026-11-10 run did)")
    r.add_argument("--max-states", type=int)
    r.add_argument("--wave", type=int, default=40)
    r.add_argument("--parallel-waves", type=int, default=2)
    r.add_argument("--batch", type=int, default=32)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--deadline", help="UTC time after which no new wave starts, e.g. 2026-11-10T20:35:00Z")
    args = parser.parse_args(argv)
    return build_states(args) if args.cmd == "states" else collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
