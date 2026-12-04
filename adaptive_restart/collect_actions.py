"""Build shared states from PAT trajectories (the input of every action).

    python -m adaptive_restart.collect_actions states --pat runs/x/trajectories.jsonl \\
        --problems problems_nogold.jsonl --tokenizer <model dir> --cuts 512,1024,2048 \\
        --budget 4096 --out states.jsonl

Needs the Qwen3 tokenizer. No gold is read or written. Each state is P plus the
first p generated tokens of a trajectory, for every cut p that ends before both
``</think>`` and the end of the trajectory. The controller then calls
``actions.run_action`` on each state. The batched collector of the 2026-11-10
run, with its built-in finishes, is at commit aabd799.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .actions import state_id_for
from .engine import render_prompt_ids
from .protocol import load_prompt_template

MODEL_NAME = "Qwen/Qwen3-14B"
MODEL_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"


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
    args = parser.parse_args(argv)
    return build_states(args)


if __name__ == "__main__":
    raise SystemExit(main())
