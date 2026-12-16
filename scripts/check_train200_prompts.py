"""Check the shared train200 package against this repository before a run.

Same prompt template (sha256), the same problem order in problems.jsonl and
prompts_nogold.jsonl, and the same prompt token IDs when this repository
renders each question.

    python scripts/check_train200_prompts.py \\
        --package path/to/shared_baseline_train200_v1 --out check_prompts.json

Exit code 0 when everything matches. Loads the tokenizer, so run it on the node.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adaptive_restart.engine import render_prompt_ids  # noqa: E402
from adaptive_restart.protocol import PROMPT_PATH, Protocol, load_prompt_template  # noqa: E402

DEFAULT_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "qwen3_14b.json")
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    protocol = Protocol.from_json(args.config).with_overrides(model_revision=args.revision)
    ours = hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()
    theirs = hashlib.sha256((args.package / "prompt.txt").read_bytes()).hexdigest()
    problems = _rows(args.package / "problems.jsonl")
    prompts = _rows(args.package / "prompts_nogold.jsonl")
    template = load_prompt_template()
    tok = AutoTokenizer.from_pretrained(protocol.model_name, revision=protocol.model_revision)

    order_ok = [p["uid"] for p in problems] == [p["uid"] for p in prompts]
    question_ok = all(a["question"] == b["question"] for a, b in zip(problems, prompts))
    mismatched = [row["uid"] for row in prompts
                  if render_prompt_ids(tok, template, row["question"]) != list(row["prompt_ids"])]
    report = {
        "template_sha256": {"ours": ours, "package": theirs, "protocol": protocol.prompt_sha256},
        "template_match": ours == theirs == protocol.prompt_sha256,
        "problems": len(problems), "prompts": len(prompts),
        "order_match": order_ok, "question_match": question_ok,
        "prompt_ids_mismatched": mismatched,
        "gold_present_in_problems": all("gold" in p for p in problems),
    }
    report["pass"] = (report["template_match"] and order_ok and question_ok and not mismatched
                      and len(problems) == len(prompts) == 200)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
