"""Check an SGLang server's logprobs against the vLLM statistics the forecaster was trained on.

(a) Teacher forcing. Send prompt + stored thinking tokens of a few dev
    trajectories, recompute the per-chunk mean logprob and top-5 entropy from
    the server's input logprobs, and compare them with the chunk_stats stored
    when vLLM collected those trajectories.
(b) Sampling. Sample new tokens with output logprobs, then teacher-force the
    same tokens. Output and input logprobs must agree, so the semantics that (a)
    checks are the ones a collection sees.

    python scripts/check_sglang_logprobs.py --url http://127.0.0.1:30000 \\
        --run runs/pat_dev_1_100 --out check_logprobs.json

Exit code 0 when both checks pass. GPU node only: it needs a running server.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adaptive_restart.data import read_problems  # noqa: E402
from adaptive_restart.engine import render_prompt_ids  # noqa: E402
from adaptive_restart.features import chunk_statistics  # noqa: E402
from adaptive_restart.pat import read_jsonl  # noqa: E402
from adaptive_restart.protocol import Protocol, load_prompt_template  # noqa: E402


def post(url: str, body: dict, timeout: float = 900.0):
    req = urllib.request.Request(url.rstrip("/") + "/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def get(url: str, path: str):
    try:
        with urllib.request.urlopen(url.rstrip("/") + path, timeout=30) as resp:
            return json.loads(resp.read())
    except Exception as exc:   # informational only
        return {"error": repr(exc)}


def sampling(protocol: Protocol, max_new: int) -> dict:
    return {"temperature": protocol.temperature, "top_p": protocol.top_p, "top_k": protocol.top_k,
            "max_new_tokens": max_new, "skip_special_tokens": False, "no_stop_trim": True}


def _values(entry) -> list[float]:
    return sorted((float(a[0]) for a in (entry or []) if a and a[0] is not None), reverse=True)


def teacher_force(url, protocol, prompt, tokens, top_k=5):
    """The server's input logprobs for `tokens` after `prompt`: (token logprobs, top-k lists)."""
    out = post(url, {"input_ids": list(prompt) + list(tokens), "sampling_params": sampling(protocol, 1),
                     "return_logprob": True, "logprob_start_len": len(prompt),
                     "top_logprobs_num": top_k, "return_text_in_logprobs": False})
    out = out[0] if isinstance(out, list) else out
    meta = out["meta_info"]
    entries, tops = meta["input_token_logprobs"], meta.get("input_top_logprobs") or []
    ids = [e[1] for e in entries]
    for offset in range(3):
        if ids[offset:offset + len(tokens)] == list(tokens):
            break
    else:
        raise RuntimeError(f"input logprob ids do not line up with the forced tokens: "
                           f"{ids[:4]} vs {list(tokens[:4])}")
    span = range(offset, offset + len(tokens))
    lps = [math.nan if entries[i][0] is None else float(entries[i][0]) for i in span]
    top = [_values(tops[i]) if i < len(tops) else [] for i in span]
    return lps, top


def _summary(diffs: list[float]) -> dict:
    absd = sorted(abs(d) for d in diffs if not math.isnan(d))
    if not absd:
        return {"n": 0}
    return {"n": len(absd), "median_abs": statistics.median(absd), "max_abs": absd[-1],
            "p90_abs": absd[min(len(absd) - 1, int(0.9 * len(absd)))],
            "mean_signed": statistics.fmean(d for d in diffs if not math.isnan(d))}


def check_stored(url, protocol, tok, template, run: Path, n: int, max_chunks: int) -> dict:
    problems = {p.uid: p for p in read_problems(run / "problems.jsonl")}
    path = run / "trajectories.graded.jsonl"
    trajs = read_jsonl(path if path.exists() else run / "trajectories.jsonl")
    chunk = protocol.chunk
    picked = [t for t in trajs if t.j == 0 and t.think_len >= 2 * chunk][:n]
    decode = lambda ids, skip=True: tok.decode(list(ids), skip_special_tokens=skip)  # noqa: E731
    d_lp, d_ent, rows = [], [], []
    for t in picked:
        prompt = render_prompt_ids(tok, template, problems[t.uid].question)
        if len(prompt) != t.prompt_len:
            raise RuntimeError(f"{t.uid}: prompt has {len(prompt)} tokens, stored {t.prompt_len}")
        length = (min(t.think_len, max_chunks * chunk) // chunk) * chunk
        tokens = t.gen_ids[:length]
        lps, top = teacher_force(url, protocol, prompt, tokens)
        new = chunk_statistics(tokens, lps, top, chunk, decode)
        for s_new, s_old in zip(new, t.chunk_stats):
            if s_new["start"] != s_old["start"] or s_new["n"] != s_old["n"]:
                continue
            a = s_new["mean_logprob"] - s_old["mean_logprob"]
            b = s_new["mean_entropy"] - s_old["mean_entropy"]
            d_lp.append(a)
            d_ent.append(b)
            rows.append({"uid": t.uid, "start": s_new["start"],
                         "stored_logprob": s_old["mean_logprob"], "server_logprob": s_new["mean_logprob"],
                         "stored_entropy": s_old["mean_entropy"], "server_entropy": s_new["mean_entropy"]})
    return {"trajectories": len(picked), "chunks": rows,
            "chunk_mean_logprob": _summary(d_lp), "chunk_mean_entropy": _summary(d_ent)}


def check_sampling(url, protocol, tok, template, run: Path, n: int, sample_tokens: int) -> dict:
    problems = read_problems(run / "problems.jsonl")[:n]
    d_tok, d_top1 = [], []
    for p in problems:
        prompt = render_prompt_ids(tok, template, p.question)
        out = post(url, {"input_ids": prompt, "sampling_params": sampling(protocol, sample_tokens),
                         "return_logprob": True, "logprob_start_len": -1, "top_logprobs_num": 5,
                         "return_text_in_logprobs": False})
        out = out[0] if isinstance(out, list) else out
        meta = out["meta_info"]
        ids, entries = list(out["output_ids"]), meta["output_token_logprobs"]
        tops = meta.get("output_top_logprobs") or []
        k = min(len(ids), len(entries))
        if [e[1] for e in entries[:k]] != ids[:k]:
            raise RuntimeError("output logprob ids do not line up with output_ids")
        in_lps, in_top = teacher_force(url, protocol, prompt, ids[:k])
        for i in range(k):
            if entries[i][0] is not None:
                d_tok.append(float(entries[i][0]) - in_lps[i])
            out_top = _values(tops[i]) if i < len(tops) else []
            if out_top and in_top[i]:
                d_top1.append(out_top[0] - in_top[i][0])
    return {"problems": len(problems), "token_logprob": _summary(d_tok), "top1_logprob": _summary(d_top1)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--run", type=Path, required=True, help="a vLLM PAT run dir (manifest, problems, trajectories)")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--max-chunks", type=int, default=4)
    parser.add_argument("--sample-tokens", type=int, default=256)
    parser.add_argument("--tol", type=float, default=0.02, help="largest allowed median absolute difference")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    protocol = Protocol.from_json(args.run / "manifest.json")
    tok = AutoTokenizer.from_pretrained(protocol.model_name, revision=protocol.model_revision)
    template = load_prompt_template()
    stored = check_stored(args.url, protocol, tok, template, args.run, args.n, args.max_chunks)
    sampled = check_sampling(args.url, protocol, tok, template, args.run, args.n, args.sample_tokens)

    def ok(summary) -> bool:
        return summary.get("n", 0) > 0 and summary["median_abs"] <= args.tol

    checks = {"stored_logprob": ok(stored["chunk_mean_logprob"]),
              "stored_entropy": ok(stored["chunk_mean_entropy"]),
              "sampling_vs_forced": ok(sampled["token_logprob"])}
    report = {"pass": all(checks.values()), "checks": checks, "tol": args.tol,
              "stored": stored, "sampled": sampled,
              "server_info": get(args.url, "/get_server_info")}
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    brief = {k: v for k, v in report.items() if k not in ("stored", "server_info")}
    brief["stored"] = {k: stored[k] for k in ("trajectories", "chunk_mean_logprob", "chunk_mean_entropy")}
    print(json.dumps(brief, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
