"""Engine over a running SGLang server (``POST /generate`` with exact input IDs).

Same ``generate(requests)`` surface as ``VLLMEngine``. Requests are sent in
small batches from a thread pool so the server keeps a large running batch;
its radix cache shares the prompt and prefix across requests on one trace.

A request with ``n > 1`` is sent as n requests with the same context (the
radix cache serves the shared prefix) and the n completions are regrouped.

Logprobs: ``Request.logprobs = k`` asks for the sampled token's logprob and
the top-k logprobs at every output position (``return_logprob``,
``top_logprobs_num``). Whether the server reports raw model logprobs or
temperature-scaled ones depends on how it was launched. The forecaster was
trained on PAT statistics from vLLM, so run ``scripts/check_sglang_logprobs.py``
against the server before collecting; ``logprob_mode`` records the result.

Seeds: SGLang applies per-request ``sampling_seed`` only with
``--enable-deterministic-inference`` (much slower). Without it the request seed
is a rollout index only; samples are independent but a rerun does not repeat
tokens. ``seeded`` records which mode was used.
"""

from __future__ import annotations

import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Sequence

from .engine import Completion, Request, render_prompt_ids, single_token_id

EOS_IDS = (151645, 151643)


class SGLangEngine:
    def __init__(self, url: str, tokenizer_path: str, *, temperature: float, top_p: float, top_k: int,
                 template: str | None = None, batch: int = 32, workers: int = 16, seeded: bool = False,
                 timeout: float = 7200.0, revision: str | None = None, protocol=None,
                 logprob_mode: str = "unchecked"):
        from transformers import AutoTokenizer

        self.url = url.rstrip("/")
        kwargs = {"revision": revision} if revision else {}
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, **kwargs)
        self.template = template
        self.protocol = protocol
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.batch, self.workers, self.seeded, self.timeout = batch, workers, seeded, timeout
        self.logprob_mode = logprob_mode
        self.think_start_id = single_token_id(self.tokenizer, "<think>")
        self.think_end_id = single_token_id(self.tokenizer, "</think>")
        self.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}

    def prompt_ids(self, question: str) -> list[int]:
        return render_prompt_ids(self.tokenizer, self.template, question)

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def _params(self, r: Request) -> dict:
        p = {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k,
             "max_new_tokens": r.max_tokens, "skip_special_tokens": False, "no_stop_trim": True}
        if r.stop_at_think_end:
            p["stop_token_ids"] = [self.think_end_id]
        if r.stop:
            p["stop"] = list(r.stop)
        if self.seeded:
            p["sampling_seed"] = r.seed
        return p

    def _body(self, chunk: Sequence[Request]) -> dict:
        body = {"input_ids": [list(r.context) for r in chunk],
                "sampling_params": [self._params(r) for r in chunk]}
        if any(r.logprobs for r in chunk):
            body["return_logprob"] = [bool(r.logprobs) for r in chunk]
            body["top_logprobs_num"] = [int(r.logprobs or 0) for r in chunk]
            body["logprob_start_len"] = [-1 for _ in chunk]        # output tokens only
            body["return_text_in_logprobs"] = False
        return body

    def _post(self, chunk: Sequence[Request]) -> list[dict]:
        data = json.dumps(self._body(chunk)).encode()
        req = urllib.request.Request(self.url + "/generate", data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            out = json.loads(resp.read())
        return out if isinstance(out, list) else [out]

    def generate(self, requests: Sequence[Request]) -> list[list[Completion]]:
        if not requests:
            return []
        flat, owners = [], []
        for i, r in enumerate(requests):
            for k in range(r.n):
                flat.append(replace(r, n=1, seed=r.seed + k) if r.n > 1 else r)
                owners.append(i)
        chunks = [flat[i:i + self.batch] for i in range(0, len(flat), self.batch)]
        with ThreadPoolExecutor(self.workers) as pool:
            outs = [o for part in pool.map(self._post, chunks) for o in part]
        if len(outs) != len(flat):
            raise RuntimeError(f"server returned {len(outs)} outputs for {len(flat)} requests")
        grouped: list[list[Completion]] = [[] for _ in requests]
        for r, o, owner in zip(flat, outs, owners):
            grouped[owner].append(self._convert(r, o))
        return grouped

    def _convert(self, request: Request, out: dict) -> Completion:
        meta = out.get("meta_info", {})
        ids = list(out["output_ids"])
        fin = meta.get("finish_reason") or {}
        kind, matched = fin.get("type"), fin.get("matched")
        if kind == "abort":
            raise RuntimeError(f"request aborted: {fin}")

        token_lp = top = None
        if request.logprobs:
            entries = list(meta.get("output_token_logprobs") or [])
            tops = list(meta.get("output_top_logprobs") or [])
            if (len(entries) == len(ids) - 1 and kind == "stop" and isinstance(matched, int)
                    and ids[-1:] == [matched]):
                entries.append([None, matched, None])   # the stop token is in ids without a logprob
            if len(entries) != len(ids):
                raise RuntimeError(f"logprobs for {len(entries)} of {len(ids)} output tokens")
            token_lp, top = [], []
            for pos, (token, entry) in enumerate(zip(ids, entries)):
                if entry[1] != token:
                    raise RuntimeError(f"logprob entry {pos} is for token {entry[1]}, output has {token}")
                token_lp.append(math.nan if entry[0] is None else float(entry[0]))
                alts = tops[pos] if pos < len(tops) and tops[pos] else []
                top.append(sorted((float(a[0]) for a in alts if a and a[0] is not None), reverse=True))

        if kind == "stop" and isinstance(matched, int) and ids[-1:] != [matched]:
            ids.append(matched)            # the stop token was sampled; keep and charge it
            if token_lp is not None:
                token_lp.append(math.nan)
                top.append([])
        if len(ids) > request.max_tokens:
            raise RuntimeError(f"server returned {len(ids)} > {request.max_tokens} tokens")
        self.stats["requests"] += 1
        self.stats["prompt_tokens"] += meta.get("prompt_tokens", 0)
        self.stats["cached_tokens"] += meta.get("cached_tokens", 0)
        self.stats["completion_tokens"] += meta.get("completion_tokens", 0)
        return Completion(ids, "length" if kind == "length" else "stop", matched, token_lp, top)
