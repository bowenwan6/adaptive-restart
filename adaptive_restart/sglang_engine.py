"""Engine over a running SGLang server (``POST /generate`` with exact input IDs).

Same ``generate(requests)`` surface as ``VLLMEngine``. Requests are sent in
small batches from a thread pool so the server keeps a large running batch;
its radix cache shares the prompt and prefix across actions on one state.

Seeds: SGLang applies per-request ``sampling_seed`` only with
``--enable-deterministic-inference`` (much slower). Without it the request seed
is a rollout index only; samples are independent but a rerun does not repeat
tokens. ``seeded`` records which mode was used.
"""

from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

from .engine import Completion, Request, render_prompt_ids, single_token_id

EOS_IDS = (151645, 151643)


class SGLangEngine:
    def __init__(self, url: str, tokenizer_path: str, *, temperature: float, top_p: float, top_k: int,
                 template: str | None = None, batch: int = 32, workers: int = 16, seeded: bool = False,
                 timeout: float = 7200.0):
        from transformers import AutoTokenizer

        self.url = url.rstrip("/")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.template = template
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.batch, self.workers, self.seeded, self.timeout = batch, workers, seeded, timeout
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

    def _post(self, chunk: Sequence[Request]) -> list[dict]:
        body = json.dumps({"input_ids": [list(r.context) for r in chunk],
                           "sampling_params": [self._params(r) for r in chunk]}).encode()
        req = urllib.request.Request(self.url + "/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            out = json.loads(resp.read())
        return out if isinstance(out, list) else [out]

    def generate(self, requests: Sequence[Request]) -> list[list[Completion]]:
        if not requests:
            return []
        if any(r.n != 1 for r in requests):
            raise ValueError("SGLangEngine sends n=1 requests only")
        chunks = [requests[i:i + self.batch] for i in range(0, len(requests), self.batch)]
        with ThreadPoolExecutor(self.workers) as pool:
            outs = [o for part in pool.map(self._post, chunks) for o in part]
        return [[self._convert(r, o)] for r, o in zip(requests, outs)]

    def _convert(self, request: Request, out: dict) -> Completion:
        meta = out.get("meta_info", {})
        ids = list(out["output_ids"])
        fin = meta.get("finish_reason") or {}
        kind, matched = fin.get("type"), fin.get("matched")
        if kind == "abort":
            raise RuntimeError(f"request aborted: {fin}")
        if kind == "stop" and isinstance(matched, int) and ids[-1:] != [matched]:
            ids.append(matched)            # the stop token was sampled; keep and charge it
        if len(ids) > request.max_tokens:
            raise RuntimeError(f"server returned {len(ids)} > {request.max_tokens} tokens")
        self.stats["requests"] += 1
        self.stats["prompt_tokens"] += meta.get("prompt_tokens", 0)
        self.stats["cached_tokens"] += meta.get("cached_tokens", 0)
        self.stats["completion_tokens"] += meta.get("completion_tokens", 0)
        return Completion(ids, "length" if kind == "length" else "stop", matched)
