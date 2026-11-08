"""Generation engines.

``VLLMEngine`` runs on a GPU; ``adaptive_restart.fake.FakeEngine`` runs the
same pipeline on a CPU for tests and dry runs. Every call continues *exact
token IDs*: a prefix is never decoded and re-encoded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol as TypingProtocol
from typing import Sequence

from .protocol import Protocol, user_prompt


@dataclass(frozen=True)
class Request:
    context: tuple[int, ...]
    max_tokens: int
    seed: int
    n: int = 1
    stop_at_think_end: bool = False
    logprobs: int | None = None
    stop: tuple[str, ...] = ()


@dataclass
class Completion:
    token_ids: list[int]
    finish_reason: str                              # "stop" or "length"
    stop_reason: int | str | None = None            # token id / string that stopped it
    token_logprobs: list[float] | None = None       # logprob of each sampled token
    top_logprobs: list[list[float]] | None = None   # descending top-k logprobs per position


class Engine(TypingProtocol):
    protocol: Protocol
    think_start_id: int
    think_end_id: int

    def prompt_ids(self, question: str) -> list[int]: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str: ...
    def generate(self, requests: Sequence[Request]) -> list[list[Completion]]: ...


def single_token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} must be one token, got {ids}")
    return ids[0]


def render_prompt_ids(tokenizer, template: str, question: str) -> list[int]:
    """Same calls as the team's backends: one user message, thinking on, no system message."""
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt(template, question)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    return list(tokenizer(chat, add_special_tokens=False)["input_ids"])


class VLLMEngine:
    """Batched generation through vLLM's offline API, with prefix caching on.

    Not runnable on CPU. Check these on the first GPU smoke run:
    * whether a stop token in ``stop_token_ids`` (``</think>``) is included in
      ``token_ids`` (``_convert`` appends it when only ``stop_reason`` shows it);
    * prompt token IDs equal the team's stored ``prompt_token_ids``;
    * ``RequestOutput.num_cached_tokens`` is large for probe requests.
    """

    def __init__(self, protocol: Protocol, template: str, *, max_model_len: int = 10240,
                 gpu_memory_utilization: float = 0.90, max_num_seqs: int | None = None,
                 enforce_eager: bool = False, show_progress: bool = True):
        from vllm import LLM   # lazy: CPU tests never import vLLM

        kwargs = dict(
            model=protocol.model_name, revision=protocol.model_revision,
            tokenizer_revision=protocol.model_revision, dtype=protocol.dtype,
            max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True, seed=protocol.base_seed, enforce_eager=enforce_eager,
        )
        if max_num_seqs is not None:
            kwargs["max_num_seqs"] = max_num_seqs
        self.llm = LLM(**kwargs)
        self.protocol = protocol
        self.template = template
        self.show_progress = show_progress
        self.tokenizer = self.llm.get_tokenizer()
        self.think_start_id = single_token_id(self.tokenizer, "<think>")
        self.think_end_id = single_token_id(self.tokenizer, "</think>")
        # Prefix-cache bookkeeping, reported in run_stats.json.
        self.stats = {"requests": 0, "prompt_tokens": 0, "cached_prompt_tokens": 0}

    def prompt_ids(self, question: str) -> list[int]:
        return render_prompt_ids(self.tokenizer, self.template, question)

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def generate(self, requests: Sequence[Request]) -> list[list[Completion]]:
        if not requests:
            return []
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        p = self.protocol
        params = [
            SamplingParams(
                n=r.n, temperature=p.temperature, top_p=p.top_p, top_k=p.top_k,
                max_tokens=r.max_tokens, seed=r.seed, logprobs=r.logprobs,
                stop=list(r.stop) or None,
                stop_token_ids=[self.think_end_id] if r.stop_at_think_end else None,
            )
            for r in requests
        ]
        prompts = [TokensPrompt(prompt_token_ids=list(r.context)) for r in requests]
        outputs = self.llm.generate(prompts, params, use_tqdm=self.show_progress)
        for request, out in zip(requests, outputs):
            self.stats["requests"] += 1
            self.stats["prompt_tokens"] += len(request.context)
            self.stats["cached_prompt_tokens"] += getattr(out, "num_cached_tokens", None) or 0
        return [[self._convert(c) for c in out.outputs] for out in outputs]

    def _convert(self, c) -> Completion:
        ids = list(c.token_ids)
        token_lp = top = None
        if c.logprobs is not None:
            token_lp, top = [], []
            for token, entry in zip(ids, c.logprobs):
                token_lp.append(entry[token].logprob if token in entry else math.nan)
                top.append(sorted((lp.logprob for lp in entry.values()), reverse=True))
        if c.stop_reason == self.think_end_id and ids[-1:] != [self.think_end_id]:
            # The delimiter was generated; keep and charge it even if hidden.
            ids.append(self.think_end_id)
            if token_lp is not None:
                token_lp.append(math.nan)
                top.append([])
        return Completion(ids, c.finish_reason, c.stop_reason, token_lp, top)
