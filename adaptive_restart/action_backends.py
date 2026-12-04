"""One small interface over the backends the Restart action can be given.

The controller passes the same backend to every action and to the shared
policy. Restart needs only two things from it: encode a piece of text, and
sample from exact token IDs until EOS or a token cap (no forced length, no
stop at ``</think>``). Three backend shapes are accepted as they are:

* ``continue_from_state(state, num_samples, max_new_tokens, seed)``: the
  Transformers backend of the self-consistency repository;
* ``generate(prefix, limit, seed, stop_on_think_end, *, temperature, top_p, top_k)``
  returning a chunk with ``ids``, ``reason`` and ``seconds``: the Transformers
  backend of the budget-forcing repository;
* ``generate(requests)``: this repository's engines (vLLM, SGLang, test fakes).

Token IDs are never decoded and re-encoded.
"""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Sequence

from .engine import Request

# Qwen3 special tokens.
THINK_START, THINK_END = 151667, 151668
IM_END, END_OF_TEXT = 151645, 151643
EOS_IDS = frozenset({IM_END, END_OF_TEXT})

IDENTITY_FIELDS = ("model_name", "model_revision", "tokenizer_fingerprint",
                   "generation_signature", "enable_thinking")


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_p: float
    top_k: int


@dataclass
class Generation:
    token_ids: list[int]
    finish_reason: str          # "eos" or "length"
    seconds: float = 0.0


def _identity(backend) -> dict:
    """Model identity the backend reports, for comparison with a state's fields."""
    out = {}
    for name in IDENTITY_FIELDS:
        value = getattr(backend, name, None)
        if callable(value):
            value = value()
        if value is not None:
            out[name] = value
    return out


class ActionBackend:
    """Base adapter. ``backend`` is the object the controller passed in."""

    kind = "base"

    def __init__(self, backend):
        self.backend = backend

    def identity(self) -> dict:
        return {}

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def _generate(self, context: list[int], max_new_tokens: int, seed: int,
                  sampling: Sampling) -> Generation:
        raise NotImplementedError

    def generate(self, context: Sequence[int], max_new_tokens: int, seed: int,
                 sampling: Sampling) -> Generation:
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        out = self._generate(list(context), max_new_tokens, seed, sampling)
        return _checked(out, max_new_tokens)


def _checked(out: Generation, max_new_tokens: int) -> Generation:
    ids = out.token_ids
    if (not isinstance(ids, list) or not 0 < len(ids) <= max_new_tokens
            or any(type(t) is not int or t < 0 for t in ids)):
        raise ValueError("backend returned an invalid token sequence")
    if out.finish_reason not in ("eos", "length"):
        raise ValueError(f"backend returned finish reason {out.finish_reason!r}")
    if out.finish_reason == "eos" and ids[-1] not in EOS_IDS:
        raise ValueError("backend reported EOS but the last token is not EOS")
    if not isinstance(out.seconds, (int, float)) or not math.isfinite(out.seconds) or out.seconds < 0:
        raise ValueError("backend returned an invalid latency")
    return out


class StateBackend(ActionBackend):
    """Backends with ``continue_from_state``: the context becomes a state with an empty prefix."""

    kind = "continue_from_state"

    def identity(self) -> dict:
        return _identity(self.backend)

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self.backend.tokenizer.encode(text, add_special_tokens=False)]

    def _generate(self, context, max_new_tokens, seed, sampling):
        ident = _identity(self.backend)
        # Only the attributes continue_from_state reads. Identity comes from the
        # backend itself, so its own check passes for this action-internal context.
        view = SimpleNamespace(
            problem_id="restart-action-stage", question="", dataset_index=None,
            model_name=ident.get("model_name"), model_revision=ident.get("model_revision"),
            tokenizer_fingerprint=ident.get("tokenizer_fingerprint"),
            generation_signature=ident.get("generation_signature"),
            enable_thinking=ident.get("enable_thinking", True),
            prompt_token_ids=tuple(context), prefix_token_ids=(),
            total_budget=max_new_tokens, spent_tokens=0, remaining_tokens=max_new_tokens,
            temperature=sampling.temperature, top_p=sampling.top_p, top_k=sampling.top_k,
            seed=seed, finish_reason="initial", has_thinking_end=False, candidate_answer=None,
        )
        result = self.backend.continue_from_state(view, num_samples=1, max_new_tokens=max_new_tokens,
                                                  seed=seed)
        return Generation([int(t) for t in result["generated_token_ids"][0]],
                          result["finish_reasons"][0], float(result.get("latency") or 0.0))


class ChunkBackend(ActionBackend):
    """Backends with ``generate(prefix, limit, seed, stop_on_think_end, ...)`` returning a chunk."""

    kind = "generate_chunk"

    def identity(self) -> dict:
        return _identity(self.backend)

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self.backend.encode(text)]

    def _generate(self, context, max_new_tokens, seed, sampling):
        chunk = self.backend.generate(context, max_new_tokens, seed, stop_on_think_end=False,
                                      temperature=sampling.temperature, top_p=sampling.top_p,
                                      top_k=sampling.top_k)
        return Generation([int(t) for t in chunk.ids], chunk.reason,
                          float(getattr(chunk, "seconds", 0.0) or 0.0))


class EngineBackend(ActionBackend):
    """This repository's engines. They fix sampling when built, so it must match the protocol."""

    kind = "engine"

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self.backend.encode(text)]

    def _engine_sampling(self):
        b = self.backend
        for source in (b, getattr(b, "protocol", None)):
            if source is not None and all(hasattr(source, k) for k in ("temperature", "top_p", "top_k")):
                return source.temperature, source.top_p, source.top_k
        return None

    def _generate(self, context, max_new_tokens, seed, sampling):
        engine = self._engine_sampling()
        if engine is not None and tuple(engine) != (sampling.temperature, sampling.top_p, sampling.top_k):
            raise ValueError(f"engine samples with {engine}, the action protocol asks for "
                             f"{(sampling.temperature, sampling.top_p, sampling.top_k)}")
        start = time.perf_counter()
        out = self.backend.generate([Request(context=tuple(context), max_tokens=max_new_tokens,
                                             seed=seed)])[0][0]
        # Thinking-end is not a stop here, so "stop" means the model's own EOS.
        return Generation([int(t) for t in out.token_ids],
                          "eos" if out.finish_reason == "stop" else "length", time.perf_counter() - start)


def action_backend(backend) -> ActionBackend:
    """Wrap ``backend`` for the Restart action; the original object still goes to the shared policy."""
    if isinstance(backend, ActionBackend):
        adapter = backend
    elif callable(getattr(backend, "continue_from_state", None)) and hasattr(backend, "tokenizer"):
        adapter = StateBackend(backend)
    else:
        generate, encode = getattr(backend, "generate", None), getattr(backend, "encode", None)
        if not callable(generate) or not callable(encode):
            raise TypeError("backend needs continue_from_state(...), or generate(...) and encode(text)")
        params = list(inspect.signature(generate).parameters)
        if params[:1] == ["requests"]:
            adapter = EngineBackend(backend)
        elif params[:2] == ["prefix", "limit"]:
            adapter = ChunkBackend(backend)
        else:
            raise TypeError(f"unsupported generate signature: {params}")
    if adapter.encode("</think>") != [THINK_END]:
        raise ValueError("backend tokenizer does not map </think> to the Qwen3 token 151668")
    return adapter
