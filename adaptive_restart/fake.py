"""Deterministic CPU stand-ins for tests and ``--fake`` dry runs. Never for results.

The toy model has a hidden per-problem difficulty ``need``: an answer forced
after p thinking tokens is right once p >= need. Each trajectory (its request
seed) thinks for a seed-dependent length and closes ``</think>`` unless
seed % 4 == 0, in which case it runs to the token limit.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

from .engine import Completion, Request
from .protocol import Protocol, user_prompt

THINK_START, THINK_END, IM_END = 151667, 151668, 151645
_SPECIAL = {"<think>": THINK_START, "</think>": THINK_END, "<|im_end|>": IM_END}
_SPECIAL_BY_ID = {v: k for k, v in _SPECIAL.items()}
_OFFSET = 1000
_ANSWER_TAIL = "Final answer:"


def _stable(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "big")


class FakeTokenizer:
    """Lossless toy tokenizer: delimiters are single tokens, other text is one token per character.

    Like Qwen3, ``<think>``/``</think>`` survive ``skip_special_tokens``; ``<|im_end|>`` does not.
    """

    def encode(self, text: str) -> list[int]:
        ids, i = [], 0
        while i < len(text):
            for piece, token in _SPECIAL.items():
                if text.startswith(piece, i):
                    ids.append(token)
                    i += len(piece)
                    break
            else:
                ids.append(_OFFSET + ord(text[i]))
                i += 1
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out = []
        for token in ids:
            if token in _SPECIAL_BY_ID:
                if not (skip_special_tokens and token == IM_END):
                    out.append(_SPECIAL_BY_ID[token])
            else:
                out.append(chr(token - _OFFSET))
        return "".join(out)


class FakeEngine:
    def __init__(self, protocol: Protocol, template: str, gold_by_question: dict[str, str]):
        self.protocol = protocol
        self.template = template
        self.tokenizer = FakeTokenizer()
        self.think_start_id, self.think_end_id = THINK_START, THINK_END
        self.gold_by_question = dict(gold_by_question)
        self._prompts: dict[tuple[int, ...], str] = {}
        self.calls: list[Request] = []

    # -- tokenizer surface -------------------------------------------------
    def prompt_ids(self, question: str) -> list[int]:
        text = f"<|im_start|>user\n{user_prompt(self.template, question)}<|im_end|>\n<|im_start|>assistant\n"
        ids = self.encode(text)
        self._prompts[tuple(ids)] = question
        return ids

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens)

    # -- hidden toy dynamics -----------------------------------------------
    def need(self, question: str) -> int:
        return 600 + (_stable("need", question) % 6) * 500

    def think_length(self, question: str, seed: int) -> int:
        return 300 + (_stable("len", question, seed) % 12) * 400

    @staticmethod
    def ends(seed: int) -> bool:
        return seed % 4 != 0

    def _split(self, context: tuple[int, ...]) -> tuple[str, list[int]]:
        for prompt, question in self._prompts.items():
            if context[:len(prompt)] == prompt:
                return question, list(context[len(prompt):])
        raise KeyError("context does not start with a registered prompt")

    def _body(self, count: int) -> list[int]:
        ids, k = [], 0
        while len(ids) < count:
            text = "Wait, maybe not. " if k % 7 == 6 else "Let me think step by step. "
            ids.extend(self.encode(text))
            k += 1
        return ids[:count]

    # -- generation --------------------------------------------------------
    def generate(self, requests: Sequence[Request]) -> list[list[Completion]]:
        results = []
        for request in requests:
            self.calls.append(request)
            question, generated = self._split(request.context)
            results.append([self._sample(question, generated, request, i) for i in range(request.n)])
        return results

    def _sample(self, question: str, generated: list[int], request: Request, i: int) -> Completion:
        if not generated:
            return self._think(question, request)
        if self.decode(generated[-20:], skip_special_tokens=False).endswith(_ANSWER_TAIL):
            return self._probe(question, generated, request, i)
        if generated[-1] == THINK_END:
            return self._natural_answer(question, generated, request)
        raise ValueError("unsupported context for the fake engine")

    def _think(self, question: str, request: Request) -> Completion:
        seed, limit = request.seed, request.max_tokens
        if self.ends(seed):
            n = self.think_length(question, seed)
            ids = [THINK_START] + self._body(n - 2) + [THINK_END]
        else:
            ids = [THINK_START] + self._body(limit)
        finish, stop_reason = "length", None
        if len(ids) > limit:
            ids = ids[:limit]
        elif ids[-1] == THINK_END and request.stop_at_think_end:
            finish, stop_reason = "stop", THINK_END
        logprobs = [-0.3] * len(ids) if request.logprobs is not None else None
        top = [[-0.3, -2.0, -3.0, -4.0, -5.0]] * len(ids) if request.logprobs is not None else None
        return Completion(ids, finish, stop_reason, logprobs, top)

    def _probe(self, question: str, generated: list[int], request: Request, i: int) -> Completion:
        position = generated.index(THINK_END)      # thinking tokens kept before the forced close
        correct = position >= self.need(question)
        if (request.seed + i) % 5 == 0:
            correct = not correct
        answer = self.gold_by_question[question] if correct else str(7 + (position // 512) % 3)
        ids = self.encode(" " + answer)[: request.max_tokens]
        logprobs = [-0.05 if correct else -1.5] * len(ids) if request.logprobs is not None else None
        return Completion(ids, "stop", None, logprobs, None)

    def _natural_answer(self, question: str, generated: list[int], request: Request) -> Completion:
        correct = len(generated) - 1 >= self.need(question)
        answer = self.gold_by_question[question] if correct else "13"
        ids = self.encode(f"\n\nSo the work above settles it.\n\nFinal answer: {answer}") + [IM_END]
        finish = "stop"
        if len(ids) > request.max_tokens:
            ids, finish = ids[: request.max_tokens], "length"
        return Completion(ids, finish, None, None, None)
