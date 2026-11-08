"""Per-chunk statistics of a thinking trace, and online features at a checkpoint.

``online_features(traj, position, ...)`` may only use what a live system has
after generating ``position`` thinking tokens: chunks that end at or before
``position`` and grid probes at or before it (sample 0 only, the one a live
policy would take). tests/test_features.py checks there is no lookahead.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Sequence

WAIT_PATTERN = re.compile(
    r"\b(?:Wait|Hmm|Alternatively|But wait|Let me (?:check|verify|double-check|re-check|reconsider))\b"
)

FEATURE_NAMES = (
    "pos_frac",          # position / max_think_tokens
    "prompt_len_k",      # prompt tokens / 1000
    "last_logprob",      # mean sampled-token logprob in the last complete chunk
    "last_entropy",      # mean top-k entropy in the last complete chunk
    "entropy_trend",     # last_entropy minus the mean of earlier chunks
    "last_wait_rate",    # "Wait"-like phrases per 1000 tokens, last chunk
    "cum_wait_rate",     # same, all complete chunks
    "probe_logprob",     # mean token logprob of the current probe answer
    "probe_has_answer",  # the current probe produced a non-empty answer
    "stable_run",        # consecutive grid probes ending now with the same answer (/8, capped)
    "switch_rate",       # answer changes / (probes - 1)
)
PROBE_FEATURES = ("probe_logprob", "probe_has_answer", "stable_run", "switch_rate")


def _mean(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    return sum(values) / len(values) if values else None


def chunk_statistics(ids: Sequence[int], token_logprobs, top_logprobs, chunk: int,
                     decode: Callable, top_k: int = 5) -> list[dict]:
    stats = []
    for start in range(0, len(ids), chunk):
        end = min(start + chunk, len(ids))
        entropies = []
        for top in (top_logprobs or [])[start:end]:
            values = [v for v in top[:top_k] if v is not None and not math.isnan(v)]
            if values:
                entropies.append(-sum(math.exp(v) * v for v in values))
        text = decode(ids[start:end], True)
        stats.append({
            "start": start,
            "n": end - start,
            "mean_logprob": _mean((token_logprobs or [])[start:end]),
            "mean_entropy": _mean(entropies),
            "waits": len(WAIT_PATTERN.findall(text)),
        })
    return stats


def normalize_answer(text: str | None) -> str:
    text = text or ""
    for token in ("\\left", "\\right", "\\!", "\\,", "$", " "):
        text = text.replace(token, "")
    return text.strip().rstrip(".").lower()


def answer_key(sample) -> str:
    """Comparable form of a probe answer: the graded extraction, else the raw first line."""
    return normalize_answer(sample.extracted if sample.extracted is not None else sample.text)


def online_features(traj, position: int, protocol, use_probes: bool = True) -> list[float]:
    chunk = protocol.chunk
    complete = [s for s in traj.chunk_stats if s["start"] + s["n"] <= position]
    last = complete[-1] if complete else None

    def get(stat, key):
        value = stat.get(key) if stat else None
        return 0.0 if value is None else float(value)

    last_entropy = get(last, "mean_entropy")
    earlier = [s["mean_entropy"] for s in complete[:-1] if s.get("mean_entropy") is not None]
    trend = last_entropy - sum(earlier) / len(earlier) if earlier and last else 0.0
    last_wait = 1000.0 * last["waits"] / last["n"] if last and last["n"] else 0.0
    seen = sum(s["n"] for s in complete)
    cum_wait = 1000.0 * sum(s["waits"] for s in complete) / seen if seen else 0.0

    probe_logprob = has_answer = stable = switch_rate = 0.0
    if use_probes:
        probes = [traj.probe_at(p, "grid") for p in range(chunk, position + 1, chunk)]
        probes = [p for p in probes if p is not None]
        if probes and probes[-1].position == position:
            current = probes[-1].samples[0]
            probe_logprob = current.mean_logprob if current.mean_logprob is not None else 0.0
            has_answer = 1.0 if answer_key(current) else 0.0
        answers = [answer_key(p.samples[0]) for p in probes]
        if answers and answers[-1]:
            run = 1
            for previous in reversed(answers[:-1]):
                if previous != answers[-1]:
                    break
                run += 1
            stable = min(run, 8) / 8.0
        if len(answers) > 1:
            changes = sum(a != b for a, b in zip(answers, answers[1:]))
            switch_rate = changes / (len(answers) - 1)

    return [
        position / protocol.max_think_tokens,
        traj.prompt_len / 1000.0,
        get(last, "mean_logprob"),
        last_entropy,
        trend,
        last_wait,
        cum_wait,
        probe_logprob,
        has_answer,
        stable,
        switch_rate,
    ]
