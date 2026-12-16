"""Probe-annotated trajectories (PAT): data model, collection and JSONL storage.

Collection per wave of trajectories:
1. think: one long generation per (problem, j), stopping at the model's own
   </think> or at max_think_tokens, with top-k logprobs for features;
2. natural answers for traces that closed </think> themselves;
3. probes from protocol.probe_plan(): the prefix kept, the answer channel
   forced open, a one-line short answer sampled. Requests for one trace go
   longest prefix first so vLLM's prefix cache serves the shorter ones.

Grading is a separate CPU step (adaptive_restart.grade) so the GPU never waits
on Math-Verify.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .engine import Engine, Request
from .features import chunk_statistics
from .protocol import Protocol, derive_seed, probe_plan, valid_prefix

PAT_FORMAT = 1


@dataclass
class ProbeSample:
    token_ids: list[int]
    text: str
    mean_logprob: float | None = None
    extracted: str | None = None
    correct: bool | None = None


@dataclass
class Probe:
    position: int
    kind: str                  # "grid" | "exhaust" | "end"
    forced_tokens: int         # inserted control tokens, charged
    samples: list[ProbeSample]

    def cost(self, sample: int = 0) -> int:
        return self.forced_tokens + len(self.samples[sample].token_ids)

    def mean_correct(self) -> float | None:
        values = [s.correct for s in self.samples]
        if not values or any(v is None for v in values):
            return None
        return sum(values) / len(values)


@dataclass
class Trajectory:
    uid: str
    j: int
    seed: int
    prompt_len: int
    gen_ids: list[int]
    ended: bool                # the model emitted </think> (last token of gen_ids)
    finish_reason: str
    has_think_start: bool
    chunk_stats: list[dict]
    probes: list[Probe] = field(default_factory=list)
    answer_ids: list[int] | None = None
    answer_text: str | None = None
    answer_finish_reason: str | None = None
    answer_extracted: str | None = None
    answer_correct: bool | None = None

    @property
    def key(self) -> tuple[str, int]:
        return (self.uid, self.j)

    @property
    def think_len(self) -> int:
        return len(self.gen_ids)

    def valid_prefix(self, position: int) -> bool:
        return valid_prefix(self.think_len, self.ended, position)

    def probe_at(self, position: int, kind: str) -> Probe | None:
        if getattr(self, "_index_size", -1) != len(self.probes):
            self._index = {(p.position, p.kind): p for p in self.probes}
            self._index_size = len(self.probes)
        return self._index.get((position, kind))

    def end_probe(self) -> Probe | None:
        return self.probe_at(self.think_len, "end") if self.ended else None

    def to_json(self) -> dict:
        data = asdict(self)
        data["format"] = PAT_FORMAT
        return data

    @classmethod
    def from_json(cls, data: dict) -> "Trajectory":
        data = dict(data)
        if data.pop("format", PAT_FORMAT) != PAT_FORMAT:
            raise ValueError("unsupported PAT format")
        probes = [
            Probe(p["position"], p["kind"], p["forced_tokens"], [ProbeSample(**s) for s in p["samples"]])
            for p in data.pop("probes")
        ]
        return cls(**data, probes=probes)


def _mean(values) -> float | None:
    values = [v for v in (values or []) if v is not None and not math.isnan(v)]
    return sum(values) / len(values) if values else None


def _first_line(text: str) -> str:
    return text.split("\n", 1)[0]


def check_forcing(engine: Engine, protocol: Protocol) -> tuple[list[int], list[int]]:
    force_ids = engine.encode(protocol.force_text)
    after_ids = engine.encode(protocol.after_think_force_text)
    if force_ids.count(engine.think_end_id) != 1:
        raise ValueError("force_text must encode to exactly one </think> token")
    if engine.think_end_id in after_ids:
        raise ValueError("after_think_force_text must not contain </think>")
    longest = max(len(force_ids), len(after_ids)) + protocol.probe_max_tokens
    if longest > protocol.answer_reserve:
        raise ValueError(f"forced text + probe answer needs {longest} tokens > answer_reserve "
                         f"{protocol.answer_reserve}; shorten the text or raise the reserve")
    return force_ids, after_ids


def collect(engine: Engine, problems, protocol: Protocol, *, wave: int = 128,
            probe_group: int = 24, skip: Iterable[tuple[str, int]] = (),
            on_wave: Callable[[list[Trajectory]], None] | None = None,
            log: Callable[[str], None] = print) -> list[Trajectory]:
    force_ids, after_ids = check_forcing(engine, protocol)
    prompts = {p.uid: engine.prompt_ids(p.question) for p in problems}
    skip = set(skip)
    # j-major: the first waves give every problem one trajectory (j = 0) before any gets a second,
    # so a run cut short by time still covers all problems once.
    todo = [(p, j) for j in range(protocol.trajectories_per_problem) for p in problems
            if (p.uid, j) not in skip]
    collected: list[Trajectory] = []
    for start in range(0, len(todo), wave):
        items = todo[start:start + wave]
        trajs = _think(engine, protocol, items, prompts)
        _natural_answers(engine, protocol, [t for t in trajs if t.ended], prompts)
        for g in range(0, len(trajs), probe_group):
            _probe(engine, protocol, trajs[g:g + probe_group], prompts, force_ids, after_ids)
        if on_wave is not None:
            on_wave(trajs)
        collected.extend(trajs)
        log(f"[pat] {start + len(items)}/{len(todo)} trajectories")
    return collected


def _think(engine, protocol, items, prompts) -> list[Trajectory]:
    requests = [
        Request(context=tuple(prompts[p.uid]), max_tokens=protocol.max_think_tokens,
                seed=derive_seed(protocol.base_seed, "think", p.uid, j),
                stop_at_think_end=True, logprobs=protocol.thinking_logprobs)
        for p, j in items
    ]
    trajs = []
    for (problem, j), request, samples in zip(items, requests, engine.generate(requests)):
        c = samples[0]
        ids = list(c.token_ids)
        trajs.append(Trajectory(
            uid=problem.uid, j=j, seed=request.seed, prompt_len=len(prompts[problem.uid]),
            gen_ids=ids, ended=bool(ids) and ids[-1] == engine.think_end_id,
            finish_reason=c.finish_reason,
            has_think_start=bool(ids) and ids[0] == engine.think_start_id,
            chunk_stats=chunk_statistics(ids, c.token_logprobs, c.top_logprobs,
                                         protocol.chunk, engine.decode),
        ))
    return trajs


def _natural_answers(engine, protocol, trajs, prompts) -> None:
    if not trajs:
        return
    requests = [
        Request(context=tuple(prompts[t.uid] + t.gen_ids),
                max_tokens=protocol.natural_answer_max_tokens,
                seed=derive_seed(protocol.base_seed, "answer", t.uid, t.j))
        for t in trajs
    ]
    for t, samples in zip(trajs, engine.generate(requests)):
        c = samples[0]
        t.answer_ids = list(c.token_ids)
        t.answer_text = engine.decode(c.token_ids, True)
        t.answer_finish_reason = c.finish_reason


def _probe(engine, protocol, trajs, prompts, force_ids, after_ids) -> None:
    jobs, requests = [], []
    for t in trajs:
        for position, kind in sorted(probe_plan(protocol, t.think_len, t.ended), reverse=True):
            if kind == "end":
                context, forced = prompts[t.uid] + t.gen_ids + after_ids, len(after_ids)
            else:
                context, forced = prompts[t.uid] + t.gen_ids[:position] + force_ids, len(force_ids)
            n = protocol.exhaust_probe_samples if kind == "exhaust" else protocol.grid_probe_samples
            jobs.append((t, position, kind, forced))
            requests.append(Request(
                context=tuple(context), max_tokens=protocol.probe_max_tokens,
                seed=derive_seed(protocol.base_seed, "probe", t.uid, t.j, position, kind),
                n=n, logprobs=1, stop=protocol.probe_stop,
            ))
    outputs = engine.generate(requests) if requests else []
    for (t, position, kind, forced), samples in zip(jobs, outputs):
        t.probes.append(Probe(position, kind, forced, [
            ProbeSample(token_ids=list(c.token_ids), text=_first_line(engine.decode(c.token_ids, True)),
                        mean_logprob=_mean(c.token_logprobs))
            for c in samples
        ]))
    for t in trajs:
        t.probes.sort(key=lambda p: (p.position, p.kind))


# -- storage -----------------------------------------------------------------

def append_jsonl(path: str | Path, trajs: Iterable[Trajectory]) -> None:
    with Path(path).open("a", encoding="utf-8") as handle:
        for t in trajs:
            handle.write(json.dumps(t.to_json(), ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_jsonl(path: str | Path, trajs: Iterable[Trajectory]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for t in trajs:
            handle.write(json.dumps(t.to_json(), ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def read_jsonl(path: str | Path, allow_partial_tail: bool = False) -> list[Trajectory]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    trajs = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            trajs.append(Trajectory.from_json(json.loads(line)))
        except json.JSONDecodeError:
            if allow_partial_tail and number == len(lines):
                break          # a crash mid-write; the next run regenerates it
            raise
    return trajs


def repair_partial_tail(path: str | Path) -> None:
    """Drop an incomplete last line left by a crash, so appends stay valid JSONL."""
    path = Path(path)
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        with path.open("r+b") as handle:
            handle.truncate(cut)


def group_by_uid(trajs: Iterable[Trajectory]) -> dict[str, list[Trajectory]]:
    groups: dict[str, list[Trajectory]] = {}
    for t in trajs:
        groups.setdefault(t.uid, []).append(t)
    for group in groups.values():
        group.sort(key=lambda t: t.j)
    return groups
