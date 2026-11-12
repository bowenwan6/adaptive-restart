"""Chen's action module: run_action(state) -> RolloutOutcome, for Continue, Restart and Stop.

Follows the team diagram "Action 模块内部工作流程" (2026-11-10):

* input: a shared state (``state_id``, ``problem_id``, ``prompt_ids``,
  ``prefix_ids``, ``total_budget``, ``spent_tokens``) plus action, protocol, seed;
* one action phase of at most ``delta`` new thinking tokens, then a common finish;
* budget: spent C + action tokens + finish tokens <= B. Every generated or
  inserted token is charged. The input state is never changed. Gold is never read.

Actions
-------
continue  context P + H; think on for up to delta tokens.
restart   ``informed`` (default): a new attempt whose user message shows the
          earlier reasoning H and asks the model not to repeat it, because it may
          be wrong. The note around H is inserted control text and is charged;
          H itself was already paid for (it is inside C) and is not charged again.
          The common finish then drops the note and H: it runs from P plus the
          new reasoning only (``restart_finish_keeps_earlier=True`` keeps them,
          as in the 2026-11-10 run).
          ``fresh``: the original prompt P only.
stop      no more thinking; answer now.

Common finish (``finish``)
--------------------------
answer_now       after the action phase, answer at once.
think_to_budget  after the action phase, keep thinking until only
                 ``finish_reserve`` tokens are left, then answer.

The finish runs from P + H + new reasoning for Continue, from P + new
reasoning for Restart, and from P + H for Stop.

If the model closes ``</think>`` itself, its own answer is used (nothing
inserted). Otherwise ``force_text`` (default ``</think>\\n\\n``, 2 tokens) is
inserted and the answer is sampled with whatever budget is left (at most
``answer_max_tokens``).

``run_actions`` batches many (state, action, seed) jobs through any engine with
``Engine.generate`` and returns one outcome per (job, finish). The action phase
is sampled once per job and shared by both finishes, so the two finish rules
are compared on identical action tokens.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Sequence

from .engine import Request
from .protocol import derive_seed

ACTIONS = ("continue", "restart", "stop")
FINISHES = ("answer_now", "think_to_budget")
STATE_FIELDS = ("state_id", "problem_id", "prompt_ids", "prefix_ids", "total_budget", "spent_tokens")
ACTION_FORMAT = "chen-outcome-v1"

THINK_START, THINK_END, IM_END = 151667, 151668, 151645   # Qwen3 special tokens

RESTART_NOTE_HEAD = (
    "\n\nBelow is an earlier attempt at this problem. It was stopped before it finished, "
    "and it may contain mistakes. Do not repeat it or continue it. Start over and solve "
    "the problem again from the beginning, checking each step and taking a different "
    "approach wherever the earlier attempt may have gone wrong.\n\n<earlier_attempt>\n"
)
RESTART_NOTE_TAIL = "\n</earlier_attempt>"


@dataclass(frozen=True)
class ActionProtocol:
    delta: int = 512
    finish_reserve: int = 512        # thinking stops this many tokens before B when it is cut
    answer_max_tokens: int = 1024
    force_text: str = "</think>\n\n"
    restart_mode: str = "informed"   # "informed" | "fresh"
    restart_finish_keeps_earlier: bool = False   # True: the finish still sees the note and H
    restart_note_head: str = RESTART_NOTE_HEAD
    restart_note_tail: str = RESTART_NOTE_TAIL
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20

    def __post_init__(self):
        if self.delta < 1 or self.finish_reserve < 1 or self.answer_max_tokens < 1:
            raise ValueError("delta, finish_reserve and answer_max_tokens must be positive")
        if self.restart_mode not in ("informed", "fresh"):
            raise ValueError("restart_mode must be 'informed' or 'fresh'")
        if "</think>" not in self.force_text:
            raise ValueError("force_text must close the thinking block")

    def to_dict(self) -> dict:
        return {**asdict(self), "format": ACTION_FORMAT}

    def hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class Job:
    state: dict
    action: str
    seed: int
    finishes: tuple[str, ...] = FINISHES
    # filled while running
    status: str = "ok"
    reason: str | None = None
    action_context: list[int] = field(default_factory=list)
    finish_context: list[int] = field(default_factory=list)   # what the action tokens are appended to for the finish
    inserted_ids: list[int] = field(default_factory=list)   # restart note (charged)
    reused_prefix_tokens: int = 0
    action_ids: list[int] = field(default_factory=list)
    action_reason: str | None = None
    extend_ids: list[int] = field(default_factory=list)
    extend_reason: str | None = None


def state_id_for(prompt_ids, prefix_ids, total_budget, spent_tokens) -> str:
    payload = json.dumps([list(prompt_ids), list(prefix_ids), total_budget, spent_tokens],
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def validate_state(state: dict) -> None:
    for name in STATE_FIELDS:
        if name not in state:
            raise ValueError(f"missing state field {name}")
    for name in ("gold", "gold_answer", "answer", "correct"):
        if name in state:
            raise ValueError(f"state must not carry {name!r}")
    if not isinstance(state["prompt_ids"], list) or not isinstance(state["prefix_ids"], list):
        raise ValueError("prompt_ids and prefix_ids must be lists of token IDs")
    budget, spent = state["total_budget"], state["spent_tokens"]
    if type(budget) is not int or type(spent) is not int:
        raise ValueError("total_budget and spent_tokens must be integers")
    if not len(state["prefix_ids"]) <= spent <= budget:
        raise ValueError("need len(prefix_ids) <= spent_tokens <= total_budget")


def outcome_id(state_id: str, action: str, seed: int, finish: str, protocol_hash: str) -> str:
    payload = json.dumps([state_id, action, seed, finish, protocol_hash], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def prefix_closed(prefix_ids: Sequence[int]) -> bool:
    return THINK_END in prefix_ids or IM_END in prefix_ids


def restart_context(engine, protocol: ActionProtocol, state: dict) -> tuple[list[int], list[int], int]:
    """(context, inserted control IDs, reused prefix tokens) for a Restart."""
    prompt = list(state["prompt_ids"])
    if protocol.restart_mode == "fresh":
        return prompt, [], 0
    # Insert the note inside the user turn, just before its <|im_end|>, keeping P and H token-exact.
    ends = [i for i, t in enumerate(prompt) if t == IM_END]
    if not ends:
        raise ValueError("prompt_ids has no <|im_end|> to close the user turn")
    cut = ends[-1]
    earlier = [t for t in state["prefix_ids"] if t not in (THINK_START, THINK_END, IM_END)]
    head = engine.encode(protocol.restart_note_head)
    tail = engine.encode(protocol.restart_note_tail)
    context = prompt[:cut] + head + earlier + tail + prompt[cut:]
    return context, head + tail, len(earlier)


def finish_context(protocol: ActionProtocol, state: dict, action: str, action_context: list[int]) -> list[int]:
    """The context the common finish appends the action tokens to.

    Restart's earlier attempt (and the note around it) only steers the new
    attempt. The finish sees P plus the new reasoning, the diagram's
    "P + 新增推理", unless ``restart_finish_keeps_earlier`` is set.
    """
    if action == "restart" and not protocol.restart_finish_keeps_earlier:
        return list(state["prompt_ids"])
    return list(action_context)


def _think_limit(job: Job, protocol: ActionProtocol, used: int) -> int:
    state = job.state
    room = state["total_budget"] - state["spent_tokens"] - len(job.inserted_ids) - used
    return room - protocol.finish_reserve


def _sampling(protocol, context, max_tokens, seed, stop_at_think_end) -> Request:
    return Request(context=tuple(context), max_tokens=max_tokens, seed=seed,
                   stop_at_think_end=stop_at_think_end)


def _closed(ids: Sequence[int]) -> bool:
    return bool(ids) and ids[-1] == THINK_END


def _ended(ids: Sequence[int]) -> bool:
    return bool(ids) and ids[-1] == IM_END


def run_actions(engine, protocol: ActionProtocol, jobs: Sequence[Job]) -> list[dict]:
    """Run every job; return one outcome dict per (job, finish), in job order."""
    phash = protocol.hash()
    force_ids = engine.encode(protocol.force_text)
    snapshots = [copy.deepcopy(j.state) for j in jobs]

    # 1. Plan each job's action phase.
    for job in jobs:
        validate_state(job.state)
        if job.action not in ACTIONS:
            raise ValueError(f"unknown action {job.action!r}")
        s = job.state
        if job.action == "continue":
            job.action_context = list(s["prompt_ids"]) + list(s["prefix_ids"])
            if prefix_closed(s["prefix_ids"]):
                job.status, job.reason = "infeasible", "prefix_already_ended"
        elif job.action == "restart":
            job.action_context, job.inserted_ids, job.reused_prefix_tokens = restart_context(engine, protocol, s)
        else:  # stop
            job.action_context = list(s["prompt_ids"]) + list(s["prefix_ids"])
            if IM_END in s["prefix_ids"]:
                job.status, job.reason = "infeasible", "prefix_already_ended"
        job.finish_context = finish_context(protocol, s, job.action, job.action_context)
        if job.status == "ok" and job.action != "stop" and min(protocol.delta, _think_limit(job, protocol, 0)) < 1:
            job.status, job.reason = "infeasible", "insufficient_budget"
        if job.status == "ok" and job.action == "stop" and s["total_budget"] - s["spent_tokens"] < 1:
            job.status, job.reason = "infeasible", "insufficient_budget"

    # 2. Action phase (Continue / Restart): one batched call.
    act = [j for j in jobs if j.status == "ok" and j.action != "stop"]
    outs = engine.generate([
        _sampling(protocol, j.action_context, min(protocol.delta, _think_limit(j, protocol, 0)),
                  derive_seed(j.seed, "action", j.action), True)
        for j in act
    ])
    for job, out in zip(act, outs):
        job.action_ids, job.action_reason = list(out[0].token_ids), out[0].finish_reason

    # 3. think_to_budget: extend thinking that is still open.
    ext = [j for j in act if "think_to_budget" in j.finishes
           and not _closed(j.action_ids) and not _ended(j.action_ids)
           and _think_limit(j, protocol, len(j.action_ids)) > 0]
    outs = engine.generate([
        _sampling(protocol, j.finish_context + j.action_ids, _think_limit(j, protocol, len(j.action_ids)),
                  derive_seed(j.seed, "extend", j.action), True)
        for j in ext
    ])
    for job, out in zip(ext, outs):
        job.extend_ids, job.extend_reason = list(out[0].token_ids), out[0].finish_reason

    # 4. Answer phase for every (job, finish).
    plans = []   # (job, finish, think_ids, inserted, context)
    for job in jobs:
        if job.status != "ok":
            continue
        for finish in job.finishes:
            if job.action == "stop":
                think = []
                closed_already = prefix_closed(job.state["prefix_ids"])
            else:
                think = job.action_ids + (job.extend_ids if finish == "think_to_budget" else [])
                closed_already = _closed(think)
            if _ended(think):
                plans.append((job, finish, think, [], None))      # ended without an answer channel
                continue
            inserted = [] if closed_already else list(force_ids)
            plans.append((job, finish, think, inserted, job.finish_context + think + inserted))
    # Stop and finishes that share identical inputs get one sample (same seed, same context).
    keyed = {}
    for job, finish, think, inserted, context in plans:
        if context is None:
            continue
        spent = job.state["spent_tokens"] + len(job.inserted_ids) + len(think) + len(inserted)
        limit = min(protocol.answer_max_tokens, job.state["total_budget"] - spent)
        key = (id(job), tuple(think), tuple(inserted))
        if limit > 0 and key not in keyed:
            keyed[key] = _sampling(protocol, context, limit, derive_seed(job.seed, "answer", job.action), False)
    keys = list(keyed)
    answers = dict(zip(keys, engine.generate([keyed[k] for k in keys])))

    # 5. Assemble outcomes.
    results = []
    plan_by_job: dict[int, list] = {}
    for p in plans:
        plan_by_job.setdefault(id(p[0]), []).append(p)
    for job in jobs:
        sid = job.state["state_id"]
        if job.status != "ok":
            for finish in job.finishes:
                results.append(_outcome(job, finish, phash, status=job.status, reason=job.reason))
            continue
        for _job, finish, think, inserted, context in plan_by_job[id(job)]:
            key = (id(job), tuple(think), tuple(inserted))
            completion = answers.get(key)
            answer_ids = list(completion[0].token_ids) if completion else []
            answer_reason = completion[0].finish_reason if completion else None
            results.append(_outcome(job, finish, phash, think=think, inserted=inserted,
                                    answer_ids=answer_ids, answer_reason=answer_reason,
                                    engine=engine))
        assert sid == job.state["state_id"]

    for job, before in zip(jobs, snapshots):
        if job.state != before:
            raise AssertionError("an action changed its input state")
    return results


def _outcome(job: Job, finish: str, phash: str, *, status="ok", reason=None, think=(),
             inserted=(), answer_ids=(), answer_reason=None, engine=None) -> dict:
    s = job.state
    base = {
        "outcome_id": outcome_id(s["state_id"], job.action, job.seed, finish, phash),
        "state_id": s["state_id"], "problem_id": s["problem_id"], "action": job.action,
        "seed": job.seed, "finish": finish, "protocol_hash": phash, "format": ACTION_FORMAT,
    }
    if status != "ok":
        exhausted = s["total_budget"] - s["spent_tokens"] <= 0
        return {**base, "status": status, "done": exhausted, "final_answer": None, "final_text": None,
                "finish_reason": reason, "delta_generated_tokens": 0, "delta_inserted_tokens": 0,
                "delta_charged_tokens": 0, "total_charged_tokens": s["spent_tokens"],
                "intermediate": None, "traces": []}

    think, inserted, answer_ids = list(think), list(inserted), list(answer_ids)
    generated = len(think) + len(answer_ids)
    inserted_total = len(job.inserted_ids) + len(inserted)
    charged = generated + inserted_total
    total = s["spent_tokens"] + charged
    if total > s["total_budget"]:
        raise AssertionError(f"budget broken: {total} > {s['total_budget']}")

    if _ended(think):
        # The model wrote its answer and EOS without closing </think>: accept what it wrote.
        finish_reason = "ended_in_thinking"
    elif not answer_ids:
        finish_reason = "budget_exhausted"
    elif inserted:
        finish_reason = "forced_answer"
    else:
        finish_reason = "natural_answer"
    if answer_ids and answer_reason == "length":
        finish_reason += "_truncated"
    text = None
    if engine is not None and answer_ids:
        text = engine.decode(answer_ids)
    elif engine is not None and _ended(think):
        text = engine.decode(think[-1024:])

    traces = []
    if job.inserted_ids:
        traces.append({"phase": "restart_note", "token_ids": list(job.inserted_ids),
                       "reused_prefix_tokens": job.reused_prefix_tokens,
                       "context_len": len(job.action_context),
                       "kept_for_finish": job.finish_context == job.action_context, "charged": True})
    if job.action != "stop":
        traces.append({"phase": "action", "token_ids": job.action_ids, "reason": job.action_reason,
                       "input_len": len(job.action_context), "charged": True})
    if finish == "think_to_budget" and job.extend_ids:
        traces.append({"phase": "think_to_budget", "token_ids": job.extend_ids, "reason": job.extend_reason,
                       "input_len": len(job.finish_context) + len(job.action_ids), "charged": True})
    if inserted:
        traces.append({"phase": "forced_insert", "token_ids": inserted, "charged": True})
    if answer_ids:
        traces.append({"phase": "answer", "token_ids": answer_ids, "reason": answer_reason,
                       "input_len": len(job.finish_context) + len(think) + len(inserted), "charged": True})

    intermediate = None
    if job.action != "stop":
        # The diagram's "动作阶段的中间结果": the single-path state the finish starts from.
        # For Restart that is P + the new reasoning (the earlier attempt is dropped).
        if job.action == "restart":
            prompt = job.finish_context
        else:
            prompt = list(s["prompt_ids"])
        prefix = (list(s["prefix_ids"]) if job.action == "continue" else []) + job.action_ids
        spent = s["spent_tokens"] + len(job.inserted_ids) + len(job.action_ids)
        intermediate = {
            "state_id": state_id_for(prompt, prefix, s["total_budget"], spent),
            "parent_state_id": s["state_id"], "problem_id": s["problem_id"],
            "prompt_len": len(prompt), "prefix_len": len(prefix),
            "total_budget": s["total_budget"], "spent_tokens": spent,
            "thinking_closed": _closed(job.action_ids), "ended": _ended(job.action_ids),
        }
    return {**base, "status": "ok", "done": True, "final_answer": None, "final_text": text,
            "finish_reason": finish_reason, "delta_generated_tokens": generated,
            "delta_inserted_tokens": inserted_total, "delta_charged_tokens": charged,
            "total_charged_tokens": total, "intermediate": intermediate, "traces": traces}


def run_action(backend, state: dict, action: str, protocol: ActionProtocol, seed: int,
               finish: str = "answer_now") -> dict:
    """Chen's single-call interface: one state, one action, one seed, one finish."""
    if finish not in FINISHES:
        raise ValueError(f"finish must be one of {FINISHES}")
    return run_actions(backend, protocol, [Job(state, action, seed, (finish,))])[0]
