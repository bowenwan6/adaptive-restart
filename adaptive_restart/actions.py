"""Restart action: a new attempt, then the shared policy finishes the problem.

    run_action(backend, state, *, action="restart", protocol=None, shared_policy, seed=43)

The action never answers on its own. It runs one action stage and hands the
original problem plus the new reasoning, with all the budget that is left, to
``shared_policy``, the finishing step every action shares. The final answer is
the shared policy's.

Input
-----
``state`` is the shared state: ``state_id``, ``problem_id``, ``prompt_ids`` (P),
``prefix_ids`` (H, the earlier reasoning), ``total_budget`` (B), ``spent_tokens``
(C); optionally ``remaining_tokens``, ``question``, ``has_thinking_end`` and the
model identity fields. It never carries gold, and the action never changes it.
``backend`` is the one backend the controller uses for every action and for the
shared policy (see ``action_backends``). ``protocol`` is an ``ActionProtocol`` or
a mapping with ``delta`` (``action_budget`` is accepted as another name).

Steps
-----
1. Budget. ``remaining = B - C``. The action stage may use at most
   ``cap = min(delta, remaining - min_shared_policy_tokens)`` tokens, and the
   inserted note counts towards ``cap``. Nothing is filled to length.
2. Action stage. ``informed`` (default): the user turn shows H inside a note that
   asks for a new attempt that does not repeat it, because it may be wrong:
   ``P[:cut] + note_head + H' + note_tail + P[cut:]``, ``cut`` = the last
   ``<|im_end|>`` of P, H' = H without ``<think>``, ``</think>``, ``<|im_end|>``
   and ``<|endoftext|>``. The note is charged as inserted tokens; H was paid for
   already (it is inside C) and is not charged again. ``fresh``: P only.
   The new reasoning is sampled until EOS or ``cap - len(note)`` tokens; it does
   not stop at ``</think>``.
3. Handoff. The note and H are dropped; their cost is not refunded. The shared
   policy gets ``prompt_ids = P``, ``prefix_ids`` = the new reasoning (exact
   token IDs), ``spent_tokens = C + note + new reasoning`` and is called as
   ``shared_policy(handoff, backend, max_new_tokens=handoff["remaining_tokens"], seed=seed + 1)``.
4. Result. The final answer, the costs of the whole call and content-free stage
   summaries. No reasoning text and no token IDs leave the action.

Example: B = 4096, C = 1024, delta = 512. Note 64 + new reasoning 448 = 512;
the shared policy starts from P + the 448 new tokens with 1536 spent and 2560 left.

If ``remaining`` is 0 the shared policy is not called (``status="infeasible"``).
If the cap leaves no room for the note plus one new token, the stage is skipped
and the state goes to the shared policy as it is (``action_stage_reason``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Sequence

from .action_backends import (END_OF_TEXT, EOS_IDS, IDENTITY_FIELDS, IM_END, THINK_END, THINK_START,
                              Sampling, action_backend)

ACTION = "restart"
ACTION_FORMAT = "action-outcome-v2"
STATE_FIELDS = ("state_id", "problem_id", "prompt_ids", "prefix_ids", "total_budget", "spent_tokens")
FORBIDDEN_FIELDS = ("gold", "gold_answer", "answer", "correct")
POLICY_FIELDS = ("status", "done", "final_answer", "finish_reason", "delta_generated_tokens",
                 "delta_inserted_tokens", "delta_charged_tokens", "total_charged_tokens", "traces")
SEED_LIMIT = 2**32

RESTART_NOTE_HEAD = (
    "\n\nBelow is an earlier attempt at this problem. It was stopped before it finished, "
    "and it may contain mistakes. Do not repeat it or continue it. Start over and solve "
    "the problem again from the beginning, checking each step and taking a different "
    "approach wherever the earlier attempt may have gone wrong.\n\n<earlier_attempt>\n"
)
RESTART_NOTE_TAIL = "\n</earlier_attempt>"


@dataclass(frozen=True)
class ActionProtocol:
    delta: int = 512                     # cap on the whole action stage, inserted note included
    min_shared_policy_tokens: int = 1    # the stage always leaves the shared policy this much
    restart_mode: str = "informed"       # "informed" | "fresh"
    restart_note_head: str = RESTART_NOTE_HEAD
    restart_note_tail: str = RESTART_NOTE_TAIL
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20

    def __post_init__(self):
        for name in ("delta", "min_shared_policy_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.restart_mode not in ("informed", "fresh"):
            raise ValueError("restart_mode must be 'informed' or 'fresh'")
        if not isinstance(self.restart_note_head, str) or not isinstance(self.restart_note_tail, str):
            raise ValueError("the restart note must be text")
        t, p, k = self.temperature, self.top_p, self.top_k
        if (type(t) not in (int, float) or not math.isfinite(t) or t <= 0
                or type(p) not in (int, float) or not math.isfinite(p) or not 0 < p <= 1
                or type(k) is not int or k < 0):
            raise ValueError("invalid sampling parameters")

    @classmethod
    def from_mapping(cls, mapping: Mapping) -> "ActionProtocol":
        """Read the keys this action knows. Keys of other actions are ignored.

        The mapping must give the stage cap as ``delta`` or ``action_budget``.
        """
        if not isinstance(mapping, Mapping):
            raise ValueError("protocol must be an ActionProtocol or a mapping")
        if "delta" not in mapping and "action_budget" not in mapping:
            raise ValueError("protocol must give delta (the action-stage cap)")
        if "delta" in mapping and "action_budget" in mapping and mapping["delta"] != mapping["action_budget"]:
            raise ValueError("delta and action_budget disagree")
        known = {f.name for f in fields(cls)}
        values = {key: value for key, value in mapping.items() if key in known}
        values.setdefault("delta", mapping.get("action_budget"))
        return cls(**values)

    def sampling(self) -> Sampling:
        return Sampling(self.temperature, self.top_p, self.top_k)

    def to_dict(self) -> dict:
        return {**asdict(self), "format": ACTION_FORMAT}

    def hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def state_id_for(prompt_ids, prefix_ids, total_budget, spent_tokens) -> str:
    payload = json.dumps([list(prompt_ids), list(prefix_ids), total_budget, spent_tokens],
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _token_ids(name: str, ids, *, nonempty: bool = False) -> None:
    if (not isinstance(ids, (list, tuple)) or (nonempty and not ids)
            or any(type(t) is not int or t < 0 for t in ids)):
        raise ValueError(f"{name} must be a {'non-empty ' if nonempty else ''}sequence of token IDs")


def validate_state(state: Mapping, identity: Mapping | None = None) -> None:
    """Check a shared state. ``identity`` is what the backend reports about its model."""
    if not isinstance(state, Mapping):
        raise ValueError("state must be a mapping")
    for name in STATE_FIELDS:
        if name not in state:
            raise ValueError(f"missing state field {name}")
    for name in FORBIDDEN_FIELDS:
        if name in state:
            raise ValueError(f"state must not carry {name!r}")
    if not isinstance(state["state_id"], str) or not state["state_id"]:
        raise ValueError("state_id must be a non-empty string")
    problem_id = state["problem_id"]
    if isinstance(problem_id, bool) or not isinstance(problem_id, (str, int)):
        raise ValueError("problem_id must be a string or an integer")
    _token_ids("prompt_ids", state["prompt_ids"], nonempty=True)
    _token_ids("prefix_ids", state["prefix_ids"])
    budget, spent = state["total_budget"], state["spent_tokens"]
    if type(budget) is not int or type(spent) is not int or budget < 1:
        raise ValueError("total_budget and spent_tokens must be integers and total_budget >= 1")
    if not len(state["prefix_ids"]) <= spent <= budget:
        raise ValueError("need len(prefix_ids) <= spent_tokens <= total_budget")
    if "remaining_tokens" in state and (type(state["remaining_tokens"]) is not int
                                        or state["remaining_tokens"] != budget - spent):
        raise ValueError("remaining_tokens must equal total_budget - spent_tokens")
    if "has_thinking_end" in state and state.get("enable_thinking", True) is True:
        if state["has_thinking_end"] is not (THINK_END in state["prefix_ids"]):
            raise ValueError("has_thinking_end disagrees with prefix_ids")
    for name, actual in (identity or {}).items():
        if name in state and state[name] != actual:
            raise ValueError(f"state {name} does not match the backend")


def earlier_attempt(prefix_ids: Sequence[int]) -> list[int]:
    """H': the earlier reasoning without thinking delimiters and end-of-turn tokens."""
    drop = {THINK_START, THINK_END, IM_END, END_OF_TEXT}
    return [t for t in prefix_ids if t not in drop]


def restart_context(adapter, protocol: ActionProtocol, state: Mapping) -> tuple[list[int], int, int, str]:
    """(stage context, inserted note tokens, earlier-attempt tokens shown, mode used).

    An informed restart with nothing to show (an empty earlier attempt) is a fresh one.
    """
    prompt = list(state["prompt_ids"])
    earlier = earlier_attempt(state["prefix_ids"]) if protocol.restart_mode == "informed" else []
    if not earlier:
        return prompt, 0, 0, "fresh"
    ends = [i for i, t in enumerate(prompt) if t == IM_END]
    if not ends:
        raise ValueError("prompt_ids has no <|im_end|> to close the user turn")
    cut = ends[-1]
    head = adapter.encode(protocol.restart_note_head)
    tail = adapter.encode(protocol.restart_note_tail)
    context = prompt[:cut] + head + earlier + tail + prompt[cut:]
    return context, len(head) + len(tail), len(earlier), "informed"


def _prefix_finish(prefix: Sequence[int]) -> str:
    if any(t in EOS_IDS for t in prefix):
        return "eos"
    return "length" if prefix else "initial"


def validate_policy_result(result, handoff: Mapping) -> tuple[int, int, int, float]:
    """Check the shared policy's return against the handoff; (generated, inserted, charged, latency)."""
    if not isinstance(result, Mapping):
        raise ValueError("shared_policy must return a mapping")
    for key in POLICY_FIELDS:
        if key not in result:
            raise ValueError(f"shared_policy result is missing {key}")
    if not isinstance(result["status"], str) or not result["status"]:
        raise ValueError("shared_policy status must be a non-empty string")
    if type(result["done"]) is not bool or (result["status"] == "ok" and not result["done"]):
        raise ValueError("a shared_policy result with status 'ok' must be done")
    if result["final_answer"] is not None and not isinstance(result["final_answer"], str):
        raise ValueError("shared_policy final_answer must be a string or None")
    if not isinstance(result["finish_reason"], str) or not result["finish_reason"]:
        raise ValueError("shared_policy finish_reason must be a non-empty string")
    for key in ("delta_generated_tokens", "delta_inserted_tokens", "delta_charged_tokens",
                "total_charged_tokens"):
        if type(result[key]) is not int or result[key] < 0:
            raise ValueError(f"shared_policy {key} must be a non-negative integer")
    generated, inserted, charged = (result[key] for key in
                                    ("delta_generated_tokens", "delta_inserted_tokens", "delta_charged_tokens"))
    if charged != generated + inserted:
        raise ValueError("shared_policy charged tokens must equal generated + inserted")
    if charged > handoff["remaining_tokens"]:
        raise ValueError("shared_policy spent more than the budget it was given")
    if result["total_charged_tokens"] != handoff["spent_tokens"] + charged:
        raise ValueError("shared_policy total must include everything spent before the handoff")
    if not isinstance(result["traces"], list):
        raise ValueError("shared_policy traces must be a list")
    latency = result.get("latency_sec")
    if latency is None:
        latency = 0.0
    if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
        raise ValueError("shared_policy latency_sec must be a non-negative number")
    return generated, inserted, charged, float(latency)


def run_action(backend, state: Mapping, *, action: str = ACTION, protocol=None, shared_policy,
               seed: int = 43) -> dict:
    """Restart, then the shared policy. Returns the final outcome of the whole call."""
    if action != ACTION:
        raise ValueError(f"this module implements only the {ACTION!r} action, not {action!r}")
    if not callable(shared_policy):
        raise ValueError("a callable shared_policy is required; Restart has no finish of its own")
    if type(seed) is not int or not 0 <= seed < SEED_LIMIT:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if protocol is None:
        protocol = ActionProtocol()
    elif not isinstance(protocol, ActionProtocol):
        protocol = ActionProtocol.from_mapping(protocol)
    adapter = action_backend(backend)
    identity = adapter.identity()
    validate_state(state, identity)
    snapshot = copy.deepcopy(state)

    prompt = list(state["prompt_ids"])
    budget, spent = state["total_budget"], state["spent_tokens"]
    remaining = budget - spent
    policy_seed = (seed + 1) % SEED_LIMIT
    result = {
        "state_id": state["state_id"], "problem_id": state["problem_id"], "action": ACTION,
        "restart_mode": protocol.restart_mode, "seed": seed,
    }
    if remaining == 0:
        result.update(
            status="infeasible", done=True, final_answer=None, finish_reason="budget_exhausted",
            delta_generated_tokens=0, delta_inserted_tokens=0, delta_charged_tokens=0,
            total_charged_tokens=spent, traces=[], shared_policy_called=False,
            action_stage_reason="budget_exhausted", action_stage_generated_tokens=0,
            action_stage_inserted_tokens=0, action_stage_charged_tokens=0,
            requested_action_budget=protocol.delta, allocated_action_budget=0, shared_policy_budget=0,
            action_stage_seed=seed, shared_policy_seed=policy_seed, latency_sec=0.0,
            format=ACTION_FORMAT, protocol_hash=protocol.hash())
        return result

    # 1-2. Action stage: the note and the new reasoning share one cap.
    cap = min(protocol.delta, max(0, remaining - protocol.min_shared_policy_tokens))
    context, note_tokens, shown, mode = restart_context(adapter, protocol, state)
    new_cap = cap - note_tokens
    traces, latency = [], 0.0
    if new_cap >= 1:
        out = adapter.generate(context, new_cap, seed, protocol.sampling())
        new_ids = out.token_ids
        stage_generated, stage_inserted = len(new_ids), note_tokens
        stage_reason, prefix, prefix_finish = "restarted", new_ids, out.finish_reason
        latency += out.seconds
        traces.append({
            "phase": "restart", "mode": mode, "seed": seed, "max_new_tokens": new_cap,
            "earlier_attempt_tokens": shown, "finish_reason": out.finish_reason,
            "has_thinking_end": THINK_END in new_ids, "delta_generated_tokens": stage_generated,
            "delta_inserted_tokens": stage_inserted, "delta_charged_tokens": stage_generated + stage_inserted,
        })
    else:
        # No room for the note and one new token: the state goes on as it is.
        stage_generated = stage_inserted = 0
        stage_reason, prefix = "insufficient_stage_budget", list(state["prefix_ids"])
        prefix_finish = _prefix_finish(prefix)
    stage_charged = stage_generated + stage_inserted
    if stage_charged > cap:
        raise AssertionError(f"action stage charged {stage_charged} > cap {cap}")

    # 3. Handoff: P + new reasoning. The note and the earlier attempt stay behind, still charged.
    handoff_spent = spent + stage_charged
    handoff = {
        "state_id": state_id_for(prompt, prefix, budget, handoff_spent),
        "source_state_id": state["state_id"], "problem_id": state["problem_id"],
        "question": state.get("question", ""),
        "prompt_ids": prompt, "prefix_ids": list(prefix),
        "total_budget": budget, "spent_tokens": handoff_spent, "remaining_tokens": budget - handoff_spent,
        "finish_reason": prefix_finish, "has_thinking_end": THINK_END in prefix,
    }
    for name in IDENTITY_FIELDS:
        if name in identity:
            handoff[name] = identity[name]
        elif name in state:
            handoff[name] = state[name]
    expected = copy.deepcopy(handoff)
    final = shared_policy(copy.deepcopy(handoff), backend,
                          max_new_tokens=handoff["remaining_tokens"], seed=policy_seed)
    policy_generated, policy_inserted, policy_charged, policy_latency = validate_policy_result(final, expected)
    traces.append({
        "phase": "shared_policy", "seed": policy_seed, "status": final["status"], "done": final["done"],
        "finish_reason": final["finish_reason"], "max_new_tokens": expected["remaining_tokens"],
        "delta_generated_tokens": policy_generated, "delta_inserted_tokens": policy_inserted,
        "delta_charged_tokens": policy_charged,
    })

    # 4. Public result: an explicit list of fields, so nothing from the stages leaks out.
    result.update(
        status=final["status"], done=final["done"], final_answer=final["final_answer"],
        finish_reason=final["finish_reason"],
        delta_generated_tokens=stage_generated + policy_generated,
        delta_inserted_tokens=stage_inserted + policy_inserted,
        delta_charged_tokens=stage_charged + policy_charged,
        total_charged_tokens=handoff_spent + policy_charged,
        traces=traces, shared_policy_called=True, action_stage_reason=stage_reason,
        action_stage_generated_tokens=stage_generated, action_stage_inserted_tokens=stage_inserted,
        action_stage_charged_tokens=stage_charged, requested_action_budget=protocol.delta,
        allocated_action_budget=cap, shared_policy_budget=expected["remaining_tokens"],
        action_stage_seed=seed, shared_policy_seed=policy_seed, latency_sec=latency + policy_latency,
        format=ACTION_FORMAT, protocol_hash=protocol.hash(),
    )
    if result["total_charged_tokens"] > budget:
        raise AssertionError(f"budget broken: {result['total_charged_tokens']} > {budget}")
    if state != snapshot:
        raise AssertionError("Restart changed its input state")
    return result
