"""The Restart action: discard the current reasoning and resample from the prompt.

Two implementations.

1. ``restart_from_state`` -- the team interface, for the K-rollout
   counterfactual dataset. It mirrors the budget-forcing ``continue_from_state``
   (budget_forcing/sllm_exp/methods.py) exactly: same state validation,
   same ``budget`` semantics (it caps each outcome, the discarded prefix
   included), same ``Result`` type and event layout. By design:
   * the action starts from the original prompt; the prefix stays charged;
   * ``Result.output_ids`` holds only the new trace (what gets graded) and the
     discarded prefix is recorded in ``events``, so
     ``charged_tokens == len(prefix) + len(output_ids)``.

2. PAT-derived labels. A restart never sees the discarded prefix, so its
   outcome depends only on (problem, remaining budget b = B - t):
   Q(s, Restart) = p_fresh(x, B - t). It can be estimated from the problem's
   *other* stored trajectories (leave-one-out) with no per-state rollouts.
   Continuing the same trace to B gives Q(s, Continue) under the same finish
   rule. ``restart_value_rows`` builds both for every state.
"""

from __future__ import annotations

from .features import FEATURE_NAMES, online_features
from .forecaster import decision_positions
from .pat import group_by_uid
from .policy import NeverStop, replay, single_natural
from .team import import_bf_methods

# Continue v2 uses +10000/+20000 and early completion +30000; Branch/Verify pick others.
RESTART_ACTION_SEED_OFFSET = 40000
RESTART_FINISH_SEED_OFFSET = 50000


def restart_from_state(backend, state, budget: int, action_tokens: int, seed: int, k: int = 2,
                       *, methods=None):
    """K Restart outcomes from one unfinished reasoning state (Continue v2 schema v1)."""
    m = methods if methods is not None else import_bf_methods()
    prompt_ids, prefix_ids = m._validate_reasoning_state(state)
    if not 0 < action_tokens < budget - len(prefix_ids) or k < 1:
        raise ValueError("Invalid action/budget/K for reasoning state")
    if not state["eligible_for_counterfactual"]:
        return []
    results = []
    for rollout in range(k):
        action = backend.generate(list(prompt_ids), action_tokens,
                                  seed + RESTART_ACTION_SEED_OFFSET + rollout)
        remaining = budget - len(prefix_ids) - len(action.ids)
        finish_ids: list[int] = []
        finish_reason = "not_needed"
        finish_seconds = 0.0
        finish_input_tokens = 0
        if action.reason != "eos" and remaining > 0:
            finish_input_tokens = len(prompt_ids) + len(action.ids)
            finish = backend.generate(list(prompt_ids) + action.ids, remaining,
                                      seed + RESTART_FINISH_SEED_OFFSET + rollout)
            finish_ids, finish_reason, finish_seconds = finish.ids, finish.reason, finish.seconds
        new_trace = action.ids + finish_ids
        charged = len(prefix_ids) + len(new_trace)
        assert charged <= budget
        results.append(m.Result(
            output_ids=new_trace,
            final_text=m.final_text(backend, new_trace),
            charged_tokens=charged,
            generated_tokens=charged,
            inserted_tokens=0,
            seconds=state["prefix_seconds"] + action.seconds + finish_seconds,
            finish_reason="restart/" + finish_reason,
            events=[
                {"phase": "discarded_prefix", "tokens": len(prefix_ids),
                 "reason": state["prefix_reason"], "generated_ids": prefix_ids,
                 "input_tokens": len(prompt_ids)},
                {"phase": "restart_action", "tokens": len(action.ids), "reason": action.reason,
                 "generated_ids": action.ids, "input_tokens": len(prompt_ids)},
                {"phase": "common_finish", "tokens": len(finish_ids), "reason": finish_reason,
                 "generated_ids": finish_ids, "input_tokens": finish_input_tokens},
            ],
            input_tokens_processed=len(prompt_ids) + len(prompt_ids) + finish_input_tokens,
        ))
    # Offline label collection pays for all K rollouts; a deployed policy pays for one.
    return results


def fresh_outcome(traj, budget: int, protocol, finish: str = "forced", answer_mode: str = "natural"):
    """Outcome of a trace given `budget` tokens of its own.

    forced  : think until the model stops or the budget forces a short answer
              (answer_mode as in policy.replay);
    natural : the team's Single/Continue-v2 rule -- no forced answer, abstain if cut off.
    """
    if finish == "forced":
        return replay(traj, budget, NeverStop(), protocol, answer_mode)
    if finish == "natural":
        return single_natural(traj, budget)
    raise ValueError("finish must be 'forced' or 'natural'")


def restart_value_rows(trajs, protocol, budgets=None, finish: str = "forced",
                       answer_mode: str = "natural") -> list[dict]:
    """Q(s, Restart) and Q(s, Continue) for every state, from stored trajectories only."""
    budgets = tuple(budgets or protocol.budgets)
    rows = []
    for uid, group in group_by_uid(trajs).items():
        for t in group:
            others = [o for o in group if o.j != t.j]
            if not others:
                continue
            for B in budgets:
                if B > protocol.max_think_tokens:
                    continue
                q_continue = fresh_outcome(t, B, protocol, finish, answer_mode).correct
                for p in decision_positions(t, protocol, limit=B - protocol.answer_reserve - 1):
                    fresh_budget = B - p
                    q_restart = sum(fresh_outcome(o, fresh_budget, protocol, finish, answer_mode).correct
                                    for o in others) / len(others)
                    feats = dict(zip(FEATURE_NAMES, online_features(t, p, protocol, use_probes=True)))
                    rows.append({
                        "uid": uid, "j": t.j, "position": p, "budget": B, "finish": finish,
                        "q_restart": q_restart, "q_continue": q_continue,
                        "delta": q_restart - q_continue, "n_restart_samples": len(others),
                        **feats,
                    })
    return rows


def summarize_restart(rows) -> list[dict]:
    """Per budget: how often and by how much restarting beats continuing."""
    out = []
    for B in sorted({r["budget"] for r in rows}):
        sel = [r for r in rows if r["budget"] == B]
        deltas = [r["delta"] for r in sel]
        out.append({
            "budget": B, "states": len(sel),
            "mean_q_restart": sum(r["q_restart"] for r in sel) / len(sel),
            "mean_q_continue": sum(r["q_continue"] for r in sel) / len(sel),
            "mean_delta": sum(deltas) / len(deltas),
            "share_restart_better": sum(d > 0 for d in deltas) / len(deltas),
        })
    return out
