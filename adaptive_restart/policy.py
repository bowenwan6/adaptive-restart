"""Stop/continue rules and exact-accounting replay on stored trajectories.

Replay answers "what would this rule have done on this trace under a hard
total budget B", without a GPU. Decision points are the grid positions
p < B - answer_reserve (where the trace is still thinking), then the budget
point B - answer_reserve, where the answer is forced.

Charged tokens = thinking tokens kept + the final forced answer (control
text + answer) + every online probe the rule paid for. A rule that probes
online (uses_probes) must keep room for its probes: if the next decision point
would no longer leave room for an answer, it stops now ("budget"). This is
conservative -- a probing rule can lose the last partial chunk of a budget --
and is reported, not hidden.

If the model closes </think> on its own before the next decision point, the
outcome is its natural answer when that fits in the budget, else a short
answer forced right after its </think> (the "end" probe).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .features import answer_key, online_features


@dataclass(frozen=True)
class Outcome:
    correct: float
    tokens: int
    stop_position: int
    reason: str                # policy_stop | budget | natural | natural_forced | no_answer | abstain
    probe_tokens: int = 0      # online probe overhead included in tokens

    @property
    def answered(self) -> bool:
        return self.reason not in ("no_answer", "abstain")


def _correct(probe) -> float:
    value = probe.samples[0].correct
    if value is None:
        raise ValueError("replay needs graded trajectories (run adaptive_restart.grade)")
    return float(value)


# -- rules -------------------------------------------------------------------

class NeverStop:
    """Think until the model stops or the budget forces an answer (Single + forced answer)."""
    name, uses_probes = "fixed", False

    def should_stop(self, traj, position, budget) -> bool:
        return False


class OracleStop:
    """Upper bound: stop at the first decision point whose forced answer is right."""
    name, uses_probes = "oracle", False

    def should_stop(self, traj, position, budget) -> bool:
        return bool(traj.probe_at(position, "grid").samples[0].correct)


class ConfidenceStop:
    """Training-free, DEER-like: stop when the probe answer is confident or has been stable."""
    uses_probes = True

    def __init__(self, protocol, min_prob: float = 0.9, stable: int | None = None):
        self.chunk, self.min_prob, self.stable = protocol.chunk, min_prob, stable
        self.name = f"confidence(p>={min_prob}" + (f",stable>={stable})" if stable else ")")

    def should_stop(self, traj, position, budget) -> bool:
        sample = traj.probe_at(position, "grid").samples[0]
        key = answer_key(sample)
        if not key:
            return False
        if sample.mean_logprob is not None and math.exp(sample.mean_logprob) >= self.min_prob:
            return True
        if self.stable:
            run = 0
            for p in range(position, 0, -self.chunk):
                probe = traj.probe_at(p, "grid")
                if probe is None or answer_key(probe.samples[0]) != key:
                    break
                run += 1
            return run >= self.stable
        return False


def reforc_continue(psi, horizons, spent: int, budget: int, lam: float, reserve: int) -> bool:
    """Re-FORC Eq. 6-8 with single-trace 'replace' semantics.

    Continue iff some feasible extra length h beats answering now:
    max_h psi(h) - lam * h > psi(0), h <= budget - reserve - spent.
    psi between grid horizons is linearly interpolated; beyond the last one it is flat.
    """
    room = budget - reserve - spent
    if room <= 0:
        return False
    candidates = sorted({h for h in horizons if 0 < h <= room} | {room})
    best = max(float(np.interp(h, horizons, psi)) - lam * h for h in candidates)
    return best > float(psi[0])


class ForecastStop:
    """Re-FORC-style learned rule on the forecaster's psi(h | s)."""

    def __init__(self, model, lam: float, protocol, use_probes: bool = True):
        self.model, self.lam, self.protocol = model, lam, protocol
        self.uses_probes = use_probes
        self.name = f"forecast(lambda={lam:g})"

    def should_stop(self, traj, position, budget) -> bool:
        x = online_features(traj, position, self.protocol, self.uses_probes)
        psi = self.model.predict([x])[0]
        return not reforc_continue(psi, self.model.horizons, position, budget, self.lam,
                                   self.protocol.answer_reserve)


# -- replay ------------------------------------------------------------------

def replay(traj, budget: int, rule, protocol, answer_mode: str = "natural") -> Outcome:
    """answer_mode: what a trace that closes </think> by itself answers with.

    natural  its own written answer when it fits the budget, else the short answer;
    short    always the one-line answer forced right after its </think> (the "end"
             probe), graded exactly like every forced stop.
    """
    if answer_mode not in ("natural", "short"):
        raise ValueError("answer_mode must be 'natural' or 'short'")
    chunk, reserve = protocol.chunk, protocol.answer_reserve
    limit = budget - reserve
    if budget % chunk or limit <= 0 or budget > protocol.max_think_tokens:
        raise ValueError(f"budget {budget} must be a positive multiple of {chunk} <= max_think_tokens")
    points = [(p, "grid") for p in range(chunk, limit, chunk) if traj.valid_prefix(p)]
    if traj.valid_prefix(limit):
        points.append((limit, "exhaust"))

    paid = 0                                   # online probe tokens already spent
    for p, kind in points:
        probe = traj.probe_at(p, kind)
        if probe is None:
            raise KeyError(f"missing {kind} probe at {p} for {traj.key}")
        answer_cost = probe.cost(0)
        if p + paid + answer_cost > budget:
            raise RuntimeError("replay reached a point it cannot answer at; accounting bug")
        if kind == "exhaust":
            return Outcome(_correct(probe), p + paid + answer_cost, p, "budget", paid)
        paid_next = paid + (answer_cost if rule.uses_probes else 0)
        next_point = min(p + chunk, limit)
        room_later = next_point + paid_next + probe.forced_tokens + protocol.probe_max_tokens <= budget
        if not room_later:
            return Outcome(_correct(probe), p + paid + answer_cost, p, "budget", paid)
        if rule.should_stop(traj, p, budget):
            return Outcome(_correct(probe), p + paid + answer_cost, p, "policy_stop", paid)
        paid = paid_next

    if traj.ended:                             # the model closed </think> before the next point
        e = traj.think_len
        if (answer_mode == "natural" and traj.answer_ids is not None and traj.answer_finish_reason == "stop"
                and traj.answer_correct is not None and e + paid + len(traj.answer_ids) <= budget):
            return Outcome(float(traj.answer_correct), e + paid + len(traj.answer_ids), e, "natural", paid)
        end = traj.end_probe()
        if end is not None and e + paid + end.cost(0) <= budget:
            return Outcome(_correct(end), e + paid + end.cost(0), e, "natural_forced", paid)
        return Outcome(0.0, min(budget, e + paid), e, "no_answer", paid)
    # Malformed trace (EOS before </think>): nothing to grade.
    return Outcome(0.0, min(budget, traj.think_len + paid), traj.think_len, "no_answer", paid)


def single_natural(traj, budget: int) -> Outcome:
    """The team's Single protocol: the natural answer if all of it fits in the budget, else abstain."""
    if traj.ended and traj.answer_ids is not None and traj.answer_finish_reason == "stop":
        total = traj.think_len + len(traj.answer_ids)
        if total <= budget:
            if traj.answer_correct is None:
                raise ValueError("replay needs graded trajectories (run adaptive_restart.grade)")
            return Outcome(float(traj.answer_correct), total, traj.think_len, "natural")
        return Outcome(0.0, budget, traj.think_len, "abstain")
    return Outcome(0.0, min(budget, traj.think_len), traj.think_len, "abstain")


def summarize(outcomes_by_uid: dict[str, list[Outcome]]) -> dict:
    """Accuracy averages trajectories within a problem, then problems (every problem in the denominator)."""
    per_problem = [np.mean([o.correct for o in outs]) for outs in outcomes_by_uid.values() if outs]
    flat = [o for outs in outcomes_by_uid.values() for o in outs]
    if not flat:
        return {"problems": 0}
    reasons: dict[str, int] = {}
    for o in flat:
        reasons[o.reason] = reasons.get(o.reason, 0) + 1
    return {
        "problems": len(per_problem),
        "trajectories": len(flat),
        "accuracy": float(np.mean(per_problem)),
        "mean_tokens": float(np.mean([o.tokens for o in flat])),
        "mean_probe_tokens": float(np.mean([o.probe_tokens for o in flat])),
        "answer_coverage": float(np.mean([o.answered for o in flat])),
        "reasons": reasons,
    }
