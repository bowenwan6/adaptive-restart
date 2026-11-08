"""Hand-built trajectories with exactly known probes, for accounting tests."""

from adaptive_restart.fake import THINK_END, THINK_START
from adaptive_restart.pat import Probe, ProbeSample, Trajectory
from adaptive_restart.protocol import Protocol, probe_plan

FORCED = 5          # tokens of the forced "</think>\n\nFinal answer:" text
AFTER_FORCED = 4    # tokens of "\n\nFinal answer:"
SAMPLE_LEN = 3      # tokens of each probe answer


def small_protocol(**changes) -> Protocol:
    base = dict(max_think_tokens=4096, budgets=(512, 1024, 2048, 4096), trajectories_per_problem=3)
    base.update(changes)
    return Protocol(**base)


def make_traj(protocol, *, think_len, ended, correct_from, uid="u", j=0, answer_len=50,
              answer_correct=None, answer_finish="stop", logprob=-0.1, prompt_len=100,
              answers=None) -> Trajectory:
    """A probe at kept-length p is correct iff p >= correct_from (the end probe uses think_len).

    `answers` optionally maps a grid position to the extracted answer string.
    """
    probes = []
    for position, kind in probe_plan(protocol, think_len, ended):
        n = protocol.exhaust_probe_samples if kind == "exhaust" else protocol.grid_probe_samples
        correct = position >= correct_from
        answer = (answers or {}).get(position, "42" if correct else f"w{position // protocol.chunk}")
        samples = [ProbeSample(token_ids=[1] * SAMPLE_LEN, text=" " + answer, mean_logprob=logprob,
                               extracted=answer, correct=correct) for _ in range(n)]
        probes.append(Probe(position, kind, AFTER_FORCED if kind == "end" else FORCED, samples))
    gen = [THINK_START] + [5] * (think_len - 2) + ([THINK_END] if ended else [6])
    stats = [{"start": s, "n": min(protocol.chunk, think_len - s), "mean_logprob": -0.3,
              "mean_entropy": 0.5, "waits": 1} for s in range(0, think_len, protocol.chunk)]
    if ended:
        finished_correct = think_len >= correct_from if answer_correct is None else answer_correct
    return Trajectory(
        uid=uid, j=j, seed=j, prompt_len=prompt_len, gen_ids=gen, ended=ended,
        finish_reason="stop" if ended else "length", has_think_start=True, chunk_stats=stats,
        probes=probes,
        answer_ids=[7] * answer_len if ended else None,
        answer_text="Final answer: 42" if ended else None,
        answer_finish_reason=answer_finish if ended else None,
        answer_correct=finished_correct if ended else None,
    )
