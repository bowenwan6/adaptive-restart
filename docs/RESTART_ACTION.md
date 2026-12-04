# Restart action and the shared policy

`adaptive_restart/actions.py` implements Restart under the team's action
contract: the action runs one stage, then hands the problem to the shared
policy, the finishing step every action shares, and returns its answer.
Continue, Stop and Branch live in their own repositories.

```python
from adaptive_restart.actions import run_action

outcome = run_action(backend, state, action="restart", protocol={"delta": 512},
                     shared_policy=shared_policy, seed=0)
```

## Inputs

**`state`**, the shared state (exact Qwen3-14B token IDs, never gold):

| Field | |
|---|---|
| `state_id`, `problem_id` | required |
| `prompt_ids` (P) | required, non-empty |
| `prefix_ids` (H) | required; the earlier reasoning |
| `total_budget` (B), `spent_tokens` (C) | required; `len(H) <= C <= B` |
| `remaining_tokens` | optional; must equal B − C |
| `question`, `has_thinking_end` | optional; `has_thinking_end` must match H |
| `model_name`, `model_revision`, `tokenizer_fingerprint`, `generation_signature`, `enable_thinking` | optional; compared with the backend when both report them |

A state that carries `gold`, `gold_answer`, `answer` or `correct` is refused.
The action never changes the state it is given (checked on every call).

**`backend`** is the one backend the controller uses for every action and for
the shared policy. Restart accepts three shapes as they are:

| Backend | Used through |
|---|---|
| Transformers backend of the self-consistency repository | `continue_from_state(state, num_samples=1, max_new_tokens, seed)`, with a state whose prompt is the stage context and whose prefix is empty |
| `HFBackend` of the budget-forcing repository | `generate(prefix, limit, seed, stop_on_think_end=False, temperature=…, top_p=…, top_k=…)` |
| This repository's engines (`SGLangEngine`, `VLLMEngine`) | `generate([Request(...)])`. Their sampling is fixed when they are built, so it must match the protocol |

`adaptive_restart/action_backends.py` holds these adapters. The original
backend object, not an adapter, is what the shared policy receives.

**`protocol`** is an `ActionProtocol` or a mapping. A mapping must give
`delta` (`action_budget` is accepted as another name); keys of other actions,
such as `num_branches`, are ignored.

| Key | Default | |
|---|---|---|
| `delta` | 512 | cap on the whole action stage, inserted note included |
| `min_shared_policy_tokens` | 1 | the stage always leaves the shared policy at least this much |
| `restart_mode` | `informed` | or `fresh` |
| `restart_note_head`, `restart_note_tail` | see `actions.py` | the note around the earlier attempt |
| `temperature`, `top_p`, `top_k` | 0.6, 0.95, 20 | stage sampling |

**`shared_policy(state, backend, *, max_new_tokens, seed)`** finishes the
problem. Its prompt is not part of this repository.

**`seed`**: a 32-bit integer. The stage samples with `seed`, and the shared
policy is called with `(seed + 1) % 2**32`.

## Steps

1. **Budget.** `remaining = B − C`. The stage may use at most
   `cap = min(delta, remaining − min_shared_policy_tokens)` tokens.
2. **Action stage.**
   - `informed`: the user turn shows the earlier attempt inside a note that
     calls it possibly wrong and asks for a new attempt that does not repeat
     it: `P[:cut] + note_head + H' + note_tail + P[cut:]`, where `cut` is the
     last `<|im_end|>` of P and H' is H without `<think>`, `</think>`,
     `<|im_end|>` and `<|endoftext|>`.
   - `fresh`: P only.
   - The note is charged as inserted tokens. H was paid for already (it is
     inside C), so showing it again costs nothing new.
   - The new reasoning is sampled freely until EOS or `cap − len(note)`
     tokens. It does not stop at `</think>` and is never filled to length.
3. **Handoff.** The note and H are dropped; their tokens are not refunded.
   The shared policy gets P plus the new reasoning and every token that is
   left:
   `shared_policy(handoff, backend, max_new_tokens=handoff["remaining_tokens"], seed=seed + 1)`.
4. **Result.** The shared policy's answer, the costs of the whole call and
   content-free stage summaries.

### Budget example

B = 4096, C = 1024, Δ = 512. With the Qwen3 tokenizer the note is 70 tokens.

| | Tokens | Spent after it |
|---|---:|---:|
| Before the action (C) | 1,024 | 1,024 |
| Restart note (inserted) | 70 | 1,094 |
| New reasoning (at most) | 442 | 1,536 |
| Left for the shared policy (at least) | 2,560 | |

If the new reasoning reaches EOS earlier, everything it did not use goes to
the shared policy.

## Handoff state

| Field | Value |
|---|---|
| `state_id` | sha256 of (P, new reasoning, B, spent) |
| `source_state_id` | the input `state_id` |
| `problem_id`, `question` | from the input (`question` defaults to `""`) |
| `prompt_ids` | P |
| `prefix_ids` | the new reasoning, exact token IDs |
| `total_budget` | B |
| `spent_tokens` | C + note + new reasoning |
| `remaining_tokens` | B − `spent_tokens` |
| `finish_reason` | `eos` or `length` (of the new reasoning) |
| `has_thinking_end` | whether the new reasoning contains `</think>` |
| model identity fields | from the backend, else from the input state |

The shared policy gets a copy, so changing it changes nothing in the action.

## What the shared policy returns

A mapping with `status`, `done`, `final_answer` (text or `None`),
`finish_reason`, `delta_generated_tokens`, `delta_inserted_tokens`,
`delta_charged_tokens`, `total_charged_tokens` and `traces` (a list);
`latency_sec` is optional. Restart raises `ValueError` unless:

- every field is present and has the right type, and the costs are
  non-negative integers;
- `delta_charged_tokens == delta_generated_tokens + delta_inserted_tokens`;
- `delta_charged_tokens <= handoff["remaining_tokens"]`;
- `total_charged_tokens == handoff["spent_tokens"] + delta_charged_tokens`;
- `done` is `True` whenever `status == "ok"`;
- `latency_sec`, if given, is a non-negative number.

An exception raised by the shared policy is not caught.

## Outcome

Fields are listed explicitly, so nothing else from the stage or the shared
policy leaks out:

| Field | |
|---|---|
| `state_id`, `problem_id`, `action` (`restart`), `restart_mode`, `seed` | the call |
| `status`, `done`, `final_answer`, `finish_reason` | from the shared policy |
| `delta_generated_tokens`, `delta_inserted_tokens`, `delta_charged_tokens` | stage + shared policy |
| `total_charged_tokens` | C + stage + shared policy, never above B |
| `traces` | one summary per phase (`restart`, `shared_policy`): limits, costs, finish reasons; no text, no token IDs |
| `shared_policy_called`, `action_stage_reason` | `restarted`, `insufficient_stage_budget` or `budget_exhausted` |
| `action_stage_generated_tokens`, `action_stage_inserted_tokens`, `action_stage_charged_tokens` | the stage alone |
| `requested_action_budget`, `allocated_action_budget`, `shared_policy_budget` | Δ, the cap, what the shared policy got |
| `action_stage_seed`, `shared_policy_seed`, `latency_sec` | |
| `format` (`action-outcome-v2`), `protocol_hash` | |

The shared policy's own `traces` are not passed on, since they may hold
reasoning.

## Edge cases

- **No budget left** (`C == B`): the shared policy is not called;
  `status="infeasible"`, `done=True`, `final_answer=None`,
  `finish_reason="budget_exhausted"`, all costs 0.
- **No room for the note and one new token:** the stage is skipped and the
  input state goes to the shared policy as it is, with
  `action_stage_reason="insufficient_stage_budget"`.
- **Nothing to show** (H empty, or only delimiters): an informed restart runs
  as a fresh one; the stage trace says `mode: fresh`.
- **H already ended** (`</think>` or EOS inside H): Restart still runs; the
  delimiters and EOS are left out of the copy the note shows.
- **The new reasoning ends with EOS:** it is handed over with
  `finish_reason="eos"`; what to do with it is the shared policy's choice.

## Seeds

With an SGLang server the seed is a rollout index: SGLang applies
per-request `sampling_seed` only with `--enable-deterministic-inference`,
which is much slower. Samples are independent, but a rerun does not repeat
the same tokens.

## Building states

```bash
python -m adaptive_restart.collect_actions states --pat <trajectories.jsonl> \
  --problems <problems without gold> --tokenizer <model dir> --cuts 512,1024,2048 \
  --budget 4096 --out states.jsonl
```

## Changes from the 2026-11-10 version

- Restart no longer answers on its own. The two built-in finishes
  (`answer_now`, `think_to_budget`), `force_text`, `finish_reserve` and
  `answer_max_tokens` are gone; the shared policy finishes instead.
- Δ now includes the note. Before, Δ covered the new reasoning only, so a
  stage could use up to 582 tokens.
- The stage no longer stops at `</think>`.
- The outcome no longer carries `final_text`, `intermediate` or traces with
  token IDs.
- Continue and Stop, the batched `run_actions`, `outcome_id` and
  `collect_actions run` are removed. That code, and the 2026-11-10 run it
  produced, are at commit `aabd799`. `grade_outcomes.py`,
  `scripts/compare_action_runs.py` and `scripts/bootstrap_action_diffs.py`
  still read the 2026-11-10 outcome files.
