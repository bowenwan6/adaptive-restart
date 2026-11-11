# Chen's action module: Continue, Restart, Stop

`adaptive_restart/actions.py` implements the team diagram "Action 模块内部工作流程"
(2026-11-10) for the three single-path actions. Branch is Muyun's (`self_consistency`).

```python
from adaptive_restart.actions import ActionProtocol, run_action

outcome = run_action(backend, state, "restart", ActionProtocol(), seed=0, finish="answer_now")
```

`state` needs `state_id`, `problem_id`, `prompt_ids`, `prefix_ids`, `total_budget`,
`spent_tokens` (exact Qwen3-14B token IDs; no gold). `backend` is any engine with
`encode`, `decode` and `generate(requests)`: `SGLangEngine` (a running SGLang server),
`VLLMEngine`, or a test fake. `run_actions(engine, protocol, jobs)` batches many
(state, action, seed) jobs and is what the collector uses.

## Actions

| Action | Action-phase context | Finish context | Notes |
|---|---|---|---|
| `continue` | P + H | P + H + new reasoning | infeasible if H already closed `</think>` or ended |
| `restart` (default `informed`) | P with a note inside the user turn: the earlier reasoning H, marked as possibly wrong, and an instruction not to repeat it | P + new reasoning | the note text is inserted control text and is charged; H was already paid for (it is in C) and is not charged again |
| `restart` (`fresh`) | P only | P + new reasoning | |
| `stop` | none | P + H | answers at once |

Informed Restart looks at the earlier attempt only while it writes the new
reasoning. The common finish (thinking on to the budget, the forced insert and
the answer) drops the note and H, so it runs from the original prompt plus the
new reasoning: the diagram's "P + 新增推理". This is the default since
2026-11-11. `ActionProtocol(restart_finish_keeps_earlier=True)` keeps the note
and H in the finish, as the 2026-11-10 run did; it changes the protocol hash.

The action phase thinks for at most `delta` tokens (default 512), and never so far that
less than `finish_reserve` (512) tokens are left for the answer.

## Common finish

- `answer_now`: answer right after the action phase.
- `think_to_budget`: keep thinking until `finish_reserve` tokens are left, then answer.

If the model closes `</think>` itself, its own answer is used and nothing is inserted.
Otherwise `force_text` (`</think>\n\n`, 2 tokens) is inserted and the answer is sampled
with what is left of the budget (at most 1024 tokens). If the model writes its answer and
EOS without ever closing `</think>`, that text is the answer (`ended_in_thinking`).

The action phase is sampled once per job and shared by both finishes, so the two finish
rules are compared on identical action tokens.

## Accounting

`total_charged_tokens = spent_tokens + delta_generated_tokens + delta_inserted_tokens <= total_budget`,
checked for every outcome. EOS and `</think>` are charged. The input state is compared
before and after every batch and never changes.

## Outcome

Fields from Chen's screenshot: `state_id`, `action`, `status` (`ok` / `infeasible`),
`done`, `final_answer`, `finish_reason`, `delta_generated_tokens`,
`delta_inserted_tokens`, `delta_charged_tokens`, `total_charged_tokens`, `traces`.
Extra fields: `outcome_id` (sha256 of state, action, seed, finish, protocol hash),
`problem_id`, `seed`, `finish`, `protocol_hash`, `final_text`, and `intermediate`
(the single-path state the finish starts from: the diagram's
"动作阶段的中间结果"; for Restart its prompt is P and its prefix is the new
reasoning).

`final_answer` is left empty on the GPU. `python -m adaptive_restart.grade_outcomes`
fills a separate `grades.jsonl` (`final_answer`, `correct`, `evaluation_version`); the
outcomes file never holds gold.

`finish_reason`: `natural_answer`, `forced_answer`, `ended_in_thinking`,
`budget_exhausted`, with `_truncated` when the answer hit its token cap;
`prefix_already_ended` / `insufficient_budget` for infeasible jobs.

`traces` segments: `restart_note`, `action`, `think_to_budget`, `forced_insert`,
`answer`, each with its exact `token_ids`. `restart_note.kept_for_finish` says
whether the finish still saw the earlier attempt, and `answer.input_len` is the
length of the context the answer was sampled from.

## Seeds

With an SGLang server the seed is a rollout index: SGLang applies per-request
`sampling_seed` only with `--enable-deterministic-inference`, which is much slower.
Samples are independent, but a rerun does not repeat the same tokens.

## Collecting

```bash
python -m adaptive_restart.collect_actions states --pat <trajectories.jsonl> \
  --problems <problems without gold> --tokenizer <model dir> --cuts 512,1024,2048 \
  --budget 4096 --out states.jsonl
python -m adaptive_restart.collect_actions run --states states.jsonl --out <dir> \
  --tokenizer <model dir> --url http://127.0.0.1:30000 --seeds 0,1,2,3
```

The run is resumable (`outcome_id`) and stops starting new waves at `--deadline`.
`--restart-mode fresh` runs the plain Restart, and `--restart-finish-keeps-earlier`
reproduces the 2026-11-10 finish.
