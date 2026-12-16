# adaptive-restart

Part of Group 10's SLLM project, *Learning the Value of Computation:
Counterfactual Action-Value Control for Test-Time Reasoning* (Qwen3-14B,
thinking mode):

1. **Adaptive continuation (Re-FORC-style) baseline.** At every 512-token
   checkpoint a small forecaster predicts psi(h): the chance of a correct answer
   if the model thinks h more tokens and then answers. The rule keeps
   thinking only while some h pays for itself; otherwise it stops and forces
   the answer. This is the state-quality baseline the action-value controller
   has to beat (proposal Q2).
2. **The Restart action.** Start the attempt again within the remaining
   budget, then hand the problem to the team's shared policy, which finishes
   it. By default the restart is *informed*: the new attempt's user message
   shows the earlier reasoning, marked as possibly wrong, with an instruction
   not to repeat it. The shared policy then gets the original prompt plus the
   new reasoning only; the earlier reasoning is dropped, and its tokens stay
   charged. A *fresh* restart (prompt only) is kept as a control. This part
   also has counterfactual Restart labels from PAT and an analysis of when
   restarting beats continuing.

Other method owners keep their own repositories. This one is the
`adaptive_restart` submodule of `CACTest`.

## Shared train200 baseline (replay, 2026-12-16)

Qwen3-14B on the team's `shared_baseline_train200_v1`: 200 MATH train
problems, each asked from its original prompt, 4 trajectories per problem.
PAT was collected through an SGLang 0.5.21 server on one RADIX H100 and
graded with the self-consistency v5 scorer (`fe06b31`). The adaptive rule
uses the forecaster frozen from the 2026-11-08 run
(`results/eval_v1_short/forecaster.json`, trained on the 300 dev problems,
none of them in train200); nothing is refit. This is a **replay** of the
stored trajectories: it gives accuracy and charged tokens, not latency.

Accuracy / mean charged tokens, `--answer-mode natural`, first trajectory of
each problem (j = 0):

| Method | B = 1024 | B = 2048 | B = 4096 |
|---|---:|---:|---:|
| Single, natural end (no forced answer) | 11.0% / 994 | 38.5% / 1,733 | 62.0% / 2,602 |
| Forced answer at B | 68.5% / 938 | 79.5% / 1,682 | 85.0% / 2,580 |
| Adaptive, λ = 0 (team setting) | 63.0% / 755 | 75.0% / 1,449 | 83.5% / 2,331 |
| Adaptive, λ = 1e-4 | 62.5% / 739 | 73.0% / 1,217 | 78.5% / 1,550 |
| Oracle stop (upper bound) | 71.0% / 712 | 85.0% / 969 | 91.0% / 1,218 |

- Adaptive (λ = 0) is 5.5, 4.5 and 1.5 points below forcing the answer at
  B, and charges 19.5%, 13.9% and 9.7% fewer tokens. Its charged tokens
  include its probes (5, 24 and 47 on average).
- Single follows the team protocol: the model's own answer if it ends
  within B, otherwise no answer (it answers 12%, 42% and 66.5% of the
  problems). Most of the gain over Single comes from forcing an answer at
  the budget.
- The replay uses only the first probe sample at each checkpoint for
  features, decisions, the answer and cost, as one online probe would.
- Averaged over all 4 trajectories, no cell moves by more than 1.6 points.
  `--answer-mode short` (every stop graded by the forced one-line answer) is
  in `results/eval_train200_short/`.
- Summaries: `results/eval_train200_natural/` and
  `results/eval_train200_short/`. `pareto_j0.csv` is j = 0 and `pareto.csv`
  averages the 4 trajectories; `python scripts/summarize_train200.py --eval
  results/eval_train200_natural results/eval_train200_short --out FILE`
  prints all the tables. The raw run stays out of git; `summary.json`
  records its hash.

## Results (first 14B run, 2026-11-08)

Qwen3-14B (BF16, thinking) on MATH-500 indices 10–109, 4 trajectories per
problem, collected with vLLM on one H200. Every stop, natural or forced, is
graded by the one-line answer forced after `</think>`, so all stopping points
are comparable. Charged tokens include every probe a rule pays for. The
numbers come from `results/eval_v1_short/`, and
`python scripts/plot_readme_figures.py` redraws the figures (needs
matplotlib).

### Accuracy and tokens

![Accuracy against mean charged tokens for the fixed budget, the Re-FORC-style stop and the oracle stop](docs/figures/pareto.png)

Each cell is accuracy / mean charged tokens:

| Budget | Team protocol (cut off = abstain, v4) | Forced answer at budget | Oracle stop | Re-FORC-style, λ=0 | Re-FORC-style, λ=1e-4 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 17.8% | 75.5% / 898 | 78.5% / 682 | 67.5% / 749 | 67.3% / 720 |
| 2048 | 37.5% | 81.5% / 1,447 | 85.5% / 877 | 79.8% / 1,246 | 79.8% / 1,104 |
| 4096 | 56.0% | 86.3% / 2,058 | 90.8% / 1,117 | 85.5% / 1,876 | 84.5% / 1,391 |
| 8192 | 66.5% | 90.0% / 2,620 | 94.8% / 1,360 | 89.5% / 2,333 | 86.0% / 1,516 |

- **Forcing an answer at the budget matters most.** Under the team protocol a
  trace that is cut off abstains, so 2048 tokens give 37.5%. The HF Single
  1×2048 run of the self-consistency repository on the same slice gets
  36/100 under v4 (44/100 under v5; its
  `results/reports/SELF_CONSISTENCY_QWEN3_14B_RESULTS.md`), so the vLLM and HF
  backends agree.
- **Stopping earlier has room.** The oracle stops at the first checkpoint
  whose forced answer is right. From 2K to 8K it is 4–5 points above the
  forced answer with 52–61% of its tokens.
- **Re-FORC-style v1** (black-box features, logistic forecaster): from 2K to
  8K, λ=0 saves 9–14% of tokens for 0.5–1.8 points, and λ=1e-4 saves 24–42%
  for 1.8–4 points. At 1K it is worse than not stopping early. An MLP
  (`results/eval_v1_short_mlp32/`) gives about the same.
- λ was swept on the test slice to draw the curve. Choose it on dev before
  reporting a single number.

### Forecaster

![AUROC of the forecaster at each horizon h](docs/figures/forecaster_auroc.png)

- 5-fold cross-validation on the dev set, grouped by problem (6,084 states
  at h=0).
- AUROC falls from 0.84 at h=0 to 0.68 at h=4096, and ECE stays at or below
  0.05. The MLP goes from 0.85 to 0.65.

### Restart vs Continue

![Mean Q of Restart and Continue at each budget](docs/figures/restart_vs_continue.png)

| Budget B | States | Q(Restart) | Q(Continue) | Restart better |
|---:|---:|---:|---:|---:|
| 1024 | 385 | 0.557 | 0.745 | 4.7% |
| 2048 | 853 | 0.642 | 0.754 | 5.0% |
| 4096 | 1,357 | 0.661 | 0.764 | 5.2% |
| 8192 | 1,819 | 0.708 | 0.786 | 6.7% |

- Both arms answer at budget B. Continue runs the same trajectory on to B.
  Restart's value is the mean over the problem's other 3 trajectories, given
  the B − t tokens that are left.
- Restarting is worse on average at every budget. The gap narrows from 0.19
  to 0.08 as the budget grows, and the share of states where Restart wins
  rises from 4.7% to 6.7%.
- Continue's label is a single sample and Restart's a mean of 3, so both are
  noisy.
- This is the fresh Restart, valued from PAT. The informed Restart was
  measured directly in the 2026-11-10 action run below.

## Restart action and the shared policy

`adaptive_restart/actions.py` implements Restart under the team's action
contract. Details are in [docs/RESTART_ACTION.md](docs/RESTART_ACTION.md).

```python
from adaptive_restart.actions import run_action

outcome = run_action(backend, state, action="restart", protocol={"delta": 512},
                     shared_policy=shared_policy, seed=0)
```

- **The action does not answer.** It runs one action stage, then calls the
  shared policy, `shared_policy(state, backend, *, max_new_tokens, seed)`,
  with the original problem plus the new reasoning and all the budget that
  is left. The outcome's answer is the shared policy's.
- **The shared policy's prompt is not part of this repository.** Restart
  calls it, checks what it returns and charges its tokens.
- **Δ caps the whole action stage, inserted note included.** The stage
  samples freely: it stops at EOS or at the cap, not at `</think>`, and is
  never filled to length. What it leaves goes to the shared policy.
- **Before the handoff, the earlier reasoning H and the note are dropped.**
  Their tokens stay charged.
- **The outcome holds the final answer, the costs of the whole call and
  content-free stage summaries.** No reasoning text or token IDs.
- **One backend.** The action and the shared policy use the backend the
  controller passes: the Transformers backend of either teammate repository,
  or this repository's SGLang or vLLM engine.

| Phase | Context | Charged |
|---|---|---|
| Restart, informed (default) | P, with H and a note inside the user turn | note (inserted) + new reasoning (generated) |
| Restart, fresh | P | new reasoning |
| Shared policy | P + new reasoning | what it reports |

Budget example, B = 4096 and Δ = 512 (the note is 70 Qwen3 tokens):

| | Tokens | Spent after it |
|---|---:|---:|
| Before the action (C) | 1,024 | 1,024 |
| Restart note (inserted) | 70 | 1,094 |
| New reasoning (at most) | 442 | 1,536 |
| Left for the shared policy (at least) | 2,560 | |

### Earlier results (2026-11-10, built-in finish)

These come from the earlier protocol: each action answered on its own right
after the action phase (a built-in finish that forced `</think>\n\n`), and
that finish still saw H. They are not comparable with the shared-policy
contract and will be rerun once the shared policy exists. The code of that
run is at commit `aabd799`.

Setup:
- Qwen3-14B on one RADIX H200 with SGLang.
- 657 states cut at 512, 1024 and 2048 tokens from the 2026-11-08 dev
  trajectories (MATH train, 294 problems, trajectory 0).
- B = 4096, Δ = 512, at least 4 seeds per state and action; 23,196 outcomes.

Accuracy under the team scorer v5, answering right after the action phase.
Mean charged tokens are in brackets:

| Spent | States | Continue | Restart (informed) | Restart (fresh) | Stop |
|---:|---:|---:|---:|---:|---:|
| 512 | 294 | 69.3% (1,434) | **76.0%** (1,416) | 67.9% (1,516) | 69.1% (993) |
| 1024 | 226 | 67.5% (2,024) | **72.5%** (1,992) | 63.4% (2,112) | 64.8% (1,572) |
| 2048 | 137 | 62.1% (3,199) | **70.5%** (3,051) | 43.8% (3,299) | 55.3% (2,738) |

- **Informed Restart won at every cut point.** It beat Continue by 4.9–8.4
  points, fresh Restart by 8.2–26.7 and Stop by 6.9–15.2. All
  problem-clustered bootstrap 95% CIs exclude 0.
- **Forcing `</think>\n\n` is unreliable.** The model often keeps reasoning
  after it, and 20–33% of answers are cut off before they finish (by the
  1,024-token cap or by the budget). Every action is affected, so the
  comparison is fair but absolute accuracy is low. Under the new contract,
  how to answer is the shared policy's choice; the PAT forcing
  (`</think>\n\nFinal answer:`, at most 48 tokens) is one option.
- The raw run stays out of git. `scripts/compare_action_runs.py` and
  `scripts/bootstrap_action_diffs.py` rebuild the tables from graded outcomes.

## Design

**Probe-annotated trajectories (PAT).** For every problem we collect M=4
trajectories of up to 8192 thinking tokens. At every multiple of 512 we keep
the prefix, force the answer channel open with `</think>\n\nFinal answer:`,
sample a one-line answer and grade it. We also probe at 512k-64, where a hard
budget forces the answer, and right after the model's own `</think>`.

This one dataset is enough for:

- **Forecaster labels.** y[h] at state (trajectory, p) is the probe at p+h.
- **Exact offline replay of any stop rule** (`policy.replay`). Charged tokens
  are thinking + forced text + answer + every probe the rule paid for, and
  they never exceed the budget.
- **Baselines.** Single under the team's protocol (abstain when cut off), and
  Single with a forced answer at the budget.
- **Fresh-Restart labels without per-state rollouts.** A fresh restart never
  sees the discarded prefix, so Q(s, Restart) = p_fresh(problem, B - t). We estimate it
  from the problem's *other* trajectories, leaving the state's own trajectory
  out (`restart.restart_value_rows`).

**Shared with the team, not copied.**
- The prompt is `prompt.txt`, byte-identical to `budget_forcing/prompt.txt` and
  sha256-checked.
- Grading uses `self_consistency`'s scorer through `scoring.TeamScorer`, and
  `grade.json` records its `evaluation_version`. The 2026-11-08 runs were
  graded with v4 (`math500-v4-coordinate-spans`, `1f4e87d`). The
  self-consistency main branch has used v5 (`math500-v5-wrapped-labels`)
  since its PR #1.
- Restart validates states and builds `Result`s with
  `budget_forcing/sllm_exp/methods.py`.

Teammates' repos are found as sibling checkouts, as CACTest submodules, or
through `SC_REPO` / `BF_REPO`. Every manifest records their commits and file
hashes.

## Layout

| Path | What |
|---|---|
| `adaptive_restart/protocol.py` | Every protocol choice; `Protocol.hash()` goes into manifests |
| `adaptive_restart/data.py` | MATH-500 slices (pinned) and the MATH train dev set (disjoint, deduplicated) |
| `adaptive_restart/engine.py` | `VLLMEngine`: batched, token-exact, prefix caching on |
| `adaptive_restart/fake.py` | Toy engine for CPU tests and `--fake` dry runs |
| `adaptive_restart/pat.py` | PAT data model, collection, JSONL storage |
| `adaptive_restart/features.py` | Online features at a checkpoint (tested for no lookahead) |
| `adaptive_restart/forecaster.py` | psi(h \| s) labels, numpy model, CV metrics (AUROC, ECE) |
| `adaptive_restart/policy.py` | Rules (fixed, oracle, confidence/DEER-like, forecast/Re-FORC) and replay |
| `adaptive_restart/restart.py` | `restart_from_state` (the budget-forcing Continue interface, fresh Restart) and PAT-derived Restart values |
| `adaptive_restart/actions.py` | `run_action`: Restart (informed or fresh), then the shared policy |
| `adaptive_restart/action_backends.py` | The three backend shapes Restart accepts, behind one interface |
| `adaptive_restart/sglang_engine.py` | Engine over a running SGLang server: exact input IDs, plus the output logprobs and top-k that PAT needs |
| `adaptive_restart/{collect_actions,grade_outcomes}.py` | Shared states from PAT; offline grades of the 2026-11-10 action outcomes |
| `adaptive_restart/{collect_pat,grade,inspect_run,evaluate}.py` | Command-line entry points |
| `configs/qwen3_14b.json` | Default protocol. `model_revision` is null here, so pass `--revision` (as `scripts/radix/` does) |
| `scripts/` | GPU-day commands; `plot_readme_figures.py` draws `docs/figures/`; `compare_action_runs.py` and `bootstrap_action_diffs.py` compare graded 2026-11-10 action runs; `sglang/` ran the 2026-12-16 train200 collection, `check_train200_prompts.py` and `check_sglang_logprobs.py` check prompt IDs and logprobs before it, and `summarize_train200.py` prints its tables |

## Setup

CPU (tests, grading, analysis):

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m unittest discover -s tests -t . -v
```

Tests that need the teammates' repos skip unless the repos are checked out
next to this one, or found through `SC_REPO=/path/to/self_consistency` and
`BF_REPO=/path/to/budget_forcing`. With both present, the suite:
- accepts the v4 or v5 scorer, re-grades the self-consistency repository's
  archived 0.6B Single CSV and expects zero mismatches (v5 leaves those
  grades unchanged);
- checks `restart_from_state` against the budget-forcing repository's real
  state validator and `Result`;
- reads both repositories' backend source and checks that the Restart
  adapters call `continue_from_state` and `HFBackend.generate` as defined
  there.

The scorer tests also need `math-verify` (in `requirements-cpu.txt`).

GPU (Linux + CUDA, Qwen3-14B BF16 needs at least 40 GB; an 80 GB card is the
target):

```bash
python -m pip install -r requirements.txt
export HF_HOME=/big/disk/hf_cache   # 14B weights are about 30 GB
```

## Run

```bash
scripts/00_smoke.sh                       # 5 dev problems: collect, grade, inspect
N=100 scripts/10_pat_dev.sh               # dev pilot; later N=300
scripts/11_pat_test.sh                    # MATH-500 indices 10-109 (team slice)
scripts/40_evaluate.sh                    # CPU: forecaster, Pareto table, Restart tables
```

`evaluate` takes several dev runs (`--dev A.jsonl B.jsonl`). By default,
`--answer-mode short` grades a trace that closed `</think>` itself by the
one-line answer forced right after it, exactly like every forced stop.
`--answer-mode natural` uses its own written answer instead. The team's v4
scorer misreads many of Qwen3-14B's written answers (`**Final answer:** x` is
read as `** x`). v5 fixes these wrapped labels, but still misses an answer
written on the line after the label and an answer written as a sentence.

`scripts/radix/` holds the scripts that ran the 2026-11-08 queue on a RADIX
H200 node: environment setup, one step per call, and a deadline-aware queue.

`collect_pat --engine sglang --sglang-url URL` collects PAT through a
running SGLang server instead of vLLM. The forecaster was trained on vLLM's
logprobs, which are taken before temperature. Start the server with
`SGLANG_RETURN_ORIGINAL_LOGPROB=1` to get the same, check it against a
stored vLLM dev run with `scripts/check_sglang_logprobs.py`, and pass
`--logprob-mode original`, which goes into the manifest. Without
`--enable-deterministic-inference` SGLang ignores per-request seeds, so
samples are independent but a rerun does not repeat them; the manifest
records `seeded: false`.

`evaluate --forecaster results/eval_v1_short/forecaster.json --test RUN`
replays a new run with a frozen forecaster: no `--dev`, no refit and no CV.
Its horizons and protocol hash must match the run's. Every evaluation also
writes `pareto_j0.csv` (the Pareto table on trajectory 0 only, one run per
problem) and `outcomes.csv` (one row per trajectory, budget and rule).

`scripts/sglang/` ran the 2026-12-16 train200 collection on a RADIX H100:
`setup.sh` builds the environment and fetches the pinned weights, and
`run_train200.sh STEP OUT_DIR` runs one step per call (test, server, check,
collect, grade, evaluate, pack, stop). The node had no CUDA toolkit, so the
server step turns DeepGEMM off, compiles kernels with the pip CUDA wheel's
`nvcc`, and samples with SGLang's PyTorch sampler.

Re-running a collection command resumes it. A changed protocol, code version,
problem list or engine is refused, so use a new `--output` instead.
Collection goes trajectory by trajectory (trajectory 0 of every problem
first), so a run cut short still covers every problem once.

`--fake` runs the whole pipeline with the toy engine (grade it with
`--scorer exact`). Use it only to check plumbing.

### Smoke checklist (first GPU session)

- `inspect.json`:
  - `closing_token_ids` should be `[151668]` (`</think>`);
  - `missing_think_start` should be 0.
- `run_stats.json`:
  - `generated_tokens_per_second` and `mean_think_tokens` replace the
    estimates in the plan;
  - `engine_stats.cached_prompt_tokens / prompt_tokens` should be high
    (prefix caching).
- Prompt IDs: compare `engine.prompt_ids(q)` with the `prompt_token_ids`
  stored by budget_forcing for the same problem.
- `end_probe_vs_natural.same_correctness`: if the short forced answer often
  disagrees with the model's own answer, revisit the forcing text
  (`QWEN_STOP_THINKING` is the ablation).

## Team interface: Restart

The controller calls `run_action` (see the Restart action above). The older
interface, matching the budget-forcing Continue, runs the fresh Restart:

```python
from adaptive_restart.restart import restart_from_state
results = restart_from_state(backend, state, budget=2048, action_tokens=512, seed=problem_seed, k=2)
```

- Same arguments, validation and budget semantics as
  `budget_forcing.sllm_exp.methods.continue_from_state`.
- Seeds are `seed + 40000 + r` (action) and `seed + 50000 + r` (finish).
  Continue uses +10000/+20000 and early completion +30000.
- `Result.output_ids` is the **new trace only**; the discarded prefix is in
  `events[0]`. So `charged_tokens == len(prefix) + len(output_ids)`.

## Status (2026-12-16)

- **Tested on CPU (82 tests).** On 2026-12-04 the first 70 passed with both
  teammate repositories at the CACTest pins. On 2026-12-16 all 82 ran on
  the train200 node with the self-consistency repository only: 79 passed
  and the 3 that need budget-forcing were skipped. They cover:
  - protocol and data loading, checked against the pinned MATH-500 file and
    the self-consistency repository's archived problem IDs;
  - PAT collection logic;
  - features, forecaster, replay accounting;
  - the fresh Restart interface (`restart_from_state`);
  - the Restart action: Δ including the note, free generation, the handoff
    (P + new reasoning only), the shared-policy checks, budget invariant,
    unchanged input state and the edge cases;
  - the three backend adapters, including the teammates' real backend
    signatures;
  - the SGLang engine's request bodies and replies: logprobs matched to the
    generated tokens, stop tokens, and n > 1 expanded and regrouped;
  - the command-line entry points end to end, including the frozen-forecaster
    replay.
- **First GPU run (2026-11-08, RADIX 1× H200, vLLM 0.33.0, Qwen3-14B
  `40c069824f42`):**
  - collected dev 300×4 and MATH-500 10–109 ×4, at about 3,500 tok/s with
    a 99% prefix-cache hit rate;
  - the smoke checklist passed, and prompt IDs match budget_forcing's 5/5.
  - Evaluation summaries and the Pareto figure are in
    `results/eval_v1_short/` (logistic) and `results/eval_v1_short_mlp32/`.
    The per-state Restart CSVs and the raw runs stay out of git.
- **Action run (2026-11-10, RADIX 1× H200, SGLang):** 23,196 outcomes on
  657 dev states under the earlier built-in finish (results above).
- **Train200 replay (2026-12-16, RADIX 1× H100, SGLang 0.5.21):**
  - collected 200×4 trajectories in 27 minutes at about 1,870 generated
    tok/s, with 86% of prompt tokens served from the prefix cache;
  - prompt IDs match the shared package's 200/200;
  - SGLang's logprobs match the vLLM chunk statistics stored for the same
    dev trajectories (median |Δ| 0.001);
  - results at the top of this README.
- **Not built yet:**
  - a rerun of Restart under the shared-policy contract, once the shared
    policy is written;
  - hidden-state (penultimate-layer) features, which bring this closer to
    Re-FORC;
  - a live online runner for the adaptive policy (the train200 numbers are
    a replay);
  - GSM8K and AIME loaders.

## Contributing

`main` is protected: every change goes through a pull request (no approval
needed). Direct pushes, force pushes and deleting `main` are blocked, for
admins too.
