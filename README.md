# adaptive-restart

Bowen Wang's part of Group 10's SLLM project, *Learning the Value of
Computation: Counterfactual Action-Value Control for Test-Time Reasoning*
(Qwen3-14B, thinking mode):

1. **Adaptive continuation (Re-FORC-style) baseline.** At every 512-token
   checkpoint a small forecaster predicts psi(h): the chance of a correct answer
   if the model thinks h more tokens and then answers. The rule keeps
   thinking only while some h pays for itself; otherwise it stops and forces
   the answer. This is the state-quality baseline the action-value controller
   has to beat (proposal Q2).
2. **The Restart action.** Start the attempt again within the remaining
   budget. By default the restart is *informed*: the new attempt's user
   message shows the earlier reasoning, marked as possibly wrong, with an
   instruction not to repeat it. Once the new attempt has written its Δ
   tokens, the earlier reasoning is dropped, and the common finish runs from
   the prompt plus the new reasoning only. A *fresh* restart (prompt only) is
   kept as a control. This includes Chen's `run_action` interface for
   Continue, Restart and Stop, counterfactual labels, and an analysis of when
   restarting beats continuing.

Other method owners keep their own repositories. This one is the
`adaptive_restart` submodule of `CACTest`.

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
  trace that is cut off abstains, so 2048 tokens give 37.5%. Muyun's HF
  Single 1×2048 run on the same slice gets 36/100 under v4 (44/100 under v5;
  [her report](https://github.com/muyun-yang/self-consistency/blob/main/results/reports/SELF_CONSISTENCY_QWEN3_14B_RESULTS.md)),
  so the vLLM and HF backends agree.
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
- This is the fresh Restart, valued from PAT. The informed Restart is
  measured directly in the action module below.

## Action module (Chen's diagram, 2026-11-10)

`adaptive_restart/actions.py` implements the team diagram "Action 模块内部工作流程"
for Continue, Restart and Stop; Branch is Muyun's. Details are in
[docs/CHEN_ACTIONS.md](docs/CHEN_ACTIONS.md).

```python
from adaptive_restart.actions import ActionProtocol, run_action
outcome = run_action(backend, state, "restart", ActionProtocol(), seed=0, finish="answer_now")
```

- Each call runs one action phase of at most Δ new thinking tokens, then the
  common finish (`answer_now` or `think_to_budget`), and returns one outcome.
- Every generated or inserted token is charged. C + action + finish ≤ B is
  checked for every outcome, and the input state is checked unchanged.

| Action | Action phase sees | Common finish sees |
|---|---|---|
| Continue | P + H | P + H + new reasoning |
| Restart (informed, default) | P, with H and a note inside the user turn | P + new reasoning |
| Restart (fresh) | P | P + new reasoning |
| Stop | (no action phase) | P + H |

- Restart's note is charged as inserted tokens. H is already in C, so it is
  not charged again.
- Since 2026-11-11 the finish drops H and the note.
  `ActionProtocol(restart_finish_keeps_earlier=True)` (collector flag
  `--restart-finish-keeps-earlier`) keeps them, as the 2026-11-10 run did.

### Results (2026-11-10, run before the finish dropped H)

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

- **Informed Restart wins at every cut point.** It beats Continue by 4.9–8.4
  points, fresh Restart by 8.2–26.7 and Stop by 6.9–15.2. All
  problem-clustered bootstrap 95% CIs exclude 0.
- **These numbers need a rerun.** In this run the finish still saw H. The
  action phase is the same under the new default, but the finish context is
  not, so the table does not yet describe the current Restart.
- **Forcing `</think>\n\n` is unreliable.** The model often keeps reasoning
  after it, and 20–33% of answers are cut off before they finish (by the
  1,024-token cap or by the budget). Every action is affected, so the
  comparison is fair but absolute accuracy is low. The PAT forcing
  (`</think>\n\nFinal answer:`, at most 48 tokens) is the proposed fix.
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
  graded with v4 (`math500-v4-coordinate-spans`, `1f4e87d`). Muyun's main has
  used v5 (`math500-v5-wrapped-labels`) since
  [self-consistency#1](https://github.com/muyun-yang/self-consistency/pull/1).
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
| `adaptive_restart/restart.py` | `restart_from_state` (Yuetong's Continue interface, fresh Restart) and PAT-derived Restart values |
| `adaptive_restart/actions.py` | Chen's `run_action`: Continue, Restart (informed or fresh), Stop, and the common finish |
| `adaptive_restart/sglang_engine.py` | Engine over a running SGLang server, with exact input IDs |
| `adaptive_restart/{collect_actions,grade_outcomes}.py` | Shared states and action outcomes; offline grades in a separate file |
| `adaptive_restart/{collect_pat,grade,inspect_run,evaluate}.py` | Command-line entry points |
| `configs/qwen3_14b.json` | Default protocol. `model_revision` is null here, so pass `--revision` (as `scripts/radix/` does) |
| `scripts/` | GPU-day commands; `plot_readme_figures.py` draws `docs/figures/`; `compare_action_runs.py` and `bootstrap_action_diffs.py` compare graded action runs |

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
- accepts the v4 or v5 scorer, re-grades Muyun's archived 0.6B Single CSV and
  expects zero mismatches (v5 leaves those grades unchanged);
- checks `restart_from_state` against Yuetong's real state validator and
  `Result`.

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

Re-running a collection command resumes it. A changed protocol, code version,
problem list or engine is refused, so use a new `--output` instead.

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

Chen's interface is `run_action` (see the action module above). The older
interface, matching Yuetong's Continue, runs the fresh Restart:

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

## Status (2026-11-11)

- **Tested on CPU (56 tests):**
  - protocol and data loading, checked against the pinned MATH-500 file and
    Muyun's archived problem IDs;
  - PAT collection logic;
  - features, forecaster, replay accounting;
  - Restart, both versions;
  - the action module: budget invariant, unchanged input state, the action
    and finish contexts of every action, infeasible cases;
  - the command-line entry points end to end.
- **First GPU run (2026-11-08, RADIX 1× H200, vLLM 0.33.0, Qwen3-14B
  `40c069824f42`):**
  - collected dev 300×4 and MATH-500 10–109 ×4, at about 3,500 tok/s with
    a 99% prefix-cache hit rate;
  - the smoke checklist passed, and prompt IDs match budget_forcing's 5/5.
  - Evaluation summaries and the Pareto figure are in
    `results/eval_v1_short/` (logistic) and `results/eval_v1_short_mlp32/`.
    The per-state Restart CSVs and the raw runs stay out of git.
- **Action-module run (2026-11-10, RADIX 1× H200, SGLang):** 23,196
  outcomes on 657 dev states (results above). Restart's finish changed
  afterwards, so the informed-Restart cells need a rerun.
- **Not built yet:**
  - hidden-state (penultimate-layer) features, which bring this closer to
    Re-FORC;
  - a live online runner for the adaptive policy;
  - GSM8K and AIME loaders;
  - a rerun of the action module with the new Restart finish and the
    `Final answer:` forcing.

## Contributing

`main` is protected: every change goes through a pull request (no approval
needed). Direct pushes, force pushes and deleting `main` are blocked, for
admins too.
