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
2. **The Restart action.** Discard the current reasoning and resample from the
   prompt. This includes an executor with the same interface as Yuetong's
   Continue, counterfactual labels, and an analysis of when restarting beats
   continuing.

Other method owners keep their own repositories. This one joins `CACTest` as
the submodule `adaptive_restart`.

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
- **Restart labels without per-state rollouts.** A restart never sees the
  discarded prefix, so Q(s, Restart) = p_fresh(problem, B - t). We estimate it
  from the problem's *other* trajectories, leaving the state's own trajectory
  out (`restart.restart_value_rows`).

**Shared with the team, not copied.**
- The prompt is `prompt.txt`, byte-identical to `budget_forcing/prompt.txt` and
  sha256-checked.
- Grading uses `self_consistency`'s `math500-v4-coordinate-spans` scorer
  through `scoring.TeamScorer`.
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
| `adaptive_restart/restart.py` | `restart_from_state` (team interface) and PAT-derived Restart values |
| `adaptive_restart/{collect_pat,grade,inspect_run,evaluate}.py` | Command-line entry points |
| `configs/qwen3_14b.json` | Default protocol (set `model_revision` before real runs) |
| `scripts/` | GPU-day commands |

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
- re-grades Muyun's archived v4 Single CSV and expects zero mismatches;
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
`--answer-mode natural` uses its own written answer instead. The team scorer
(v4) misreads many of Qwen3-14B's written answers; see
muyun-yang/self-consistency#1.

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

## Status (2026-11-08)

- **Tested on CPU (44 tests):**
  - protocol and data loading, checked against the pinned MATH-500 file and
    Muyun's archived problem IDs;
  - PAT collection logic;
  - features, forecaster, replay accounting;
  - Restart, both versions;
  - the command-line entry points end to end.
- **First GPU run (2026-11-08, RADIX 1× H200, vLLM 0.33.0, Qwen3-14B
  `40c069824f42`):**
  - collected dev 300×4 and MATH-500 10–109 ×4, at about 3,500 tok/s with
    a 99% prefix-cache hit rate;
  - the smoke checklist passed, and prompt IDs match budget_forcing's 5/5.
  - Evaluation summaries and the Pareto figure are in
    `results/eval_v1_short/` (logistic) and `results/eval_v1_short_mlp32/`.
    The per-state Restart CSVs and the raw runs stay out of git.
- **Not built yet:**
  - hidden-state (penultimate-layer) features, which bring this closer to
    Re-FORC;
  - a live online runner for the adaptive policy;
  - GSM8K and AIME loaders.
