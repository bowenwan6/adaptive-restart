#!/usr/bin/env bash
# First GPU session: 5 dev problems x 4 trajectories (~0.1M tokens, minutes after the model loads).
# Check afterwards (see README "Smoke checklist"): run_stats.json throughput and think lengths,
# whether </think> appears in token_ids, prompt IDs vs the team's, probe vs natural answers.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/smoke_dev5}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -m adaptive_restart.collect_pat \
  --split dev --num-problems 5 --output "$OUT" "$@"
python -m adaptive_restart.grade "$OUT"
python -m adaptive_restart.inspect_run "$OUT"
