#!/usr/bin/env bash
# Test PAT on the team's MATH-500 slice (indices 10-109), from the pinned jsonl in budget_forcing.
set -euo pipefail
cd "$(dirname "$0")/.."
START=${START:-10}
N=${N:-100}
JSONL=${JSONL:-../budget_forcing/math500_test.jsonl}
OUT=${OUT:-runs/pat_test_${START}_$((START + N - 1))}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -m adaptive_restart.collect_pat \
  --split test --start-index "$START" --num-problems "$N" --math500-jsonl "$JSONL" --output "$OUT" "$@"
python -m adaptive_restart.grade "$OUT"
