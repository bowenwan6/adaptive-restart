#!/usr/bin/env bash
# Dev PAT on the MATH train split. Pilot with N=100, then rerun with N=300 into a new directory.
# Re-running the same command resumes an interrupted run.
set -euo pipefail
cd "$(dirname "$0")/.."
N=${N:-100}
OUT=${OUT:-runs/pat_dev${N}}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -m adaptive_restart.collect_pat \
  --split dev --num-problems "$N" --dev-seed 0 --output "$OUT" "$@"
python -m adaptive_restart.grade "$OUT"
