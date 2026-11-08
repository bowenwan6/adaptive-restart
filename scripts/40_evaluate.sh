#!/usr/bin/env bash
# CPU only: train the forecaster on dev PAT, replay all rules on test PAT, build Restart tables.
# Defaults match the 2026-11-08 run (dev 1-100 and 101-300, test = MATH-500 10-109).
set -euo pipefail
cd "$(dirname "$0")/.."
DEV=${DEV:-"runs/pat_dev_1_100/trajectories.graded.jsonl runs/pat_dev_101_300/trajectories.graded.jsonl"}
TEST=${TEST:-runs/pat_test_10_109/trajectories.graded.jsonl}
OUT=${OUT:-results/eval_v1_short}
# shellcheck disable=SC2086  # DEV is a space-separated list of files
python -m adaptive_restart.evaluate --dev $DEV --test "$TEST" --out "$OUT" "$@"
