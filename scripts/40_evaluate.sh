#!/usr/bin/env bash
# CPU only: train the forecaster on dev PAT, replay all rules on test PAT, build Restart tables.
set -euo pipefail
cd "$(dirname "$0")/.."
DEV=${DEV:-runs/pat_dev300/trajectories.graded.jsonl}
TEST=${TEST:-runs/pat_test_10_109/trajectories.graded.jsonl}
OUT=${OUT:-results/eval_v1}
python -m adaptive_restart.evaluate --dev "$DEV" --test "$TEST" --out "$OUT" "$@"
