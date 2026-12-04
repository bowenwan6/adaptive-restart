#!/bin/bash
# Runs the steps in order, one GPU job at a time. Skips finished steps, stops on a failure,
# on ~/ar/STOP, or when a step would not finish before the deadline in ~/ar/deadline_utc
# (epoch seconds; extending the node assignment can move it). Minutes per step are conservative estimates.
STEPS="pat_dev_1_100:20 pat_test_10_109:20 pat_dev_101_300:30 sc_debug:15 sc_single:110 sc_sc:60"
MARGIN_MIN=20     # leave time to copy results back before expiry
for item in $STEPS; do
  step=${item%%:*}; need=${item##*:}
  [ -f ~/ar/done/$step ] && { echo "skip $step (done)"; continue; }
  [ -f ~/ar/STOP ] && { echo "STOP file present, stopping before $step"; exit 0; }
  deadline=$(cat ~/ar/deadline_utc); now=$(date -u +%s)
  left=$(( (deadline - now) / 60 ))
  if [ $(( need + MARGIN_MIN )) -gt $left ]; then
    echo "not enough time for $step (need ${need}+${MARGIN_MIN} min, ${left} min left); stopping"; touch ~/ar/done/$step.skipped; exit 0
  fi
  echo "run $step ($(date -u +%H:%M) UTC, ${left} min left)"
  bash ~/ar/run_step.sh "$step" || { echo "step $step failed; queue stopped"; exit 1; }
done
echo "QUEUE DONE $(date -u +%FT%TZ)"
