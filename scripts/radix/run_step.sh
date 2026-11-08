#!/bin/bash
# One experiment step. Usage: bash ~/ar/run_step.sh <step>
# Writes ~/ar/logs/<step>.log and ~/ar/done/<step> (success) or ~/ar/done/<step>.failed.
export CUDA_VISIBLE_DEVICES=0 HF_HOME=~/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
source ~/miniforge3/etc/profile.d/conda.sh
REV=40c069824f4251a91eefaf281ebe4c544efd3e18
STEP=$1; LOG=~/ar/logs/$STEP.log; mkdir -p ~/ar/done ~/ar/logs
echo "START $STEP $(date -u +%FT%TZ)" | tee -a "$LOG"
pat() {  # name problems split [extra]
  conda activate ~/ar/env && cd ~/ar/adaptive-restart || return 1
  python -m adaptive_restart.collect_pat --split "$3" --problems-file ~/ar/problems/$2 \
    --output runs/$1 --revision $REV "${@:4}"
}
sc() {   # outdir num-problems start num-samples max-new-tokens
  cd ~/ar/self_consistency || return 1
  local out=results/baselines/single_sc/qwen3_14b/$1; mkdir -p "$out"
  git rev-parse HEAD > "$out/env_commit.txt"; ~/ar/scvenv/bin/python -m pip freeze > "$out/env_pip_freeze.txt"
  nvidia-smi > "$out/env_gpu.txt"
  ~/ar/scvenv/bin/python -m src.experiments.run_math500 --model-name Qwen/Qwen3-14B --thinking \
    --start-index "$3" --num-problems "$2" --num-samples "$4" --max-new-tokens "$5" --seed 42 --output-dir "$out"
}
case "$STEP" in
  pat_smoke)        pat smoke_dev5 smoke_dev5.jsonl dev --wave 64 ;;
  pat_dev_1_100)    pat pat_dev_1_100 dev_1_100.jsonl dev --wave 200 ;;
  pat_test_10_109)  pat pat_test_10_109 test_10_109.jsonl test --wave 200 ;;
  pat_dev_101_300)  pat pat_dev_101_300 dev_101_300.jsonl dev --wave 200 ;;
  sc_debug)         sc debug_n2_t1024 3 0 2 1024 ;;
  sc_single)        sc benchmark_n1_t2048 100 10 1 2048 ;;
  sc_sc)            sc benchmark_n2_t1024 100 10 2 1024 ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac >> "$LOG" 2>&1
CODE=$?
if [ $CODE -eq 0 ]; then touch ~/ar/done/$STEP; else touch ~/ar/done/$STEP.failed; fi
echo "END $STEP exit=$CODE $(date -u +%FT%TZ)" | tee -a "$LOG"
exit $CODE
