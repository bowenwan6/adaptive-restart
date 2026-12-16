#!/usr/bin/env bash
# The shared train200 Adaptive baseline, replay version: PAT through our own
# SGLang server on one GPU, graded with the team scorer, replayed with the
# frozen forecaster. One step per call, so each can be checked before the next.
#
#   scripts/sglang/run_train200.sh STEP OUT_DIR
#   STEP: test | server | check | collect | grade | evaluate | pack | stop
#
# Inputs ($AR_IN, default ~/ar_in): shared_baseline_train200_v1/ and the vLLM
# dev run pat_dev_1_100/ (manifest.json, problems.jsonl, trajectories.graded.jsonl).
# LOGPROB_MODE=original asks the server for raw (pre-temperature) logprobs, as
# vLLM reported them when the forecaster's training data was collected;
# LOGPROB_MODE=default leaves the server's default. `check` decides which one.
set -euo pipefail
STEP=$1
OUT=$2
ENV=${AR_ENV:-$HOME/ar_env}
PY="$ENV/bin/python"
export PATH="$ENV/bin:$PATH"        # ninja (SGLang compiles some kernels on first use)
export HF_HOME=${HF_HOME:-$HOME/hf}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
IN=${AR_IN:-$HOME/ar_in}
SC=${SC_REPO:-$HOME/sc}
PORT=${PORT:-30000}
MODE=${LOGPROB_MODE:-original}
REV=40c069824f4251a91eefaf281ebe4c544efd3e18
URL="http://127.0.0.1:$PORT"
mkdir -p "$OUT"
cd "$REPO"

case "$STEP" in
  test)
    SC_REPO="$SC" "$PY" -m unittest discover -s tests -t . 2>&1 | tail -5 | tee "$OUT/unittest.txt"
    ;;
  server)
    if [ "$MODE" = original ]; then
      export SGLANG_RETURN_ORIGINAL_LOGPROB=1      # sampler.py: log_softmax of the logits before temperature
    fi
    # DeepGEMM (FP8 / MoE kernels) is not used by a BF16 dense model, and importing it needs a CUDA
    # toolkit; the pip wheel nvidia/cu13 provides nvcc for any kernel that is compiled on first use.
    export SGLANG_ENABLE_JIT_DEEPGEMM=0
    # --sampling-backend pytorch: FlashInfer's sampling kernels are compiled on the first request, and
    # its bundled CCCL headers reject the pip nvcc; the PyTorch sampler draws from the same
    # temperature / top-k / top-p distribution.
    if [ -z "${CUDA_HOME:-}" ]; then
      CUDA_HOME="$("$PY" -c 'import nvidia; print(list(nvidia.__path__)[0])')/cu13"
      export CUDA_HOME
    fi
    export PATH="$CUDA_HOME/bin:$PATH"
    setsid nohup "$PY" -m sglang.launch_server --model-path Qwen/Qwen3-14B --revision "$REV" \
      --dtype bfloat16 --host 127.0.0.1 --port "$PORT" --context-length 10240 \
      --mem-fraction-static 0.85 --sampling-backend pytorch \
      > "$OUT/server_$MODE.log" 2>&1 < /dev/null &
    echo $! > "$OUT/server.pid"
    for _ in $(seq 1 180); do
      if curl -sf "$URL/health" > /dev/null; then echo "server up ($MODE)"; exit 0; fi
      sleep 5
    done
    echo "server did not come up; see $OUT/server_$MODE.log" >&2
    exit 1
    ;;
  check)
    "$PY" scripts/check_train200_prompts.py --package "$IN/shared_baseline_train200_v1" \
      --out "$OUT/check_prompts.json" > "$OUT/check_prompts.txt" && echo "prompts: pass" \
      || { echo "prompts: FAIL"; tail -20 "$OUT/check_prompts.txt"; exit 1; }
    "$PY" scripts/check_sglang_logprobs.py --url "$URL" --run "$IN/pat_dev_1_100" \
      --out "$OUT/check_logprobs_$MODE.json"
    ;;
  collect)
    "$PY" -m adaptive_restart.collect_pat --split test \
      --problems-file "$IN/shared_baseline_train200_v1/problems.jsonl" --revision "$REV" \
      --engine sglang --sglang-url "$URL" --logprob-mode "$MODE" \
      --wave ${WAVE:-200} --probe-group 100 --output "$OUT/pat_train200" 2>&1 | tee -a "$OUT/collect.log"
    ;;
  grade)
    "$PY" -m adaptive_restart.grade "$OUT/pat_train200" --sc-repo "$SC" 2>&1 | tee -a "$OUT/grade.log"
    ;;
  evaluate)
    for answer in natural short; do
      "$PY" -m adaptive_restart.evaluate --forecaster results/eval_v1_short/forecaster.json \
        --test "$OUT/pat_train200/trajectories.graded.jsonl" --lambdas 0,1e-4 \
        --answer-mode "$answer" --out "$OUT/eval_$answer" 2>&1 | tee -a "$OUT/evaluate.log"
    done
    ;;
  pack)
    git -C "$REPO" rev-parse HEAD > "$OUT/code_commit.txt"
    "$PY" -m pip freeze > "$OUT/pip_freeze_env.txt"
    nvidia-smi > "$OUT/nvidia_smi.txt" 2>&1 || true
    (cd "$OUT" && find . -type f ! -name SHA256SUMS ! -name '*.pid' -print0 | sort -z \
      | xargs -0 sha256sum > SHA256SUMS)
    wc -l "$OUT/SHA256SUMS"
    ;;
  stop)
    PID=$(cat "$OUT/server.pid")
    kill -- "-$PID" 2> /dev/null || kill "$PID"
    echo "stopped our server (process group $PID)"
    ;;
  *)
    echo "unknown step $STEP" >&2
    exit 2
    ;;
esac
