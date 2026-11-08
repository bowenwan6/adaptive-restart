#!/bin/bash
# Node setup for the adaptive-restart runs. Usage: bash ~/ar/setup.sh vllm|model|scvenv
set -eo pipefail
export CUDA_VISIBLE_DEVICES=0          # the one assigned GPU (radix-gpu-env may inject the physical index)
export HF_HOME=~/hf
source ~/miniforge3/etc/profile.d/conda.sh
mkdir -p ~/ar/logs
case "$1" in
  vllm)
    conda create -y -q -p ~/ar/env python=3.12
    conda activate ~/ar/env
    python -m pip install -q --upgrade pip
    python -m pip install vllm numpy
    python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"
    touch ~/ar/.vllm_done ;;
  model)
    conda activate hvcg
    python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3-14B", revision="40c069824f4251a91eefaf281ebe4c544efd3e18"))
PY
    touch ~/ar/.model_done ;;
  scvenv)
    conda activate hvcg
    python -m venv --system-site-packages ~/ar/scvenv
    ~/ar/scvenv/bin/python -m pip install -q "math-verify[antlr4_13_2]==0.9.0" "transformers==5.20.2"
    ~/ar/scvenv/bin/python -c "import torch, transformers, accelerate, datasets, math_verify; from importlib.metadata import version; print('torch', torch.__version__, 'transformers', transformers.__version__, 'accelerate', accelerate.__version__, 'datasets', datasets.__version__, 'math-verify', version('math-verify'), 'cuda', torch.cuda.is_available())"
    touch ~/ar/.scvenv_done ;;
esac
echo "DONE $1 $(date -u +%H:%M:%S)"
