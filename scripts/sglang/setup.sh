#!/usr/bin/env bash
# One-time GPU-node setup for PAT collection through SGLang: a Python env with
# SGLang and the team scorer's dependencies, and the pinned Qwen3-14B weights.
# Idempotent. Needs no credentials (the model is public). GPU node only.
set -euo pipefail
ENV=${AR_ENV:-$HOME/ar_env}
export HF_HOME=${HF_HOME:-$HOME/hf}
PY=${PYTHON:-python3}
REV=40c069824f4251a91eefaf281ebe4c544efd3e18

if [ ! -x "$ENV/bin/python" ]; then
  "$PY" -m venv "$ENV"
  "$ENV/bin/python" -m pip install -q --upgrade pip
  "$ENV/bin/python" -m pip install -q "sglang[all]" numpy "math-verify[antlr4_13_2]==0.9.0"
fi
# SGLang builds some kernels on first use and links them with -L$CUDA_HOME/lib64 -lcudart; the pip
# CUDA wheel has only lib/libcudart.so.13, so add the unversioned name and a lib64 alias.
CU="$("$ENV/bin/python" -c 'import nvidia; print(list(nvidia.__path__)[0])')/cu13"
[ -e "$CU/lib/libcudart.so" ] || ln -s libcudart.so.13 "$CU/lib/libcudart.so"
[ -e "$CU/lib64" ] || ln -s lib "$CU/lib64"
"$ENV/bin/python" - <<PYEOF
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3-14B", revision="$REV"))
PYEOF
"$ENV/bin/python" -m pip freeze > "$ENV/pip_freeze.txt"
"$ENV/bin/python" -c "import sglang, torch; print('sglang', sglang.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
