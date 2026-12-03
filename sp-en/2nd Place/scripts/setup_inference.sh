#!/usr/bin/env bash
# Install pinned dependencies, resolving shared cuDNN wheel paths deterministically.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_DIR=${ENV_DIR:-.venv-infer}
UV=${UV:-uv}
if [ -e "$ENV_DIR" ]; then echo "environment exists; select a fresh ENV_DIR" >&2; exit 2; fi
"$UV" venv --python 3.12 "$ENV_DIR"
"$UV" pip sync --link-mode copy --python "$ENV_DIR/bin/python" requirements/inference-lock.txt
# Both CUDA generations are needed by locked dependencies, but their cuDNN
# distributions share filenames. Concurrent installation can mix incompatible
# library versions. Restore the reference CUDA12 wheel last, without resolution.
"$UV" pip install --python "$ENV_DIR/bin/python" --no-deps --reinstall nvidia-cudnn-cu12==9.24.0.43
"$ENV_DIR/bin/python" scripts/check_cuda_libraries.py
