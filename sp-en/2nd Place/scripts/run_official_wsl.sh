#!/usr/bin/env bash
# Run the official just recipe from WSL, with GPU and native/Windows Docker paths.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
RUNTIME=${RUNTIME_DIR:-$ROOT/runs/official-runtime}
IMAGE=${RUNTIME_IMAGE_REF:-lostintranscriptionprodacr.azurecr.io/lost-in-transcription-competition:latest}
DATA=${DATA_DIR:-$ROOT/data/test}
DOCKER_BIN=${DOCKER_BIN:-docker}
if ! "$DOCKER_BIN" info >/dev/null 2>&1; then DOCKER_BIN=$(command -v docker.exe); fi
DOCKER_BIN=$(command -v "$DOCKER_BIN")
SUB=${SUBMISSION_DIR:-$RUNTIME/submission}
mkdir -p "$ROOT/runs/docker-cli" "$SUB"
if [ ! -f "$SUB/submission.zip" ]; then echo "submission.zip missing: $SUB" >&2; exit 2; fi
if [ -e "$SUB/submission.csv" ] || [ -e "$SUB/log.txt" ]; then echo "runtime output exists; choose a fresh SUBMISSION_DIR" >&2; exit 2; fi
printf '#!/bin/sh\nexec "%s" "$@"\n' "$DOCKER_BIN" > "$ROOT/runs/docker-cli/docker"
chmod +x "$ROOT/runs/docker-cli/docker"
export PATH="$ROOT/runs/docker-cli:$PATH"
DATA=$(realpath "$DATA"); SUB=$(realpath "$SUB")
if [[ "$DOCKER_BIN" == *.exe ]]; then DATA=$(wslpath -m "$DATA"); SUB=$(wslpath -m "$SUB"); fi
just --justfile "$RUNTIME/justfile" "RUNTIME_IMAGE_REF=$IMAGE" \
 "MOUNT_DATA=--gpus all --mount type=bind,source=$DATA,target=/code_execution/data,readonly" \
 "MOUNT_SUBMISSION=--mount type=bind,source=$SUB,target=/code_execution/submission" run

"$ROOT/.venv-infer/bin/python" "$ROOT/scripts/check_inference_result.py" \
 --log "${SUBMISSION_DIR:-$RUNTIME/submission}/log.txt" --data "${DATA_DIR:-$ROOT/data/test}" \
 --predictions "${SUBMISSION_DIR:-$RUNTIME/submission}/submission.csv" --report "${SUBMISSION_DIR:-$RUNTIME/submission}/validation.json"
