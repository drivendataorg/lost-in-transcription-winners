#!/usr/bin/env bash
# Run one of the Modal apps under src/ with the import path the apps expect.
#
#   scripts/modal_run.sh src/data/prepare_data.py --extra-sources "huasteca_asr:18,zacatlan_asr:14" --nhw-repeat 10
#   scripts/modal_run.sh --detach src/train/train_omniasr_ctc.py::main --recipe-id ... 
#
# Every app does `import pipeline_lib` (src/data) at module level, and a few import
# `train_omniasr_ctc` (src/train) inside their functions; `modal run` resolves those from
# PYTHONPATH before mounting them into the container.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src/data:src/train${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
exec modal run "$@"
