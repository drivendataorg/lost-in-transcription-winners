#!/usr/bin/env bash
# Run v2b from the repository root.
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec bash scripts/train_whisper.sh v2b
