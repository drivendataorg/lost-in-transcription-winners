#!/usr/bin/env bash
# Train one Whisper ensemble member with LoRA and convert it to CTranslate2 float16.
#   scripts/train_whisper.sh v2b | s1 | dev10 | turbo
# Output: models/<member>/ (config.json, model.bin, preprocessor_config.json, tokenizer.json, vocabulary.json)
#
# Recipe (configs/recipes.json): 300 steps, batch 4 x accum 8, lr 1e-4, LoRA r=32 alpha=16 on
# q/k/v/out_proj + fc1/fc2, label smoothing 0.1, bilingual prompt on 50% of samples, SpecAugment,
# Miami (minus the 4 hold-out conversations) + competition dev repeated x5 (dev10: x10).
set -euo pipefail
cd "$(dirname "$0")/.."
RECIPE=${1:?usage: train_whisper.sh v2b|s1|dev10|turbo}
case $RECIPE in
  v2b)   BASE=openai/whisper-large-v3;       SEED=0; REPEAT=5;  MEMBER=fw-large-v3-spen-v2b ;;
  s1)    BASE=openai/whisper-large-v3;       SEED=1; REPEAT=5;  MEMBER=fw-large-v3-spen-s1 ;;
  dev10) BASE=openai/whisper-large-v3;       SEED=0; REPEAT=10; MEMBER=fw-large-v3-spen-dev10 ;;
  turbo) BASE=openai/whisper-large-v3-turbo; SEED=0; REPEAT=5;  MEMBER=fw-large-v3-turbo-spen-ft ;;
  *) echo "unknown recipe $RECIPE"; exit 2 ;;
esac
CONVERT_PYTHON=${CONVERT_PYTHON:-.venv-convert/bin/python}
OUT=${RUN_ROOT:-runs/whisper}
if [ -d "$OUT/$RECIPE" ] && [ "${RESUME:-0}" != 1 ]; then
  echo "training run already exists; choose a new RUN_ROOT or explicit RESUME=1" >&2; exit 2
fi
BASE=${WHISPER_BASE:-$BASE}
BASE=$(python scripts/resolve_whisper_base.py "$BASE")
STEPS=${STEPS:-300}
MODEL_OUT=${MODEL_OUT:-models/$MEMBER}
if [ -e "$MODEL_OUT/model.bin" ]; then echo "output model already exists: $MODEL_OUT" >&2; exit 2; fi
RESUME_ARGS=(); if [ "${RESUME:-0}" = 1 ]; then RESUME_ARGS+=(--resume); fi
if [ "${STOP_AFTER_STEP:-0}" != 0 ]; then RESUME_ARGS+=(--stop-after-step "$STOP_AFTER_STEP"); fi
if [ "${NO_EXPORT:-0}" = 1 ]; then RESUME_ARGS+=(--no-export); fi
DTYPE=${DTYPE:-auto}   # bf16 if supported, otherwise fp16 with GradScaler

python src/training/train_whisper_lora.py --run "$RECIPE" --base "$BASE" --heldout none \
  --segments data/processed/miami_segments.csv --seg-dir data/interim/miami16k \
  --folds configs/folds_comp_dev_spen.csv --dev-dir data/raw/enspa_dev \
  --exclude-convos configs/miami_holdout_convos.txt --out-root "$OUT" \
  --steps "$STEPS" --batch "${BATCH:-4}" --accum "${ACCUM:-8}" --lr 1e-4 --rank 32 --alpha 16 --dev-repeat "$REPEAT" \
  --prompt-frac 0.5 --label-smoothing 0.1 --save-every "${SAVE_EVERY:-50}" --workers "${WORKERS:-0}" --cuda-mem-fraction 0 \
  --dtype "$DTYPE" --seed "$SEED" "${RESUME_ARGS[@]}"

if [ "${STOP_AFTER_STEP:-0}" != 0 ] || [ "${NO_EXPORT:-0}" = 1 ]; then
  echo "checkpoint/adapter saved; export deferred"; exit 0
fi

# LoRA -> CTranslate2 fp16. v2b: PEFT merge on a bf16 base; the others: effective-delta merge (dW = B@A*alpha/r)
# on an fp16 base. These are the two procedures that reproduce the submitted files byte for byte from the original adapters.
if [ -e "$OUT/$RECIPE/convert" ]; then echo "conversion output exists" >&2; exit 2; fi
if [ "$RECIPE" = v2b ]; then
  "$CONVERT_PYTHON" src/training/merge_peft_to_ct2.py --base "$BASE" --adapter "$OUT/$RECIPE/lora_final" --dtype bfloat16 \
    --out "$OUT/$RECIPE/convert"
  CT2="$OUT/$RECIPE/convert/ct2"
else
  "$CONVERT_PYTHON" src/training/merge_decode_spen.py --name "$RECIPE" --adapters "$OUT/$RECIPE/lora_final" --base "$BASE" \
    --out-dir "$OUT/$RECIPE/convert" --tmp "$OUT/$RECIPE/tmp" --eval-segments none --dev-fold none --keep
  CT2="$OUT/$RECIPE/convert/$RECIPE/ct2"
fi
mkdir -p "$MODEL_OUT" && cp "$CT2"/* "$MODEL_OUT/"
echo "installed $MODEL_OUT"
