#!/usr/bin/env bash
# Train the omniASR CTC 1B v2 member (full fine-tune) and store it as fp16: models/omni-ctc-1b-spen-oall/
# Recipe: configs/omni_en_ctc.json (fp16 + 8-bit AdamW, gradient checkpointing, lr 5e-5 / head 1e-3,
# warmup 200, 1,600 steps, seed 42, Miami x1 + dev x5, validation = Miami hold-out). The submitted model is `last/`.
set -euo pipefail
cd "$(dirname "$0")/.."
W=${RUN_ROOT:-runs/omni}; mkdir -p "$W"
BASE=${OMNI_BASE:-$W/base}
MODEL_OUT=${MODEL_OUT:-models/omni-ctc-1b-spen-oall}
MANIFESTS=${MANIFESTS_DIR:-data/processed/manifests}
if [ -e "$MODEL_OUT/model.safetensors" ]; then echo "output model already exists: $MODEL_OUT" >&2; exit 2; fi
AUD=$(pwd)/data/interim

# 1. base model: Meta omniASR-CTC-1B-v2 (fairseq2) -> Hugging Face Wav2Vec2ForCTC
if [ ! -f "$BASE/model.safetensors" ]; then
  curl -sSfL -o "$W/ctc1b.pt"  https://dl.fbaipublicfiles.com/mms/omniASR-CTC-1B-v2.pt
  curl -sSfL -o "$W/tok.model" https://dl.fbaipublicfiles.com/mms/omniASR_tokenizer_written_v2.model
  python src/training/convert_omniasr_to_hf.py --checkpoint "$W/ctc1b.pt" --arch 1b_v2 --tokenizer "$W/tok.model" --out "$BASE"
  rm -f "$W/ctc1b.pt"
fi

# 2. manifests with real audio paths
mkdir -p "$W/manifests"
for m in miami_train holdout comp_dev_spen; do
  sed "s#AUDIO/#$AUD/#" "$MANIFESTS/$m.csv" > "$W/manifests/$m.csv"
done

# 3. train (resumes from $W/run/last if present)
python src/training/train_ctc.py --config configs/omni_en_ctc.json --folds-csv configs/folds_comp_dev_spen.csv \
  --output-dir "$W/run" --set "base_model=\"$BASE\"" --set save_best=false --set "max_steps=${STEPS:-1600}" \
  --set "max_batch_seconds=${MAX_BATCH_SECONDS:-100}" --set "max_batch_items=${MAX_BATCH_ITEMS:-32}" \
  --set "grad_accum=${ACCUM:-2}" --set "num_workers=${WORKERS:-2}" --set "log_every=${LOG_EVERY:-25}" \
  --set "train_manifests=[{\"path\": \"$W/manifests/miami_train.csv\", \"weight\": 1}, {\"path\": \"$W/manifests/comp_dev_spen.csv\", \"weight\": 5}]" \
  --set "val_manifest=\"$W/manifests/holdout.csv\""

# 4. fp16 copy for the submission
python src/training/omni_to_fp16.py --src "$W/run/last" --out "$MODEL_OUT"
echo "installed $MODEL_OUT"
