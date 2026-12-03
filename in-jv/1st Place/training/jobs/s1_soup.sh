#!/bin/bash
# S1 — MODEL SOUP (31_soup): rata-rata bobot beberapa model fold yang sama → eval fold dev. Env: FOLD, MODELS="foldB_<r1>,foldB_<r2>[,...]", BOBOT="0.5 0.5" (opsional).
# Marker: S1_SOUP_DONE/FAIL-<RUNID>. HIPOTESIS (sebelum jalan): soup 1-epoch+3-epoch ≥ model terbaiknya (−0,2..−0,5 poin), Indonesia tidak naik.
# DOKCEK: 31_soup membuka semua safetensors, memverifikasi kunci & finite, menyalin berkas processor dari model pertama; eval_dev resumable per klip (dir baru per RUNID).
# resume/skip-done: hasil soup di $LIT_DATA/train/soup_<RUNID>/final dipakai ulang bila ada.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; FOLD="${FOLD:-B}"; MODELS="${MODELS:?MODELS wajib}"; BOBOT="${BOBOT:-}"; NAME=s1_soup; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 fold=$FOLD runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/S1_SOUP_FAIL-$RUNID" $REG; lit_s3 sync $LIT_DATA/out_s1 "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
for d in $LIT_DATA/train/*/; do [ -f "$d/final/.complete" ] && rm -rf "${d:?}"/checkpoint-* ; done 2>/dev/null; O=$LIT_DATA/out_s1/$RUNID; rm -rf "${LIT_DATA:?}"/out_s1; mkdir -p $O
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<25G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out_s1 "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; lit_need gcc g++ make ffmpeg; lit_need_pyh   # system packages are checked, not installed
if [ ! -f $LIT_DATA/venv_train/.ok ]; then   # 7 Sep: volume baru (d1) belum punya venv → bangun (salinan blok t0_varian0.sh)
  lit_venv $LIT_DATA/venv_train && $LIT_DATA/venv_train/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_train/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $LIT_DATA/venv_train/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" "datasets" "accelerate" "librosa" "soundfile" "numpy" "huggingface_hub" || fail pip
  touch $LIT_DATA/venv_train/.ok
fi
export PATH=$LIT_DATA/venv_train/bin:$PATH; export HF_HOME=$LIT_DATA/hf; nvidia-smi -L || fail deps-gpu; python -c "import torch, qwen_asr, safetensors; assert torch.cuda.is_available()" || fail deps-cuda
DF=dev_fold$FOLD; [ "$FOLD" = nodev ] && DF=dev_all; [ "$FOLD" = all ] && DF=dev_all; [ -f $LIT_DATA/manifest/$DF.jsonl ] || fail "manifest $DF tidak ada"
IFS=',' read -ra MS <<< "$MODELS"; P=(); for m in "${MS[@]}"; do
  if [ ! -f $LIT_DATA/train/$m/final/.complete ]; then   # 7 Sep: unduh model dari B2 bila belum ada di volume (foldnodev_<RUNID> → t0_varian0/<RUNID>/final_foldnodev)
    R=${m#foldnodev_}; say "unduh model $m dari B2 t0_varian0/$R/final_foldnodev"; mkdir -p $LIT_DATA/train/$m/final
    lit_s3 sync "$S3/t0_varian0/$R/final_foldnodev" $LIT_DATA/train/$m/final $REG --only-show-errors && [ -f $LIT_DATA/train/$m/final/model.safetensors ] && touch $LIT_DATA/train/$m/final/.complete || fail "unduh-model-$m"
  fi
  P+=($LIT_DATA/train/$m/final); done
SOUP=$LIT_DATA/train/soup_$RUNID/final
say SMOKE; python $JOB/latih/31_soup.py --out $LIT_DATA/out_smoke_soup --models "${P[@]}" ${BOBOT:+--bobot $BOBOT} 2>&1 | tail -3 || fail smoke-soup; [ -f $LIT_DATA/out_smoke_soup/.complete ] || fail smoke-soup-complete; rm -rf "${LIT_DATA:?}"/out_smoke_soup
say FULL; [ -f $SOUP/.complete ] || { python $JOB/latih/31_soup.py --out $SOUP --models "${P[@]}" ${BOBOT:+--bobot $BOBOT} 2>&1 | tail -3 || fail soup; }
[ -f $SOUP/.complete ] || fail soup-complete; cp $SOUP/soup.json $O/
say EVAL; python $JOB/latih/eval_dev.py --ckpt $SOUP --dev_file $LIT_DATA/manifest/$DF.jsonl --tag_dev $JOB/latih/tag_dev.tsv --out $O/eval --langs Indonesian,None 2>&1 | tail -3 || fail eval   # resume per klip
[ -f $O/eval/eval.json ] || fail eval-json
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out_s1 "$OUTS3/out" $REG --only-show-errors || fail s3-sync; lit_s3 sync $SOUP "$OUTS3/final_soup" $REG --only-show-errors
W=$(python -c "import json;d=json.load(open('$O/eval/eval.json'))['hasil'];print(' '.join(f'{k}={v[\"wer\"]}' for k,v in d.items()))")
echo "n=$(grep -c . $LIT_DATA/manifest/$DF.jsonl) fold=$FOLD models=$MODELS bobot=${BOBOT:-rata} wer $W runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/S1_SOUP_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$(grep -c . $LIT_DATA/manifest/$DF.jsonl) $W"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
