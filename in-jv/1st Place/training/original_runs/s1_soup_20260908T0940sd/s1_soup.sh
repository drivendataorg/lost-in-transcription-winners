#!/bin/bash
# S1 — MODEL SOUP (31_soup): rata-rata bobot beberapa model fold yang sama → eval fold dev. Env: FOLD, MODELS="foldB_<r1>,foldB_<r2>[,...]", BOBOT="0.5 0.5" (opsional).
# Marker: S1_SOUP_DONE/FAIL-<RUNID>. HIPOTESIS (sebelum jalan): soup 1-epoch+3-epoch ≥ model terbaiknya (−0,2..−0,5 poin), Indonesia tidak naik.
# DOKCEK: 31_soup membuka semua safetensors, memverifikasi kunci & finite, menyalin berkas processor dari model pertama; eval_dev resumable per klip (dir baru per RUNID).
# resume/skip-done: hasil soup di /data/train/soup_<RUNID>/final dipakai ulang bila ada.
set -u
RUNID="${RUNID:?RUNID wajib}"; FOLD="${FOLD:-B}"; MODELS="${MODELS:?MODELS wajib}"; BOBOT="${BOBOT:-}"; NAME=s1_soup; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 fold=$FOLD runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/S1_SOUP_FAIL-$RUNID" $REG; aws s3 sync /data/out_s1 "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
if [ -e /dev/disk/by-id/google-data ]; then DEV=/dev/disk/by-id/google-data; else
  ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done; fi
[ -n "$DEV" ] || fail no-data-disk; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
for d in /data/train/*/; do [ -f "$d/final/.complete" ] && rm -rf "$d"/checkpoint-* ; done 2>/dev/null; O=/data/out_s1/$RUNID; rm -rf /data/out_s1; mkdir -p $O
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk /data ${AVAIL}G<25G"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out_s1 "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y python3-dev build-essential python3-venv ffmpeg >/dev/null 2>&1 || fail apt
if [ ! -f /data/venv_train/.ok ]; then   # 7 Sep: volume baru (d1) belum punya venv → bangun (salinan blok t0_varian0.sh)
  python3 -m venv /data/venv_train && /data/venv_train/bin/pip install -q --upgrade pip && \
  /data/venv_train/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  /data/venv_train/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" "datasets" "accelerate" "librosa" "soundfile" "numpy" "huggingface_hub" || fail pip
  touch /data/venv_train/.ok
fi
export PATH=/data/venv_train/bin:$PATH; export HF_HOME=/data/hf; nvidia-smi -L || fail deps-gpu; python -c "import torch, qwen_asr, safetensors; assert torch.cuda.is_available()" || fail deps-cuda
DF=dev_fold$FOLD; [ "$FOLD" = nodev ] && DF=dev_all; [ "$FOLD" = all ] && DF=dev_all; [ -f /data/manifest/$DF.jsonl ] || fail "manifest $DF tidak ada"
IFS=',' read -ra MS <<< "$MODELS"; P=(); for m in "${MS[@]}"; do
  if [ ! -f /data/train/$m/final/.complete ]; then   # 7 Sep: unduh model dari B2 bila belum ada di volume (foldnodev_<RUNID> → t0_varian0/<RUNID>/final_foldnodev)
    R=${m#foldnodev_}; say "unduh model $m dari B2 t0_varian0/$R/final_foldnodev"; mkdir -p /data/train/$m/final
    aws s3 sync "$S3/t0_varian0/$R/final_foldnodev" /data/train/$m/final $REG --only-show-errors && [ -f /data/train/$m/final/model.safetensors ] && touch /data/train/$m/final/.complete || fail "unduh-model-$m"
  fi
  P+=(/data/train/$m/final); done
SOUP=/data/train/soup_$RUNID/final
say SMOKE; python /root/job/latih/31_soup.py --out /data/out_smoke_soup --models "${P[@]}" ${BOBOT:+--bobot $BOBOT} 2>&1 | tail -3 || fail smoke-soup; [ -f /data/out_smoke_soup/.complete ] || fail smoke-soup-complete; rm -rf /data/out_smoke_soup
say FULL; [ -f $SOUP/.complete ] || { python /root/job/latih/31_soup.py --out $SOUP --models "${P[@]}" ${BOBOT:+--bobot $BOBOT} 2>&1 | tail -3 || fail soup; }
[ -f $SOUP/.complete ] || fail soup-complete; cp $SOUP/soup.json $O/
say EVAL; python /root/job/latih/eval_dev.py --ckpt $SOUP --dev_file /data/manifest/$DF.jsonl --tag_dev /root/job/latih/tag_dev.tsv --out $O/eval --langs Indonesian,None 2>&1 | tail -3 || fail eval   # resume per klip
[ -f $O/eval/eval.json ] || fail eval-json
kill $SYNC 2>/dev/null; aws s3 sync /data/out_s1 "$OUTS3/out" $REG --only-show-errors || fail s3-sync; aws s3 sync $SOUP "$OUTS3/final_soup" $REG --only-show-errors
W=$(python -c "import json;d=json.load(open('$O/eval/eval.json'))['hasil'];print(' '.join(f'{k}={v[\"wer\"]}' for k,v in d.items()))")
echo "n=$(grep -c . /data/manifest/$DF.jsonl) fold=$FOLD models=$MODELS bobot=${BOBOT:-rata} wer $W runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/S1_SOUP_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$(grep -c . /data/manifest/$DF.jsonl) $W"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
