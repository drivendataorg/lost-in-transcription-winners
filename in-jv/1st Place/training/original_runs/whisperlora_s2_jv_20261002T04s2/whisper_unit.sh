#!/bin/bash
# WHISPER-UNIT (29 Sep 2026; tuas W, pra-registrasi RENCANA-V2 21:4x) — dump Whisper HF PER UNIT ≤28 dtk (kemas/140_whisper_unit.py) pada 372 klip dev utk evaluator 128.
# Model: W7b Whisper-large-v3-turbo FT (lomba/v2/w7b_whisper_ft/20260912T2150w7b/final; 11–12 Sep, data fondasi-D, lr 1e-5, 3 epoch). Blok disk/marker/dev = w1_skor.sh.
# Env: RUNID [MODEL_S3=…/final] [NAMA=w7b] [LANG_WH=id]. Marker WHISPER_UNIT_DONE/FAIL-<RUNID> (DONE bawa n= unit). Checkpoint per batch di 140 (parts+fsync; resume).
# DOKCEK (29 Sep): 67_whisper_ft.py eval (WhisperProcessor language/task, generate num_beams=1, forced_decoder_ids None); lib_segmen.segmen(y,16000,maks=28) = pemotong paket;
#   flash-attn 2.8.3 wheel prebuilt cu128 torch2.11 cp312 (mjun0812 v0.9.4; aturan user FA2).
RUNID="${RUNID:?RUNID wajib}"; NAME=whisper_unit; S3=s3://lomba-arsip-khafid-2026/lomba/v2; S3N=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out/whisper_unit_$RUNID
MODEL_S3="${MODEL_S3:-$S3/w7b_whisper_ft/20260912T2150w7b/final}"; NAMA="${NAMA:-w7b}"; LANG_WH="${LANG_WH:-id}"
FA2=https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/WHISPER_UNIT_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; [ -d /data/out ] && aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
source /root/job/lib_job.sh
lj_mount
mkdir -p $OUT /data/out /data/models
aws s3 ls "$MARK/WHISPER_UNIT_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
lj_disk_gate 25 "venv 10 + model 3,3 + dev 0,1 + cache"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
lj_deps_dasar || fail deps-dasar
nvidia-smi -L || fail deps-gpu
if [ ! -f /data/venv_wh/.ok ]; then
  rm -rf /data/venv_wh; python3 -m venv /data/venv_wh && /data/venv_wh/bin/pip install -q --upgrade pip || fail venv
  /data/venv_wh/bin/pip install -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch
  lj_pip /data/venv_wh "transformers==4.57.6" "accelerate>=0.26.0" librosa soundfile numpy
  lj_pip_whl /data/venv_wh "$FA2" einops
  touch /data/venv_wh/.ok
fi
export PATH=/data/venv_wh/bin:$PATH; export HF_HOME=/data/hf; export PYTHONUNBUFFERED=1
python -c "import torch, transformers, flash_attn; assert torch.cuda.is_available(); print('deps ok', torch.__version__, transformers.__version__, 'fa2', flash_attn.__version__)" || fail deps-cuda
if [ ! -f /data/models/$NAMA/.ok ]; then aws s3 sync "$MODEL_S3" /data/models/$NAMA $REG --only-show-errors --exclude ".complete" || fail s3-model; [ -f /data/models/$NAMA/config.json ] || fail model-config; touch /data/models/$NAMA/.ok; fi
if [ ! -d /data/dev/indonesian_dev/clips ]; then
  aws s3 cp "$S3N/devset.tar.gz" /data/devset.tar.gz $REG --only-show-errors || fail s3-devset
  mkdir -p /data/dev && tar -xzf /data/devset.tar.gz -C /data/dev || fail untar-devset; rm -f /data/devset.tar.gz
fi
[ "$(ls /data/dev/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
J=/root/job/kemas
say "SMOKE 3 klip"; python $J/140_whisper_unit.py --clips /data/dev/indonesian_dev/clips --ids $J/ids_dev_all.txt --model /data/models/$NAMA --out $OUT/smoke --lib $J --nama $NAMA --lang $LANG_WH --limit 3 > $OUT/smoke.log 2>&1 || { tail -5 $OUT/smoke.log; fail smoke; }
[ "$(grep -c . $OUT/smoke/$NAMA.jsonl)" = 3 ] || fail smoke-baris
python -c "import json; R=[json.loads(l) for l in open('$OUT/smoke/$NAMA.jsonl')]; assert all(r['u'] and any(u.strip() for u in r['u']) for r in R), R; print('smoke isi OK:', R[0]['u'][0][:80])" >> $LOG 2>&1 || fail smoke-isi
grep -q "flash_attn 2" $OUT/smoke.log || fail smoke-tanpa-fa2
say "FULL 372 klip"; python $J/140_whisper_unit.py --clips /data/dev/indonesian_dev/clips --ids $J/ids_dev_all.txt --model /data/models/$NAMA --out $OUT --lib $J --nama $NAMA --lang $LANG_WH >> $LOG 2>&1 || fail full
f=$OUT/$NAMA.jsonl; [ "$(grep -c . $f)" = 372 ] || fail baris
NU=$(python -c "import json;print(sum(len(json.loads(l)['u']) for l in open('$f')))"); [ "$NU" = 408 ] || fail "unit-$NU-bukan-408"
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
L=$(sha256sum $f | cut -d' ' -f1); R=$(aws s3 cp "$OUTS3/out/whisper_unit_$RUNID/$NAMA.jsonl" - $REG | sha256sum | cut -d' ' -f1); [ "$L" = "$R" ] || fail sha
echo "DONE n=$NU klip=372 nama=$NAMA sha=ok runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/WHISPER_UNIT_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NU"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
