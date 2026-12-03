#!/bin/bash
# g1_vox_lora.sh — G1 §9c: LoRA-jv VoxCPM2 + sintesis kalimat campur utk SIDANG TELINGA user.
# DOKCEK (3 Sep 02:00): voxcpm.readthedocs.io/finetuning — manifest jsonl {audio,text[,ref_audio,dataset_id]},
#  dataloader auto-resample ke 16k; LoRA infer via VoxCPM.from_pretrained(lora_weights_path=...);
#  config resmi conf/voxcpm_v2/voxcpm_finetune_lora.yaml (r=32, lr 1e-4, batch 2x8); domain 50-500 klip,
#  bahasa baru = "fine-tune on your own data" (github OpenBMB/VoxCPM).
# Bahan: $LIT_DATA/wav/slr41 (5.822 wav 16k, sudah ada di disk lit-v5-data dari d1) + tts_jateng (S3).
# Keluaran: S3 lomba/v2/g1_vox/$RUNID/ = pasangan wav {base,lora} × 24 kalimat campur + 6 jv murni + marker.
# Env: RUNID wajib; ITERS (default 2000); KLIP_MAX (default 6000).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=g1_vox_lora; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date +%T)] $*" | tee -a $LOG; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/G1_VOX_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
# --- disk data ---
[ -d $LIT_DATA/wav/slr41 ] || fail slr41-tiada
# bersih-bersih: artefak latih run-1/run-2 SUDAH tersinkron ke S3 (marker DONE terverifikasi) — buang dari disk
rm -rf "${LIT_DATA:?}"/train "${LIT_DATA:?}"/out_smoke "${LIT_DATA:?}"/out/eval_* "${LIT_DATA:?}"/out/train_fold* "${LIT_DATA:?}"/g1/ckpt_smoke "${LIT_DATA:?}"/raw_jtg/w.tar 2>/dev/null
KEEPC=$(ls -d $LIT_DATA/g1/ckpt/step_* 2>/dev/null | sort | tail -1); for d in $(ls -d $LIT_DATA/g1/ckpt/step_* 2>/dev/null); do [ "$d" = "$KEEPC" ] || rm -rf "${d:?}"; done   # simpan hanya ckpt terbaru
say "disk pasca-bersih: $(df -h $LIT_DATA | tail -1)"
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge "${DISK_MIN:-5}" ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<${DISK_MIN:-5}G"
mkdir -p $LIT_DATA/out/g1
[ "$(cat $LIT_DATA/g1/.runid 2>/dev/null)" = "$RUNID" ] || { rm -rf "${LIT_DATA:?}"/g1; mkdir -p $LIT_DATA/g1; echo "$RUNID" > $LIT_DATA/g1/.runid; }   # stempel resume hanya sah utk runid sama
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
# --- deps ---
say deps
nvidia-smi -L || fail gpu
lit_need ffmpeg git   # system packages are checked, not installed
VPY=$LIT_DATA/venv_vox/bin/python
if [ ! -f $LIT_DATA/venv_vox/.ok ]; then
  rm -rf "${LIT_DATA:?}"/venv_vox; lit_venv $LIT_DATA/venv_vox || fail venv
  $VPY -m pip -q install --upgrade pip || fail pip-up
  $VPY -m pip -q install "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch
fi
[ -d $LIT_DATA/VoxCPM ] || git clone --depth 1 https://github.com/OpenBMB/VoxCPM $LIT_DATA/VoxCPM || fail clone
if [ ! -f $LIT_DATA/venv_vox/.ok ]; then
  $VPY -m pip -q install -e $LIT_DATA/VoxCPM || fail pip-vox
  $VPY -m pip -q install "huggingface_hub" soundfile || fail pip-extra
  touch $LIT_DATA/venv_vox/.ok
fi
$VPY - <<'EOF' || fail hf-base
import os
from huggingface_hub import snapshot_download
snapshot_download('openbmb/VoxCPM2', local_dir=os.environ['LIT_DATA'] + '/models/voxcpm2')
EOF
# --- bahan tts_jateng ---
say bahan
mkdir -p $LIT_DATA/g1 $LIT_DATA/raw_jtg
[ -f $LIT_DATA/raw_jtg/.ok ] || { lit_s3 cp $S3/raw/tts_jateng_wav.tar $LIT_DATA/raw_jtg/w.tar $REG --only-show-errors && tar -xf $LIT_DATA/raw_jtg/w.tar -C $LIT_DATA/raw_jtg && lit_s3 cp $S3/raw/tts_jateng_train.jsonl $LIT_DATA/raw_jtg/t.jsonl $REG --only-show-errors && touch $LIT_DATA/raw_jtg/.ok; } || fail jtg
# --- susun train.jsonl (slr41 dari manifest d1 + tts_jateng) ---
[ -f $LIT_DATA/g1/.done_susun ] || { $VPY $JOB/g1_susun_manifest.py --keluar $LIT_DATA/g1/train.jsonl --maks "${KLIP_MAX:-6000}" || fail susun; touch $LIT_DATA/g1/.done_susun; }   # resume: lewati bila sudah
N=$(grep -c . $LIT_DATA/g1/train.jsonl); say "manifest latih: $N baris"; [ "$N" -ge 1000 ] || fail manifest-tipis
# --- config LoRA ---
cat > $LIT_DATA/g1/lora.yaml <<YML
pretrained_path: $LIT_DATA/models/voxcpm2
train_manifest: $LIT_DATA/g1/train.jsonl
val_manifest: null
sample_rate: 16000
out_sample_rate: 48000
batch_size: 2
grad_accum_steps: 8
num_workers: 8
num_iters: ${ITERS:-2000}
log_interval: 20
valid_interval: 100000
save_interval: 500
learning_rate: 0.0001
weight_decay: 0.01
warmup_steps: 100
max_steps: ${ITERS:-2000}
max_batch_tokens: 8192
max_grad_norm: 1.0
save_path: $LIT_DATA/g1/ckpt
tensorboard: $LIT_DATA/g1/tb
lambdas:
  loss/diff: 1.0
  loss/stop: 1.0
lora:
  enable_lm: true
  enable_dit: true
  enable_proj: false
  r: 32
  alpha: 32
  dropout: 0.0
YML
# --- SMOKE 20 iter dulu (gerbang murah sebelum latih penuh) ---
say SMOKE
python3 - <<'EOF' > $LIT_DATA/g1/smoke.yaml.py || true
EOF
sed "s/num_iters: .*/num_iters: 20/; s/max_steps: .*/max_steps: 20/; s|save_path: .*|save_path: $LIT_DATA/g1/ckpt_smoke|" $LIT_DATA/g1/lora.yaml > $LIT_DATA/g1/lora_smoke.yaml
if [ -f $LIT_DATA/g1/.done_smoke ]; then say "SMOKE dilewati (resume)"; else
cd $LIT_DATA/VoxCPM && $VPY scripts/train_voxcpm_finetune.py --config_path $LIT_DATA/g1/lora_smoke.yaml 2>&1 | tee -a $LOG | tail -5; [ ${PIPESTATUS[0]} -eq 0 ] || fail smoke-train
touch $LIT_DATA/g1/.done_smoke; say "SMOKE lulus"; fi
# --- LATIH penuh ---
say "FULL ${ITERS:-2000} iter"
if [ -f $LIT_DATA/g1/.done_train ]; then say "FULL dilewati (resume)"; else
cd $LIT_DATA/VoxCPM && $VPY scripts/train_voxcpm_finetune.py --config_path $LIT_DATA/g1/lora.yaml 2>&1 | tee -a $LOG | grep -E 'iter|loss|save' | tail -20; [ ${PIPESTATUS[0]} -eq 0 ] || fail train
touch $LIT_DATA/g1/.done_train; fi
CKPT=$(ls -d $LIT_DATA/g1/ckpt/step_* $LIT_DATA/g1/ckpt/*/ 2>/dev/null | grep -v '\.log' | sort | tail -1); CKPT=${CKPT%/}; [ -n "$CKPT" ] || fail ckpt-tiada
say "ckpt: $CKPT"
# --- SINTESIS sidang: 24 campur + 6 jv murni, base vs lora ---
say sintesis
if [ -f $JOB/g1_kalimat.txt ]; then   # listening test only; the sentences are not in this repository
KH=$(md5sum $JOB/g1_kalimat.txt | cut -c1-8)   # stempel terikat isi kalimat: kalimat baru = sintesis ulang otomatis
[ -f "$LIT_DATA/g1/.done_sintesis_$KH" ] || { rm -rf "${LIT_DATA:?}"/g1/sidang; $VPY $JOB/g1_sintesis.py --base $LIT_DATA/models/voxcpm2 --lora "$CKPT" --kalimat $JOB/g1_kalimat.txt --keluar $LIT_DATA/g1/sidang || fail sintesis; cp -r $LIT_DATA/g1/sidang/. $LIT_DATA/out/g1/ 2>/dev/null; touch "$LIT_DATA/g1/.done_sintesis_$KH"; }
ls $LIT_DATA/g1/sidang/*.wav | wc -l | tee -a $LOG
else say "g1_kalimat.txt not found: listening-test synthesis skipped (the LoRA checkpoint is still uploaded)"; fi
# --- unggah ---
[ ! -d $LIT_DATA/g1/sidang ] || lit_s3 sync $LIT_DATA/g1/sidang "$OUTS3/sidang" $REG --only-show-errors || fail s3-sidang
lit_s3 cp $LIT_DATA/g1/train.jsonl "$OUTS3/train.jsonl" $REG --only-show-errors
tar -czf $LIT_DATA/tmp/lora_ckpt.tgz -C "$(dirname $CKPT)" "$(basename $CKPT)" && lit_s3 cp $LIT_DATA/tmp/lora_ckpt.tgz "$OUTS3/lora_ckpt.tgz" $REG --only-show-errors || fail s3-ckpt
echo "n=$(ls $LIT_DATA/g1/sidang/*.wav | wc -l) iters=${ITERS:-2000} runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt && lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/G1_VOX_DONE-$RUNID" $REG || fail marker   # DONE n=<hitung wav>
say DONE; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
