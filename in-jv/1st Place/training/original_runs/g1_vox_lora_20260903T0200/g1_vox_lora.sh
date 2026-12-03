#!/bin/bash
# g1_vox_lora.sh — G1 §9c: LoRA-jv VoxCPM2 + sintesis kalimat campur utk SIDANG TELINGA user.
# DOKCEK (3 Sep 02:00): voxcpm.readthedocs.io/finetuning — manifest jsonl {audio,text[,ref_audio,dataset_id]},
#  dataloader auto-resample ke 16k; LoRA infer via VoxCPM.from_pretrained(lora_weights_path=...);
#  config resmi conf/voxcpm_v2/voxcpm_finetune_lora.yaml (r=32, lr 1e-4, batch 2x8); domain 50-500 klip,
#  bahasa baru = "fine-tune on your own data" (github OpenBMB/VoxCPM).
# Bahan: /data/wav/slr41 (5.822 wav 16k, sudah ada di disk lit-v5-data dari d1) + tts_jateng (S3).
# Keluaran: S3 lomba/v2/g1_vox/$RUNID/ = pasangan wav {base,lora} × 24 kalimat campur + 6 jv murni + marker.
# Env: RUNID wajib; ITERS (default 2000); KLIP_MAX (default 6000).
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=g1_vox_lora; S3=s3://lomba-chimera-arsip-499115/lomba/v2; REG="--region us-east-1"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out
say(){ echo "[$(date +%T)] $*" | tee -a $LOG; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/G1_VOX_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
# --- disk data (pola toleran container/disk, sama dgn d1) ---
if mountpoint -q /data; then echo "/data sudah termuat"; else
  for i in $(seq 1 18); do [ -e /dev/disk/by-id/google-data ] && break; sleep 5; done   # tunggu attach (balapan boot, insiden 00:54)
  [ -e /dev/disk/by-id/google-data ] || fail disk-tak-terpasang
  mkdir -p /data; mount /dev/disk/by-id/google-data /data || fail mount
fi
[ -d /data/wav/slr41 ] || fail slr41-tiada
# bersih-bersih: artefak latih run-1/run-2 SUDAH tersinkron ke S3 (marker DONE terverifikasi) — buang dari disk
rm -rf /data/train /data/out_smoke /data/out/eval_* /data/out/train_fold* /data/g1/ckpt_smoke /data/raw_jtg/w.tar 2>/dev/null
KEEPC=$(ls -d /data/g1/ckpt/step_* 2>/dev/null | sort | tail -1); for d in $(ls -d /data/g1/ckpt/step_* 2>/dev/null); do [ "$d" = "$KEEPC" ] || rm -rf "$d"; done   # simpan hanya ckpt terbaru
say "disk pasca-bersih: $(df -h /data | tail -1)"
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge "${DISK_MIN:-5}" ] || fail=disk fail "disk /data ${AVAIL}G<${DISK_MIN:-5}G"
mkdir -p /data/out/g1
[ "$(cat /data/g1/.runid 2>/dev/null)" = "$RUNID" ] || { rm -rf /data/g1; mkdir -p /data/g1; echo "$RUNID" > /data/g1/.runid; }   # stempel resume hanya sah utk runid sama
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
# --- deps ---
say deps
nvidia-smi -L || fail gpu
export DEBIAN_FRONTEND=noninteractive; command -v ffmpeg >/dev/null || { apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y ffmpeg python3-venv git >/dev/null 2>&1; }
dpkg -s python3-venv >/dev/null 2>&1 || apt-get -qq install -y python3-venv >/dev/null 2>&1 || fail apt-venv
VPY=/data/venv_vox/bin/python
if [ ! -f /data/venv_vox/.ok ]; then
  rm -rf /data/venv_vox; python3 -m venv /data/venv_vox || fail venv
  $VPY -m pip -q install --upgrade pip || fail pip-up
  $VPY -m pip -q install "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch
fi
[ -d /data/VoxCPM ] || git clone --depth 1 https://github.com/OpenBMB/VoxCPM /data/VoxCPM || fail clone
if [ ! -f /data/venv_vox/.ok ]; then
  $VPY -m pip -q install -e /data/VoxCPM || fail pip-vox
  $VPY -m pip -q install "huggingface_hub" soundfile || fail pip-extra
  touch /data/venv_vox/.ok
fi
$VPY - <<'EOF' || fail hf-base
from huggingface_hub import snapshot_download
snapshot_download('openbmb/VoxCPM2', local_dir='/data/models/voxcpm2')
EOF
# --- bahan tts_jateng ---
say bahan
mkdir -p /data/g1 /data/raw_jtg
[ -f /data/raw_jtg/.ok ] || { aws s3 cp $S3/raw/tts_jateng_wav.tar /data/raw_jtg/w.tar $REG --only-show-errors && tar -xf /data/raw_jtg/w.tar -C /data/raw_jtg && aws s3 cp $S3/raw/tts_jateng_train.jsonl /data/raw_jtg/t.jsonl $REG --only-show-errors && touch /data/raw_jtg/.ok; } || fail jtg
# --- susun train.jsonl (slr41 dari manifest d1 + tts_jateng) ---
[ -f /data/g1/.done_susun ] || { $VPY /root/job/g1_susun_manifest.py --keluar /data/g1/train.jsonl --maks "${KLIP_MAX:-6000}" || fail susun; touch /data/g1/.done_susun; }   # resume: lewati bila sudah
N=$(grep -c . /data/g1/train.jsonl); say "manifest latih: $N baris"; [ "$N" -ge 1000 ] || fail manifest-tipis
# --- config LoRA ---
cat > /data/g1/lora.yaml <<YML
pretrained_path: /data/models/voxcpm2
train_manifest: /data/g1/train.jsonl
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
save_path: /data/g1/ckpt
tensorboard: /data/g1/tb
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
python3 - <<'EOF' > /data/g1/smoke.yaml.py || true
EOF
sed 's/num_iters: .*/num_iters: 20/; s/max_steps: .*/max_steps: 20/; s|save_path: .*|save_path: /data/g1/ckpt_smoke|' /data/g1/lora.yaml > /data/g1/lora_smoke.yaml
if [ -f /data/g1/.done_smoke ]; then say "SMOKE dilewati (resume)"; else
cd /data/VoxCPM && $VPY scripts/train_voxcpm_finetune.py --config_path /data/g1/lora_smoke.yaml 2>&1 | tee -a $LOG | tail -5; [ ${PIPESTATUS[0]} -eq 0 ] || fail smoke-train
touch /data/g1/.done_smoke; say "SMOKE lulus"; fi
# --- LATIH penuh ---
say "FULL ${ITERS:-2000} iter"
if [ -f /data/g1/.done_train ]; then say "FULL dilewati (resume)"; else
cd /data/VoxCPM && $VPY scripts/train_voxcpm_finetune.py --config_path /data/g1/lora.yaml 2>&1 | tee -a $LOG | grep -E 'iter|loss|save' | tail -20; [ ${PIPESTATUS[0]} -eq 0 ] || fail train
touch /data/g1/.done_train; fi
CKPT=$(ls -d /data/g1/ckpt/step_* /data/g1/ckpt/*/ 2>/dev/null | grep -v '\.log' | sort | tail -1); CKPT=${CKPT%/}; [ -n "$CKPT" ] || fail ckpt-tiada
say "ckpt: $CKPT"
# --- SINTESIS sidang: 24 campur + 6 jv murni, base vs lora ---
say sintesis
KH=$(md5sum /root/job/g1_kalimat.txt | cut -c1-8)   # stempel terikat isi kalimat: kalimat baru = sintesis ulang otomatis
[ -f "/data/g1/.done_sintesis_$KH" ] || { rm -rf /data/g1/sidang; $VPY /root/job/g1_sintesis.py --base /data/models/voxcpm2 --lora "$CKPT" --kalimat /root/job/g1_kalimat.txt --keluar /data/g1/sidang || fail sintesis; cp -r /data/g1/sidang/. /data/out/g1/ 2>/dev/null; touch "/data/g1/.done_sintesis_$KH"; }
ls /data/g1/sidang/*.wav | wc -l | tee -a $LOG
# --- unggah ---
aws s3 sync /data/g1/sidang "$OUTS3/sidang" $REG --only-show-errors || fail s3-sidang
aws s3 cp /data/g1/train.jsonl "$OUTS3/train.jsonl" $REG --only-show-errors
tar -czf /tmp/lora_ckpt.tgz -C "$(dirname $CKPT)" "$(basename $CKPT)" && aws s3 cp /tmp/lora_ckpt.tgz "$OUTS3/lora_ckpt.tgz" $REG --only-show-errors || fail s3-ckpt
echo "n=$(ls /data/g1/sidang/*.wav | wc -l) iters=${ITERS:-2000} runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt && aws s3 cp /tmp/done.txt "$MARK/G1_VOX_DONE-$RUNID" $REG || fail marker   # DONE n=<hitung wav>
say DONE; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
