#!/bin/bash
# UJI-ROVER — mengukur NILAI QWEN atas tiap hipotesis (teacher-forcing) untuk menguji dugaan ROVER:
# kalimat RAKITAN tak punya nilai Qwen, dan itu sebab pemilih jenuh (0,168 di plafon yang sama 3x).
# Env: RUNID (wajib). Marker UJI_ROVER_DONE/FAIL-<RUNID>. Perkiraan 15 menit RTXPRO. Hasil: JSONL logprob/token.
# DOKCEK (13 Sep 2026): pola masuk model disalin dari v2/jobs/latih/30_sft_qwen.py — patch_outer_forward
# (model.thinker.forward), processor(text=..., audio=...) dengan PADDING KIRI, label target diambil lewat
# POSISI token non-pad (bukan labels[:, :plen]). Dibaca dari kode asli, bukan dari ringkasan.
set -u
RUNID="${RUNID:-ujiRover1}"; LIMIT="${LIMIT:-0}"
NAME=uji_rover_qwen; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out/uji_rover   # di bawah /data/out supaya pola sync standar ikut terpakai
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/UJI_ROVER_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
if [ -e /dev/disk/by-id/google-data ]; then DEV=/dev/disk/by-id/google-data; else
  ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done; fi
[ -n "$DEV" ] || fail no-data-disk; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT; AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 15 ] || fail=disk fail "disk /data ${AVAIL}G<15G"
say "disk sisa ${AVAIL}G"; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
say deps; [ -f /data/venv_train/.ok ] || fail venv-train-tidak-ada
export PATH=/data/venv_train/bin:$PATH; export HF_HOME=/data/hf
python -c "import torch, librosa, soundfile; from qwen_asr import Qwen3ASRModel; assert torch.cuda.is_available()" || fail deps-cuda
say "unduh bahan dari B2"
aws s3 cp $S3/uji_pemilih/rakitan_dev.jsonl $OUT/rakitan_dev.jsonl $REG --only-show-errors || fail unduh-dump
aws s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev
[ -f /data/models/base/config.json ] || fail model-base-tidak-ada
NR=$(grep -c . $OUT/rakitan_dev.jsonl); [ "$NR" -ge 300 ] || fail "dump kurang ($NR baris)"
say "SMOKE 3 klip (resume: klip yang sudah dinilai akan dilewati saat FULL)"
python /root/job/latih/uji_teachforce.py --dump $OUT/rakitan_dev.jsonl --dev $OUT/dev_all.jsonl --model /data/models/base --out $OUT/smoke.jsonl --limit 3 >> $LOG 2>&1 || fail smoke
NB=$(grep -c . $OUT/smoke.jsonl); [ "$NB" -ge 3 ] || fail "smoke hanya $NB baris"
python -c "
import json
r=[json.loads(l) for l in open('$OUT/smoke.jsonl')]
assert all(x.get('rakitan_n',0)>0 for x in r), 'smoke: token rakitan nol'
print('smoke OK', [(round(x['cand0_lp'],1), round(x['rakitan_lp'],1)) for x in r])
" >> $LOG 2>&1 || fail smoke-nilai
say FULL
python /root/job/latih/uji_teachforce.py --dump $OUT/rakitan_dev.jsonl --dev $OUT/dev_all.jsonl --model /data/models/base --out $OUT/teachforce.jsonl --limit "$LIMIT" >> $LOG 2>&1 || fail full
N=$(grep -c . $OUT/teachforce.jsonl); [ "$N" -ge 300 ] || fail "hasil hanya $N baris"
kill $SYNC 2>/dev/null
aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$N runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/UJI_ROVER_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
