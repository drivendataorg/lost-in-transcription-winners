#!/bin/bash
# UJI-ROVER — mengukur NILAI QWEN atas tiap hipotesis (teacher-forcing) untuk menguji dugaan ROVER:
# kalimat RAKITAN tak punya nilai Qwen, dan itu sebab pemilih jenuh (0,168 di plafon yang sama 3x).
# Env: RUNID (wajib). Marker UJI_ROVER_DONE/FAIL-<RUNID>. Perkiraan 15 menit RTXPRO. Hasil: JSONL logprob/token.
# DOKCEK (13 Sep 2026): pola masuk model disalin dari v2/jobs/latih/30_sft_qwen.py — patch_outer_forward
# (model.thinker.forward), processor(text=..., audio=...) dengan PADDING KIRI, label target diambil lewat
# POSISI token non-pad (bukan labels[:, :plen]). Dibaca dari kode asli, bukan dari ringkasan.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:-ujiRover1}"; LIMIT="${LIMIT:-0}"
NAME=uji_rover_qwen; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out/uji_rover   # di bawah $LIT_DATA/out supaya pola sync standar ikut terpakai
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/UJI_ROVER_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }

mkdir -p $OUT; AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 15 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<15G"
say "disk sisa ${AVAIL}G"; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; [ -f $LIT_DATA/venv_train/.ok ] || fail venv-train-tidak-ada
export PATH=$LIT_DATA/venv_train/bin:$PATH; export HF_HOME=$LIT_DATA/hf
python -c "import torch, librosa, soundfile; from qwen_asr import Qwen3ASRModel; assert torch.cuda.is_available()" || fail deps-cuda
say "unduh bahan dari B2"
lit_s3 cp $S3/uji_pemilih/rakitan_dev.jsonl $OUT/rakitan_dev.jsonl $REG --only-show-errors || fail unduh-dump
lit_s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev
[ -f $LIT_DATA/models/base/config.json ] || fail model-base-tidak-ada
NR=$(grep -c . $OUT/rakitan_dev.jsonl); [ "$NR" -ge 300 ] || fail "dump kurang ($NR baris)"
say "SMOKE 3 klip (resume: klip yang sudah dinilai akan dilewati saat FULL)"
python $JOB/latih/uji_teachforce.py --dump $OUT/rakitan_dev.jsonl --dev $OUT/dev_all.jsonl --model $LIT_DATA/models/base --out $OUT/smoke.jsonl --limit 3 >> $LOG 2>&1 || fail smoke
NB=$(grep -c . $OUT/smoke.jsonl); [ "$NB" -ge 3 ] || fail "smoke hanya $NB baris"
python -c "
import json
r=[json.loads(l) for l in open('$OUT/smoke.jsonl')]
assert all(x.get('rakitan_n',0)>0 for x in r), 'smoke: token rakitan nol'
print('smoke OK', [(round(x['cand0_lp'],1), round(x['rakitan_lp'],1)) for x in r])
" >> $LOG 2>&1 || fail smoke-nilai
say FULL
python $JOB/latih/uji_teachforce.py --dump $OUT/rakitan_dev.jsonl --dev $OUT/dev_all.jsonl --model $LIT_DATA/models/base --out $OUT/teachforce.jsonl --limit "$LIMIT" >> $LOG 2>&1 || fail full
N=$(grep -c . $OUT/teachforce.jsonl); [ "$N" -ge 300 ] || fail "hasil hanya $N baris"
kill $SYNC 2>/dev/null
lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$N runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/UJI_ROVER_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
