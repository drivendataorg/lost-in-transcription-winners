#!/bin/bash
# P6 — PABRIK SUARA run-5 (sintetis3) di GPU Verda, satu SHARD per instance (volume /data sendiri). Marker: P6_SUARA_DONE/FAIL-<RUNID>.
# Env: P5RUN (RUNID p5_teks sumber kandidat, wajib), SHARD (0..NSHARD-1, default 0), NSHARD (default 1), PERSONA_N (default 4), LIMIT (uji).
# DOKCEK (5 Sep 2026): resep = /tmp/kerja_suara.sh run sintetis2 (terbukti 1.662 klip): torch 2.11.0+cu128 (Blackwell OK),
#  VoxCPM dari git OpenBMB/VoxCPM (pip -e), model openbmb/VoxCPM2 via huggingface_hub snapshot_download, LoRA g1 step_0002000
#  = B2 lomba/v2/g1_vox_lora/20260903T0200/lora_ckpt.tgz (199 MB; berisi dir step_0002000). ffmpeg libopus utk aug.
#  Kandidat teks = B2 lomba/v2/p5_teks/$P5RUN/out/kandidat_run5.jsonl. Keluaran: raw/sintetis3_s$SHARD.tar + manifest.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=p6_suara; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out
KANDIDAT="${KANDIDAT:-raw/kandidat_run5_all.jsonl}"; P5RUN="${P5RUN:-gabungan}"; SHARD="${SHARD:-0}"; NSHARD="${NSHARD:-1}"; PERSONA_N="${PERSONA_N:-4}"; LIMIT="${LIMIT:-0}"   # KANDIDAT = kunci B2 relatif lomba/v2/ (hasil gabung_kandidat.py lintas shard)
TEMPO="${TEMPO:-1.0}"; NAMA="${NAMA:-sintetis3}"   # 6 Sep v6: TEMPO pengali tempo (1.15 utk U0-A), NAMA paket keluaran (sintetis4) → raw/${NAMA}_s<SHARD>_{wav.tar,manifest.jsonl}
LORA="${LORA:-/data/models/step_0002000}"; PERSONA_SET="${PERSONA_SET:-}"   # PERSONA_SET=0,1,2,3 → hanya persona itu (vonis telinga 6 Sep 23:00)   # 6 Sep S3: LORA=none → VoxCPM2 dasar tanpa LoRA-jv (utk Indonesia percakapan bila S2 memilihnya)
NPROC="${NPROC:-1}"   # 6 Sep (usul user): NPROC proses p6_suara.py berbagi SATU GPU (--sub j --nsub NPROC); laju per proses tampak di DENYUT "subj/N"; NPROC=1 = perilaku lama
suara(){ # $1=dir keluar, sisa = argumen tambahan; jalankan NPROC proses paralel, gagal bila satu pun rc≠0
  local out="$1"; shift; local pids=(); local j
  for j in $(seq 0 $((NPROC-1))); do /data/venv/bin/python /root/job/p6_suara.py --base /data/models/voxcpm2 --lora "$LORA" --teks /data/kandidat_run5.jsonl --keluar "$out" --shard "$SHARD" --nshard "$NSHARD" --persona-n "$PERSONA_N" --tempo "$TEMPO" --nama "$NAMA" --sub "$j" --nsub "$NPROC" --persona-set "$PERSONA_SET" "$@" & pids+=($!); done
  local rc=0; for j in "${pids[@]}"; do wait "$j" || rc=1; done; return $rc; }
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/P6_SUARA_FAIL-$RUNID" $REG; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors --exclude "wav/*"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
# --- disk data (pola d1_prep) ---
if mountpoint -q /data || { [ -d /data ] && touch /data/.tulis_ok 2>/dev/null; }; then DEV=""; echo "/data sudah termuat — lewati mount"; else
  ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done; fi
[ -n "$DEV" ] || [ -f /data/.tulis_ok ] || fail no-data-disk
[ -z "$DEV" ] || blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; [ -f /data/.tulis_ok ] || mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p /data/out /data/models
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 20 ] || fail=disk fail "disk /data ${AVAIL}G<20G"
say "disk $DEV di /data, sisa ${AVAIL}G; P5RUN=$P5RUN SHARD=$SHARD/$NSHARD PERSONA_N=$PERSONA_N LIMIT=$LIMIT"
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors --exclude "wav/*" --exclude "smoke/*"; sleep 120; done ) &   # 6 Sep aturan user: volume selalu dipantau
SYNC=$!
# --- deps (venv di volume: resume) ---
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y python3-dev build-essential python3-venv git ffmpeg >/dev/null 2>&1 || fail apt
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libopus || fail deps-libopus
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail no-gpu
if [ ! -f /data/venv/.ok ]; then
  python3 -m venv /data/venv && /data/venv/bin/pip -q install --upgrade pip && /data/venv/bin/pip -q install "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch
  rm -rf /data/VoxCPM; git clone -q --depth 1 https://github.com/OpenBMB/VoxCPM /data/VoxCPM && /data/venv/bin/pip -q install -e /data/VoxCPM && /data/venv/bin/pip -q install huggingface_hub soundfile || fail pip-voxcpm
  touch /data/venv/.ok
fi
/data/venv/bin/python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))" || fail torch-cuda
[ -f /data/models/voxcpm2/config.json ] || /data/venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/VoxCPM2', local_dir='/data/models/voxcpm2')" || fail unduh-voxcpm2
[ -f /data/models/voxcpm2/config.json ] || fail model-tak-utuh
if [ ! -d /data/models/step_0002000 ]; then aws s3 cp "$S3/g1_vox_lora/20260903T0200/lora_ckpt.tgz" /data/models/lora_ckpt.tgz $REG --only-show-errors || fail unduh-lora; tar xzf /data/models/lora_ckpt.tgz -C /data/models || fail untar-lora; fi
[ -d /data/models/step_0002000 ] || fail lora-tak-utuh
aws s3 cp "$S3/$KANDIDAT" /data/kandidat_run5.jsonl $REG --only-show-errors || fail unduh-kandidat
NT=$(grep -c . /data/kandidat_run5.jsonl); [ "$NT" -ge 100 ] || fail "kandidat-tipis n=$NT"; say "kandidat $NT teks"
# --- SMOKE: 2 teks × PERSONA_N ---
rm -rf /data/out/smoke; say "SMOKE (NPROC=$NPROC)"
suara /data/out/smoke --limit $((2*NPROC)) || fail smoke-rc   # 2 teks per proses → semua proses paralel ikut diuji (komponen nyata)
NS=$(ls /data/out/smoke/wav/*.wav 2>/dev/null | wc -l); [ "$NS" -ge $((2*NPROC*PERSONA_N)) ] || fail "smoke-hitung $NS"
/data/venv/bin/python -c "
import wave,glob
for f in glob.glob('/data/out/smoke/wav/*.wav'):
    w=wave.open(f); d=w.getnframes()/w.getframerate(); assert w.getframerate()==16000 and w.getnchannels()==1 and 1.0<=d<=40, (f,d)
print('smoke wav 16k mono, durasi wajar')" || fail smoke-wav
say "SMOKE lolos ($NS klip)"
# --- KERJA PENUH (resume: klip ada dilewati) ---
say "FULL shard $SHARD/$NSHARD NPROC=$NPROC"
suara /data/out/hasil ${LIMIT:+--limit $LIMIT} || fail full-rc
N=$(ls /data/out/hasil/wav/*.wav | wc -l); NM=$(cat /data/out/hasil/manifest*.jsonl | grep -c .)
[ "$N" -ge 50 ] || fail "hasil-tipis n=$N"
# manifest bisa berisi baris lama dari resume ganda → dedupe per id sebelum diunggah; NPROC>1 → gabung manifest_sub*.jsonl (+manifest.jsonl bila ada dari run NPROC=1)
/data/venv/bin/python -c "
import json, glob; seen=set(); out=[]
for f in sorted(glob.glob('/data/out/hasil/manifest*.jsonl')):
    for l in open(f):
        if not l.strip(): continue
        r=json.loads(l)
        if r['id'] in seen: continue
        seen.add(r['id']); out.append(l)
open('/data/out/manifest_${NAMA}_s$SHARD.jsonl','w').writelines(out); print('manifest unik', len(out))"
tar -cf /data/out/${NAMA}_s$SHARD.tar -C /data/out/hasil/wav . || fail tar
aws s3 cp /data/out/${NAMA}_s$SHARD.tar "$S3/raw/${NAMA}_s${SHARD}_wav.tar" $REG --only-show-errors || fail s3-tar
aws s3 cp /data/out/manifest_${NAMA}_s$SHARD.jsonl "$S3/raw/${NAMA}_s${SHARD}_manifest.jsonl" $REG --only-show-errors || fail s3-manifest
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors --exclude "hasil/wav/*" --exclude "smoke/*" --exclude "*.tar" || fail s3-sync
echo "n=$N manifest=$NM shard=$SHARD/$NSHARD runid=$RUNID p5run=$P5RUN $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/P6_SUARA_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
