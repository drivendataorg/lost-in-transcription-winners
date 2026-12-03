#!/bin/bash
# P6 — PABRIK SUARA run-5 (sintetis3) di GPU, satu SHARD per instance (volume $LIT_DATA sendiri). Marker: P6_SUARA_DONE/FAIL-<RUNID>.
# Env: P5RUN (RUNID p5_teks sumber kandidat, wajib), SHARD (0..NSHARD-1, default 0), NSHARD (default 1), PERSONA_N (default 4), LIMIT (uji).
# DOKCEK (5 Sep 2026): resep = /tmp/kerja_suara.sh run sintetis2 (terbukti 1.662 klip): torch 2.11.0+cu128 (Blackwell OK),
#  VoxCPM dari git OpenBMB/VoxCPM (pip -e), model openbmb/VoxCPM2 via huggingface_hub snapshot_download, LoRA g1 step_0002000
#  = B2 lomba/v2/g1_vox_lora/20260903T0200/lora_ckpt.tgz (199 MB; berisi dir step_0002000). ffmpeg libopus utk aug.
#  Kandidat teks = B2 lomba/v2/p5_teks/$P5RUN/out/kandidat_run5.jsonl. Keluaran: raw/sintetis3_s$SHARD.tar + manifest.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=p6_suara; S3=$LIT_STORE/lomba/v2; REG=""; G1RUN="${G1RUN:-20260903T0200}"   # RUNID of the g1_vox_lora run whose LoRA is used
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
KANDIDAT="${KANDIDAT:-raw/kandidat_run5_all.jsonl}"; P5RUN="${P5RUN:-gabungan}"; SHARD="${SHARD:-0}"; NSHARD="${NSHARD:-1}"; PERSONA_N="${PERSONA_N:-4}"; LIMIT="${LIMIT:-0}"   # KANDIDAT = kunci B2 relatif lomba/v2/ (hasil gabung_kandidat.py lintas shard)
TEMPO="${TEMPO:-1.0}"; NAMA="${NAMA:-sintetis3}"   # 6 Sep v6: TEMPO pengali tempo (1.15 utk U0-A), NAMA paket keluaran (sintetis4) → raw/${NAMA}_s<SHARD>_{wav.tar,manifest.jsonl}
LORA="${LORA:-$LIT_DATA/models/step_0002000}"; PERSONA_SET="${PERSONA_SET:-}"   # PERSONA_SET=0,1,2,3 → hanya persona itu (vonis telinga 6 Sep 23:00)   # 6 Sep S3: LORA=none → VoxCPM2 dasar tanpa LoRA-jv (utk Indonesia percakapan bila S2 memilihnya)
NPROC="${NPROC:-1}"   # 6 Sep (usul user): NPROC proses p6_suara.py berbagi SATU GPU (--sub j --nsub NPROC); laju per proses tampak di DENYUT "subj/N"; NPROC=1 = perilaku lama
suara(){ # $1=dir keluar, sisa = argumen tambahan; jalankan NPROC proses paralel, gagal bila satu pun rc≠0
  local out="$1"; shift; local pids=(); local j
  for j in $(seq 0 $((NPROC-1))); do $LIT_DATA/venv/bin/python $JOB/p6_suara.py --base $LIT_DATA/models/voxcpm2 --lora "$LORA" --teks $LIT_DATA/kandidat_run5.jsonl --keluar "$out" --shard "$SHARD" --nshard "$NSHARD" --persona-n "$PERSONA_N" --tempo "$TEMPO" --nama "$NAMA" --sub "$j" --nsub "$NPROC" --persona-set "$PERSONA_SET" "$@" & pids+=($!); done
  local rc=0; for j in "${pids[@]}"; do wait "$j" || rc=1; done; return $rc; }
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/P6_SUARA_FAIL-$RUNID" $REG; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors --exclude "wav/*"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
# --- disk data ---
mkdir -p $LIT_DATA/out $LIT_DATA/models
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 20 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<20G"
say "disk $LIT_DATA, sisa ${AVAIL}G; P5RUN=$P5RUN SHARD=$SHARD/$NSHARD PERSONA_N=$PERSONA_N LIMIT=$LIMIT"
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors --exclude "wav/*" --exclude "smoke/*"; sleep 120; done ) &   # 6 Sep aturan user: volume selalu dipantau
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
# --- deps (venv di volume: resume) ---
say deps; lit_need gcc g++ make git ffmpeg; lit_need_pyh   # system packages are checked, not installed
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libopus || fail deps-libopus
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail no-gpu
if [ ! -f $LIT_DATA/venv/.ok ]; then
  lit_venv $LIT_DATA/venv && $LIT_DATA/venv/bin/pip -q install --upgrade pip && $LIT_DATA/venv/bin/pip -q install "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch
  rm -rf "${LIT_DATA:?}"/VoxCPM; git clone -q --depth 1 https://github.com/OpenBMB/VoxCPM $LIT_DATA/VoxCPM && $LIT_DATA/venv/bin/pip -q install -e $LIT_DATA/VoxCPM && $LIT_DATA/venv/bin/pip -q install huggingface_hub soundfile || fail pip-voxcpm
  touch $LIT_DATA/venv/.ok
fi
$LIT_DATA/venv/bin/python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))" || fail torch-cuda
[ -f $LIT_DATA/models/voxcpm2/config.json ] || $LIT_DATA/venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/VoxCPM2', local_dir='$LIT_DATA/models/voxcpm2')" || fail unduh-voxcpm2
[ -f $LIT_DATA/models/voxcpm2/config.json ] || fail model-tak-utuh
if [ ! -d $LIT_DATA/models/step_0002000 ]; then lit_s3 cp "$S3/g1_vox_lora/$G1RUN/lora_ckpt.tgz" $LIT_DATA/models/lora_ckpt.tgz $REG --only-show-errors || fail unduh-lora; tar xzf $LIT_DATA/models/lora_ckpt.tgz -C $LIT_DATA/models || fail untar-lora; fi
[ -d $LIT_DATA/models/step_0002000 ] || fail lora-tak-utuh
lit_s3 cp "$S3/$KANDIDAT" $LIT_DATA/kandidat_run5.jsonl $REG --only-show-errors || fail unduh-kandidat
NT=$(grep -c . $LIT_DATA/kandidat_run5.jsonl); [ "$NT" -ge 100 ] || fail "kandidat-tipis n=$NT"; say "kandidat $NT teks"
# --- SMOKE: 2 teks × PERSONA_N ---
rm -rf "${LIT_DATA:?}"/out/smoke; say "SMOKE (NPROC=$NPROC)"
suara $LIT_DATA/out/smoke --limit $((2*NPROC)) || fail smoke-rc   # 2 teks per proses → semua proses paralel ikut diuji (komponen nyata)
NS=$(ls $LIT_DATA/out/smoke/wav/*.wav 2>/dev/null | wc -l); [ "$NS" -ge $((2*NPROC*PERSONA_N)) ] || fail "smoke-hitung $NS"
$LIT_DATA/venv/bin/python -c "
import wave,glob
for f in glob.glob('$LIT_DATA/out/smoke/wav/*.wav'):
    w=wave.open(f); d=w.getnframes()/w.getframerate(); assert w.getframerate()==16000 and w.getnchannels()==1 and 1.0<=d<=40, (f,d)
print('smoke wav 16k mono, durasi wajar')" || fail smoke-wav
say "SMOKE lolos ($NS klip)"
# --- KERJA PENUH (resume: klip ada dilewati) ---
say "FULL shard $SHARD/$NSHARD NPROC=$NPROC"
suara $LIT_DATA/out/hasil ${LIMIT:+--limit $LIMIT} || fail full-rc
N=$(ls $LIT_DATA/out/hasil/wav/*.wav | wc -l); NM=$(cat $LIT_DATA/out/hasil/manifest*.jsonl | grep -c .)
[ "$N" -ge 50 ] || fail "hasil-tipis n=$N"
# manifest bisa berisi baris lama dari resume ganda → dedupe per id sebelum diunggah; NPROC>1 → gabung manifest_sub*.jsonl (+manifest.jsonl bila ada dari run NPROC=1)
$LIT_DATA/venv/bin/python -c "
import json, glob; seen=set(); out=[]
for f in sorted(glob.glob('$LIT_DATA/out/hasil/manifest*.jsonl')):
    for l in open(f):
        if not l.strip(): continue
        r=json.loads(l)
        if r['id'] in seen: continue
        seen.add(r['id']); out.append(l)
open('$LIT_DATA/out/manifest_${NAMA}_s$SHARD.jsonl','w').writelines(out); print('manifest unik', len(out))"
tar -cf $LIT_DATA/out/${NAMA}_s$SHARD.tar -C $LIT_DATA/out/hasil/wav . || fail tar
lit_s3 cp $LIT_DATA/out/${NAMA}_s$SHARD.tar "$S3/raw/${NAMA}_s${SHARD}_wav.tar" $REG --only-show-errors || fail s3-tar
lit_s3 cp $LIT_DATA/out/manifest_${NAMA}_s$SHARD.jsonl "$S3/raw/${NAMA}_s${SHARD}_manifest.jsonl" $REG --only-show-errors || fail s3-manifest
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors --exclude "hasil/wav/*" --exclude "smoke/*" --exclude "*.tar" || fail s3-sync
echo "n=$N manifest=$NM shard=$SHARD/$NSHARD runid=$RUNID p5run=$P5RUN $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/P6_SUARA_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
