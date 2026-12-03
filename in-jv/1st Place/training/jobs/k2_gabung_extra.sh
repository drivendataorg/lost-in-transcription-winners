#!/bin/bash
# K2 — GABUNG tar wav paket EXTRA (tts_jateng + sintetis2 + sintetis3 shard-shard) (CPU) dgn volume $LIT_DATA. Marker: K2_GABUNG_EXTRA_DONE/FAIL-<RUNID>.
# Env: NAMA (mis. jatengsin3, wajib), TARS (daftar kunci B2 relatif lomba/v2/, dipisah spasi; tiap tar berisi wav di dir apa pun), wajib ada <NAMA>_train.jsonl di raw/ (dibuat kemas_extra.py).
# DOKCEK (5 Sep 2026): kontrak t0 EXTRA = raw/<EXTRA>_wav.tar berisi dir wav_<EXTRA>/ + raw/<EXTRA>_train.jsonl; gerbang t0: NX≥4000, wav≥NX, skema semua baris.
#  Gabungan jatengsin2 (5 Sep) dilakukan manual via SSH (gabung2.sh) → kini job resmi: tiap wav di jsonl WAJIB ada di dir (verifikasi per baris), baru tar+unggah.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=k2_gabung_extra; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; NAMA="${NAMA:?NAMA wajib}"; TARS="${TARS:?TARS wajib}"
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/K2_GABUNG_EXTRA_FAIL-$RUNID" $REG; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
# --- disk data ---

mkdir -p $LIT_DATA/out $LIT_DATA/x
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 40 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<40G"
say "disk $LIT_DATA, sisa ${AVAIL}G; NAMA=$NAMA TARS=$TARS"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; lit_need python3   # system packages are checked, not installed
# --- SMOKE: jsonl ada & terbaca ---
say SMOKE; lit_s3 cp "$S3/raw/${NAMA}_train.jsonl" $LIT_DATA/${NAMA}_train.jsonl $REG --only-show-errors || fail unduh-jsonl
NX=$(grep -c . $LIT_DATA/${NAMA}_train.jsonl); [ "$NX" -ge "${MIN_N:-4000}" ] || fail "jsonl-tipis n=$NX<${MIN_N:-4000}"; say "jsonl $NX baris (min ${MIN_N:-4000})"   # 6 Sep: MIN_N utk paket kecil (u0a 2.988; gerbang t0 sendiri min 1000)
# --- ambil & ekstrak tiap tar (resume: marker .ok per tar) ---
D=$LIT_DATA/wav_$NAMA; mkdir -p $D
for T in ${TARS//,/ }; do   # pemisah ',' (env peluncur tak bawa spasi)
  k=$(echo "$T" | tr '/' '_'); [ -f $LIT_DATA/x/.$k.ok ] && { say "$T sudah"; continue; }
  say "ambil $T"; lit_s3 cp "$S3/$T" $LIT_DATA/x/$k.tar $REG --only-show-errors || fail "s3-$T"
  mkdir -p $LIT_DATA/x/$k && tar -xf $LIT_DATA/x/$k.tar -C $LIT_DATA/x/$k || fail "untar-$T"
  find $LIT_DATA/x/$k -name '*.wav' -exec mv -t $D {} + || fail "mv-$T"
  rm -rf "${LIT_DATA:?}"/x/$k.tar "${LIT_DATA:?}"/x/$k; touch $LIT_DATA/x/.$k.ok; say "$T → total wav $(ls $D | wc -l)"
done
NW=$(ls $D | wc -l); say "wav gabungan $NW"
# --- verifikasi per baris: tiap audio di jsonl ada (gerbang ada≠utuh) ---
python3 - "$D" $LIT_DATA/${NAMA}_train.jsonl <<'EOF' || fail verifikasi-baris
import json, os, sys, wave
d, j = sys.argv[1], sys.argv[2]; ada = set(os.listdir(d)); hilang = []; n = 0
for l in open(j):
    r = json.loads(l); n += 1; b = os.path.basename(r['audio'])
    if b not in ada: hilang.append(b)
assert not hilang, ('wav hilang', len(hilang), hilang[:5])
import random; random.seed(3)
for b in random.sample(sorted(ada), 40):
    w = wave.open(os.path.join(d, b)); assert w.getframerate() == 16000 and w.getnchannels() == 1, b
print('DENYUT verifikasi', n, 'baris; semua wav ada; sampel 40 = 16k mono')
EOF
if [ -n "${CONTOH:-}" ]; then mkdir -p $LIT_DATA/out/contoh; ls $D | shuf -n "$CONTOH" | while read f; do cp "$D/$f" $LIT_DATA/out/contoh/; done; say "contoh $(ls $LIT_DATA/out/contoh | wc -l) wav → out/contoh (halaman dengar)"; fi   # 8 Sep: sampel utk sidang telinga
tar -cf $LIT_DATA/out/${NAMA}_wav.tar -C $LIT_DATA wav_$NAMA || fail tar
lit_s3 cp $LIT_DATA/out/${NAMA}_wav.tar "$S3/raw/${NAMA}_wav.tar" $REG --only-show-errors || fail s3-tar
UK=$(lit_s3 ls "$S3/raw/${NAMA}_wav.tar" $REG | awk '{print $3}'); [ "$UK" = "$(stat -c %s $LIT_DATA/out/${NAMA}_wav.tar)" ] || fail "ukuran-b2-beda $UK"
rm -f $LIT_DATA/out/${NAMA}_wav.tar; kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors
echo "n=$NX wav=$NW nama=$NAMA bytes=$UK runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/K2_GABUNG_EXTRA_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NX wav=$NW"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
