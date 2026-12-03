#!/bin/bash
# K2 — GABUNG tar wav paket EXTRA (tts_jateng + sintetis2 + sintetis3 shard-shard) di VM CPU Verda dgn volume /data. Marker: K2_GABUNG_EXTRA_DONE/FAIL-<RUNID>.
# Env: NAMA (mis. jatengsin3, wajib), TARS (daftar kunci B2 relatif lomba/v2/, dipisah spasi; tiap tar berisi wav di dir apa pun), wajib ada <NAMA>_train.jsonl di raw/ (dibuat kemas_extra.py).
# DOKCEK (5 Sep 2026): kontrak t0 EXTRA = raw/<EXTRA>_wav.tar berisi dir wav_<EXTRA>/ + raw/<EXTRA>_train.jsonl; gerbang t0: NX≥4000, wav≥NX, skema semua baris.
#  Gabungan jatengsin2 (5 Sep) dilakukan manual via SSH (gabung2.sh) → kini job resmi: tiap wav di jsonl WAJIB ada di dir (verifikasi per baris), baru tar+unggah.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=k2_gabung_extra; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; NAMA="${NAMA:?NAMA wajib}"; TARS="${TARS:?TARS wajib}"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/K2_GABUNG_EXTRA_FAIL-$RUNID" $REG; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
# --- disk data ---
if mountpoint -q /data || { [ -d /data ] && touch /data/.tulis_ok 2>/dev/null; }; then DEV=""; echo "/data sudah termuat — lewati mount"; else
  ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done; fi
[ -n "$DEV" ] || [ -f /data/.tulis_ok ] || fail no-data-disk
[ -z "$DEV" ] || blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; [ -f /data/.tulis_ok ] || mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p /data/out /data/x
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 40 ] || fail=disk fail "disk /data ${AVAIL}G<40G"
say "disk $DEV di /data, sisa ${AVAIL}G; NAMA=$NAMA TARS=$TARS"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y python3 >/dev/null 2>&1 || fail apt
# --- SMOKE: jsonl ada & terbaca ---
say SMOKE; aws s3 cp "$S3/raw/${NAMA}_train.jsonl" /data/${NAMA}_train.jsonl $REG --only-show-errors || fail unduh-jsonl
NX=$(grep -c . /data/${NAMA}_train.jsonl); [ "$NX" -ge "${MIN_N:-4000}" ] || fail "jsonl-tipis n=$NX<${MIN_N:-4000}"; say "jsonl $NX baris (min ${MIN_N:-4000})"   # 6 Sep: MIN_N utk paket kecil (u0a 2.988; gerbang t0 sendiri min 1000)
# --- ambil & ekstrak tiap tar (resume: marker .ok per tar) ---
D=/data/wav_$NAMA; mkdir -p $D
for T in ${TARS//,/ }; do   # pemisah ',' (env peluncur tak bawa spasi)
  k=$(echo "$T" | tr '/' '_'); [ -f /data/x/.$k.ok ] && { say "$T sudah"; continue; }
  say "ambil $T"; aws s3 cp "$S3/$T" /data/x/$k.tar $REG --only-show-errors || fail "s3-$T"
  mkdir -p /data/x/$k && tar -xf /data/x/$k.tar -C /data/x/$k || fail "untar-$T"
  find /data/x/$k -name '*.wav' -exec mv -t $D {} + || fail "mv-$T"
  rm -rf /data/x/$k.tar /data/x/$k; touch /data/x/.$k.ok; say "$T → total wav $(ls $D | wc -l)"
done
NW=$(ls $D | wc -l); say "wav gabungan $NW"
# --- verifikasi per baris: tiap audio di jsonl ada (gerbang ada≠utuh) ---
python3 - "$D" /data/${NAMA}_train.jsonl <<'EOF' || fail verifikasi-baris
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
tar -cf /data/out/${NAMA}_wav.tar -C /data wav_$NAMA || fail tar
aws s3 cp /data/out/${NAMA}_wav.tar "$S3/raw/${NAMA}_wav.tar" $REG --only-show-errors || fail s3-tar
UK=$(aws s3 ls "$S3/raw/${NAMA}_wav.tar" $REG | awk '{print $3}'); [ "$UK" = "$(stat -c %s /data/out/${NAMA}_wav.tar)" ] || fail "ukuran-b2-beda $UK"
rm -f /data/out/${NAMA}_wav.tar; kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors
echo "n=$NX wav=$NW nama=$NAMA bytes=$UK runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/K2_GABUNG_EXTRA_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NX wav=$NW"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
