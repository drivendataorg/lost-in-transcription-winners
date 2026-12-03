#!/bin/bash
# K_ZACA_PREP (30 Sep, v31): Zacatlán-Tepetzintla ASR (MDC cmls27zfd0043ma07mxvsz8zg, lisensi lomba Amith) → arsip mentah B2 + TSV B2
# + parquet ds_campur (corpus=zaca, teks MENTAH) → B2 lomba/prep_amith/ds_amith/. CPU saja. URL presigned MDC di $JOB/zaca_url.txt.
# DOKCEK: kerangka volume/marker/denyut = jobs/vox_nah/k_vc_nah.sh; parquet = jobs/ft_omni/prep_cv27.py (format CV, skema ds_campur).
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop background loops when the job ends (the cloud VM used to power off)
RUNID="${RUNID:?RUNID wajib}"; NAME=k_zaca_prep; S3=$LIT_STORE/lomba/nah; S3V2=$S3/v2; S3L=$LIT_STORE/lomba; MARK=$S3V2/markers; OUTS3=$S3V2/$NAME/$RUNID
REG=""; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out_zaca; PY=$LIT_DATA/venv_zaca/bin/python   # REG="": bucket = local folder $LIT_STORE (lit_s3)
exec > >(tee -a "$LOG") 2>&1   # job log (the cloud launcher used to capture it)
SHA=64fadc8f35037308370dd45c4ef97fcb678811fe26f65b6e39a84abecafb3a56; TGZ=$LIT_DATA/zaca/zacatlan_asr.tar.gz; ARS=$S3/eks/amith/zaca
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/fail_$RUNID.txt "$MARK/K_ZACA_PREP_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
lit_s3 ls "$MARK/K_ZACA_PREP_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "sudah DONE (skip-done)"; exit 0; }
# 1 Okt ±19:50 (audit penuh zip Zacatlán): PREP_PY=prep_zaca2.py KORPUS=zaca2 → v2 (TSV dibaca dgn kutip benar). Default = v1 persis. Arsip diambil dari B2 bila URL MDC tak ada/kedaluwarsa.
PREP_PY="${PREP_PY:-prep_zaca.py}"; KORPUS="${KORPUS:-zaca}"
mkdir -p $OUT $LIT_DATA/zaca
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 15 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<15G"; say "folder kerja $LIT_DATA, sisa ${AVAIL}G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "ds/*"; sleep 90; done ) &
say deps
# system tools are checked, not installed
lit_need python3 ffmpeg curl
if [ ! -f $LIT_DATA/venv_zaca/.ok ]; then rm -rf "${LIT_DATA:?}"/venv_zaca; lit_venv $LIT_DATA/venv_zaca || fail venv; $PY -m pip -q install --upgrade pip || fail pip-up
  $PY -m pip -q install soundfile numpy pyarrow || fail pip-deps; touch $LIT_DATA/venv_zaca/.ok; fi
# 1) unduh + verifikasi keutuhan. 30 Sep 23:06: field 'checksum' MDC (64fadc8f…) ≠ sha256 berkas yang dilayani (82c211ad…) padahal
#    ukuran = sizeBytes MDC persis (Content-Range …/828349458) → gerbang = ukuran persis + gzip -t + tar tzf penuh; kedua sha DICATAT di marker.
UKZ=${UKZ:-828349458}   # size of the release used for the submission; set UKZ to the size of a later MDC release
if [ "$(stat -c %s $TGZ 2>/dev/null)" != "$UKZ" ] || ! gzip -t $TGZ 2>/dev/null; then
  if lit_s3 ls $ARS/zacatlan_asr.tar.gz $REG >/dev/null 2>&1; then say "unduh arsip Zacatlán dari B2 (salinan 30 Sep)"; lit_s3 cp $ARS/zacatlan_asr.tar.gz $TGZ $REG --only-show-errors || fail s3-arsip-unduh
  else [ -s $JOB/zaca_url.txt ] || fail url-tiada
  say "unduh arsip Zacatlán ASR (828 MB)"; curl -sS -L --retry 5 --retry-delay 10 -o $TGZ "$(cat $JOB/zaca_url.txt)" || fail curl; fi
fi
[ "$(stat -c %s $TGZ)" = "$UKZ" ] || fail "ukuran $(stat -c %s $TGZ)!=$UKZ"; gzip -t $TGZ || fail gzip-rusak; NTAR=$(tar tzf $TGZ | wc -l) || fail tar-daftar
GOT=$(sha256sum $TGZ | cut -d' ' -f1); say "UTUH ukuran=$UKZ gzip-t OK tar-entri=$NTAR sha256=$GOT (field checksum MDC=$SHA, beda)"
# 2) arsip mentah → B2 (TIDAK diterbitkan; salinan kerja pribadi)
lit_s3 ls $ARS/zacatlan_asr.tar.gz $REG >/dev/null 2>&1 || lit_s3 cp $TGZ $ARS/zacatlan_asr.tar.gz $REG --only-show-errors || fail s3-arsip
# 3) ekstrak + TSV & berkas teks kecil → B2 (untuk profil ejaan di VPS)
X=$LIT_DATA/zaca/x; if [ ! -f $X/.ok ]; then rm -rf "${X:?}"; mkdir -p $X; tar xzf $TGZ -C $X || fail tar; touch $X/.ok; fi
say "isi arsip: $(find $X -type f | wc -l) berkas; ekstensi: $(find $X -type f | sed 's/.*\.//' | sort | uniq -c | sort -rn | head -6 | tr '\n' ' ')"
find $X -type f \( -name '*.tsv' -o -name '*.txt' -o -name '*.md' -o -name '*.json' -o -name '*.csv' \) -size -50M -print0 | while IFS= read -r -d '' f; do lit_s3 cp "$f" "$ARS/teks/${f#$X/}" $REG --only-show-errors || exit 1; done || fail s3-teks
# 4) SMOKE (20 klip) lalu parquet penuh
say SMOKE; rm -rf "${OUT:?}"/smoke; $PY $JOB/$PREP_PY $X $OUT/smoke 2 20 2>&1 | tail -3 | tee $OUT/smoke.txt; grep -q "RINGKAS" $OUT/smoke.txt || fail smoke-prep
rm -rf "${OUT:?}"/ds; $PY $JOB/$PREP_PY $X $OUT/ds $(nproc) 2>&1 | tee $OUT/prep_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "prep rc=$rc"
NPQ=$(find $OUT/ds -name '*.parquet' | wc -l); [ "$NPQ" -ge 1 ] || fail parquet-kosong
lit_s3 sync $OUT/ds/ $S3L/prep_amith/ds_amith/ $REG --only-show-errors || fail s3-parquet
NB2=$(lit_s3 ls $S3L/prep_amith/ds_amith/version=0/corpus=$KORPUS/ $REG --recursive | grep -c '\.parquet$'); [ "$NB2" = "$NPQ" ] || fail "b2-parquet $NB2!=$NPQ"
lit_s3 cp $OUT/prep_stdout.txt "$OUTS3/prep_stdout.txt" $REG --only-show-errors
say "DONE n=$NPQ parquet (B2 $NB2) $(cat $OUT/ds/ringkasan_$KORPUS.json | tr -d '\n ' | cut -c1-300)"
echo "ZACA n=$NPQ sha256=$GOT mdc_checksum=$SHA $(tr -d '\n ' < $OUT/ds/ringkasan_$KORPUS.json | cut -c1-400) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done_$RUNID.txt
lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/K_ZACA_PREP_DONE-$RUNID" $REG || fail marker
exit 0
