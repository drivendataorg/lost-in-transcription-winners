#!/bin/bash
# K_HIDALGO_UNDUH (30 Sep, perintah v31 B1b): zip audio Western Huasteca/Hidalgo (nhw) dari server Amith (lisensi lomba Amith 30 Sep)
# → volume → uji integritas CRC (unzip -t) → B2 lomba/nah/eks/amith/hidalgo/ (arsip kerja PRIBADI, TIDAK diterbitkan). Tanpa transkripsi → TIDAK dilatih.
# DOKCEK: kerangka = jobs/amith/k_zaca_prep.sh; aria2c -x8 (server mendukung Range, dicek jv lewat HTTP range 30 Sep).
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop background loops when the job ends (the cloud VM used to power off)
RUNID="${RUNID:?RUNID wajib}"; NAME=k_hidalgo_unduh; S3=$LIT_STORE/lomba/nah; S3V2=$S3/v2; MARK=$S3V2/markers; OUTS3=$S3V2/$NAME/$RUNID
REG=""; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out_hid   # REG="": bucket = local folder $LIT_STORE (lit_s3)
exec > >(tee -a "$LOG") 2>&1   # job log (the cloud launcher used to capture it)
URL=http://www.balsas-nahuatl.org/MDC-challenge/Western-Huasteca-Nahuatl-audios.zip; UK=61504920688; Z=$LIT_DATA/hid/Western-Huasteca-Nahuatl-audios.zip; ARS=$S3/eks/amith/hidalgo
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/fail_$RUNID.txt "$MARK/K_HIDALGO_UNDUH_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
lit_s3 ls "$MARK/K_HIDALGO_UNDUH_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "sudah DONE (skip-done)"; exit 0; }
mkdir -p $OUT $LIT_DATA/hid
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 70 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<70G"; say "folder kerja $LIT_DATA, sisa ${AVAIL}G"
( while true; do echo "DENYUT $(date -u +%T) zip $(stat -c %s $Z 2>/dev/null || echo 0)/$UK B" >> $LOG; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
say deps
# system tools are checked, not installed
lit_need aria2c unzip curl
# SMOKE: server menjawab Range & ukuran sama dgn catatan jv
H=$(curl -sI -m 30 -r 0-0 "$URL"); echo "$H" | head -8 > $OUT/smoke_head.txt; say "SMOKE $(echo "$H" | grep -iE '^HTTP|content-range|last-modified' | tr -d '\r' | tr '\n' ' ')"
echo "$H" | grep -qiE "content-range: bytes 0-0/$UK" || fail "smoke-ukur-beda"
# unduh (resume: aria2c -c melanjutkan berkas parsial)
T0=$(date +%s); aria2c -c -x 8 -s 8 -k 64M --file-allocation=none --summary-interval=300 --console-log-level=warn -d $LIT_DATA/hid -o Western-Huasteca-Nahuatl-audios.zip "$URL" >> $OUT/aria2.txt 2>&1 || fail aria2
[ "$(stat -c %s $Z)" = "$UK" ] || fail "ukuran $(stat -c %s $Z)!=$UK"; DT=$(( $(date +%s) - T0 )); say "unduh selesai ${DT}s ($(( UK / 1048576 / (DT>0?DT:1) )) MiB/s)"
# integritas: CRC seluruh entri
unzip -tqq $Z > $OUT/unzip_t.txt 2>&1; rc=$?; say "unzip -t rc=$rc $(tail -2 $OUT/unzip_t.txt | tr '\n' ' ')"; [ "$rc" = 0 ] || fail "crc rc=$rc"
unzip -Z1 $Z > $OUT/daftar.txt || fail daftar; N=$(wc -l < $OUT/daftar.txt); NW=$(grep -ci '\.wav$' $OUT/daftar.txt)
sha256sum $Z | cut -d' ' -f1 > $OUT/sha256.txt; say "entri $N (wav $NW) sha256 $(cat $OUT/sha256.txt)"
lit_s3 ls $ARS/Western-Huasteca-Nahuatl-audios.zip $REG >/dev/null 2>&1 || lit_s3 cp $Z $ARS/Western-Huasteca-Nahuatl-audios.zip $REG --only-show-errors || fail s3-zip
B=$(lit_s3 ls $ARS/Western-Huasteca-Nahuatl-audios.zip $REG | awk '{print $3}'); [ "$B" = "$UK" ] || fail "b2-ukuran $B"
lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors
echo "HIDALGO n=$N wav=$NW crc=OK ukuran=$UK sha256=$(cat $OUT/sha256.txt) unduh_s=$DT runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done_$RUNID.txt
say "DONE n=$N"; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/K_HIDALGO_UNDUH_DONE-$RUNID" $REG || fail marker
exit 0
