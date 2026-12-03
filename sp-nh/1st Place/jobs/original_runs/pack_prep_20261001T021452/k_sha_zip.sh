#!/bin/bash
# K_SHA_ZIP (1 Okt): sha256 PENUH zip kandidat (celah ledger REPRODUKSI-v29b §3) — streaming dari B2, tanpa simpan. CPU saja.
# DOKCEK: kerangka marker/denyut = jobs/amith/k_zaca_prep.sh; cocokkan 16 awal dgn sha16 marker kprep (gagal-nyaring bila beda).
set -u; export DEBIAN_FRONTEND=noninteractive
RUNID="${RUNID:?RUNID wajib}"; VER="${VER:?VER wajib}"; SHA16="${SHA16:?SHA16 wajib}"; NAME=k_sha_zip; S3=s3://lomba-arsip-khafid-2026/lomba/nah; MARK=$S3/v2/markers; OUTS3=$S3/v2/$NAME/$RUNID
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"; LOG=/root/job/job.out; OUT=/root/out_sha; mkdir -p $OUT
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/K_SHA_ZIP_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
command -v aws >/dev/null || fail awscli
aws s3 ls "$MARK/K_SHA_ZIP_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "sudah DONE (skip-done)"; exit 0; }
AVAIL=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 5 ] || fail=disk fail "disk ${AVAIL}G"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
say deps; command -v sha256sum >/dev/null || fail deps
Z=$S3/kemas/$VER/submission_nah_$VER.zip; UK=$(aws s3 ls $Z $REG | awk '{print $3}'); [ -n "$UK" ] || fail zip-tiada
say "SMOKE: zip $Z ada, $UK B"
T0=$(date +%s); aws s3 cp $Z - $REG | tee >(wc -c > $OUT/bytes.txt) | sha256sum | cut -d' ' -f1 > $OUT/sha256.txt || fail stream
sleep 2; N=$(cat $OUT/bytes.txt); S=$(cat $OUT/sha256.txt); say "DENYUT selesai $(( $(date +%s) - T0 )) s bytes=$N sha256=$S"
[ "$N" = "$UK" ] || fail "bytes $N != $UK"; [ "${S:0:16}" = "$SHA16" ] || fail "sha16 ${S:0:16} != $SHA16"
echo "SHAZIP n=$N ver=$VER sha256=$S sha16_cocok=$SHA16 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
say "DONE n=$N"; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 cp /tmp/done.txt "$MARK/K_SHA_ZIP_DONE-$RUNID" $REG || fail marker
sleep 5; poweroff
