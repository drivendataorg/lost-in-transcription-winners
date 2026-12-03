#!/bin/bash
# K_HIDALGO_PREP (1 Okt 2026, v33, sesi jv): Western Hidalgo / Huasteca Barat (nhw; lisensi lomba Amith; transkripsi .trs dikirim Amith 1 Okt) →
# parquet ds_campur (corpus=hidalgo, teks MENTAH ejaan Amith) → B2 lomba/prep_amith/ds_amith/ (sebelah corpus=zaca). CPU saja.
# Bahan: zip audio B2 lomba/nah/eks/amith/hidalgo/Western-Huasteca-Nahuatl-audios.zip (61.504.920.688 B, sha256 1e95551b…, CRC diuji 30 Sep)
#        + zip transkripsi B2 …/hidalgo/transkripsi/hidalgo_transkripsi_amith_20261001.zip (sha256 864056d7e7550335…; 1 Okt: nilai lama 864cd987 = salah ketik sesi jv, FAIL 20260930T231349hp).
# DOKCEK: kerangka = jobs/amith/k_zaca_prep.sh (lulus 30 Sep); segmentasi = prep_hidalgo.py (uji lokal 1 Okt: 62 trs → 2.786 segmen · 11,8 j · 72.348 kata).
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop background loops when the job ends (the cloud VM used to power off)
RUNID="${RUNID:?RUNID wajib}"; NAME=k_hidalgo_prep; S3=$LIT_STORE/lomba/nah; S3V2=$S3/v2; S3L=$LIT_STORE/lomba; MARK=$S3V2/markers; OUTS3=$S3V2/$NAME/$RUNID
REG=""; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out_hid; PY=$LIT_DATA/venv_hid/bin/python   # REG="": bucket = local folder $LIT_STORE (lit_s3)
exec > >(tee -a "$LOG") 2>&1   # job log (the cloud launcher used to capture it)
ARS=$S3/eks/amith/hidalgo; UK=61504920688; Z=$LIT_DATA/hid/audio.zip; TRS=$LIT_DATA/hid/trs.zip; TSHA=864056d7e7550335
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/fail_$RUNID.txt "$MARK/K_HIDALGO_PREP_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
lit_s3 ls "$MARK/K_HIDALGO_PREP_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "sudah DONE (skip-done)"; exit 0; }
# 1 Okt ±19:15 (baca ulang penuh zip Amith): PREP_PY=prep_hidalgo2.py KORPUS=hidalgo2 → v2 (+.eaf, +Turn bertumpuk, pilih wav For-TRS, kecualikan/batasi rekaman meleset). Default = v1 persis.
PREP_PY="${PREP_PY:-prep_hidalgo.py}"; KORPUS="${KORPUS:-hidalgo}"
mkdir -p $OUT $LIT_DATA/hid
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); PERLU=140; [ "$(stat -c %s $Z 2>/dev/null)" = "$UK" ] && PERLU=75   # 1 Okt: zip sudah di volume (resume) → cukup ruang unzip ±62 GB + keluaran
[ "$AVAIL" -ge $PERLU ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<${PERLU}G"; say "folder kerja $LIT_DATA, sisa ${AVAIL}G"
( while true; do echo "DENYUT $(date -u +%T) zip $(stat -c %s $Z 2>/dev/null || echo 0)/$UK B" >> $LOG; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "ds/*"; sleep 90; done ) &
say deps
# system tools are checked, not installed
lit_need python3 ffmpeg unzip
if [ ! -f $LIT_DATA/venv_hid/.ok ]; then rm -rf "${LIT_DATA:?}"/venv_hid; lit_venv $LIT_DATA/venv_hid || fail venv; $PY -m pip -q install --upgrade pip || fail pip-up
  $PY -m pip -q install soundfile numpy pyarrow || fail pip-deps; touch $LIT_DATA/venv_hid/.ok; fi
# 1) bahan dari B2 (resume: lewati bila ukuran/sha sudah cocok)
[ "$(stat -c %s $Z 2>/dev/null)" = "$UK" ] || { say "unduh zip audio B2 (61,5 GB)"; lit_s3 cp $ARS/Western-Huasteca-Nahuatl-audios.zip $Z $REG --only-show-errors || fail s3-audio; }
[ "$(stat -c %s $Z)" = "$UK" ] || fail "ukuran $(stat -c %s $Z)!=$UK"
lit_s3 cp $ARS/transkripsi/hidalgo_transkripsi_amith_20261001.zip $TRS $REG --only-show-errors || fail s3-trs
[ "$(sha256sum $TRS | cut -c1-16)" = "$TSHA" ] || fail trs-sha-beda
X=$LIT_DATA/hid/x; if [ ! -f $X/.ok ]; then rm -rf "${X:?}"; mkdir -p $X; unzip -q $Z -d $X || fail unzip; touch $X/.ok; fi
say "wav terekstrak: $(find $X -name '*.wav' | wc -l)"
# 2) SMOKE (2 rekaman) lalu parquet penuh
say SMOKE; rm -rf "${OUT:?}"/smoke; $PY $JOB/$PREP_PY $TRS $X $OUT/smoke 2 2 2>&1 | tail -3 | tee $OUT/smoke.txt; grep -q "RINGKAS" $OUT/smoke.txt || fail smoke-prep
rm -rf "${OUT:?}"/ds; $PY $JOB/$PREP_PY $TRS $X $OUT/ds $(nproc) 2>&1 | tee $OUT/prep_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "prep rc=$rc"
NPQ=$(find $OUT/ds -name '*.parquet' | wc -l); [ "$NPQ" -ge 1 ] || fail parquet-kosong
lit_s3 sync $OUT/ds/ $S3L/prep_amith/ds_amith/ $REG --only-show-errors --exclude "ringkasan_*" || fail s3-parquet
lit_s3 cp $OUT/ds/ringkasan_$KORPUS.json $S3L/prep_amith/ringkasan_$KORPUS.json $REG --only-show-errors
NB2=$(lit_s3 ls $S3L/prep_amith/ds_amith/version=0/corpus=$KORPUS/ $REG --recursive | grep -c '\.parquet$'); [ "$NB2" = "$NPQ" ] || fail "b2-parquet $NB2!=$NPQ"
echo "DONE n=$NPQ ${KORPUS^^} $(tr -d '\n ' < $OUT/ds/ringkasan_$KORPUS.json | cut -c1-400) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done_$RUNID.txt
say "DONE $(cat $LIT_DATA/tmp/done_$RUNID.txt)"; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/K_HIDALGO_PREP_DONE-$RUNID" $REG || fail marker
exit 0
