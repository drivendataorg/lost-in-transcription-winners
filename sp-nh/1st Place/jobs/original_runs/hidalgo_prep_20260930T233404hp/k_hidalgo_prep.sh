#!/bin/bash
# K_HIDALGO_PREP (1 Okt 2026, v33, sesi jv): Western Hidalgo / Huasteca Barat (nhw; lisensi lomba Amith; transkripsi .trs dikirim Amith 1 Okt) →
# parquet ds_campur (corpus=hidalgo, teks MENTAH ejaan Amith) → B2 lomba/prep_amith/ds_amith/ (sebelah corpus=zaca). CPU saja.
# Bahan: zip audio B2 lomba/nah/eks/amith/hidalgo/Western-Huasteca-Nahuatl-audios.zip (61.504.920.688 B, sha256 1e95551b…, CRC diuji 30 Sep)
#        + zip transkripsi B2 …/hidalgo/transkripsi/hidalgo_transkripsi_amith_20261001.zip (sha256 864056d7e7550335…; 1 Okt: nilai lama 864cd987 = salah ketik sesi jv, FAIL 20260930T231349hp).
# DOKCEK: kerangka = jobs/amith/k_zaca_prep.sh (lulus 30 Sep); segmentasi = prep_hidalgo.py (uji lokal 1 Okt: 62 trs → 2.786 segmen · 11,8 j · 72.348 kata).
set -u; export DEBIAN_FRONTEND=noninteractive
RUNID="${RUNID:?RUNID wajib}"; NAME=k_hidalgo_prep; S3=s3://lomba-arsip-khafid-2026/lomba/nah; S3V2=$S3/v2; S3L=s3://lomba-arsip-khafid-2026/lomba; MARK=$S3V2/markers; OUTS3=$S3V2/$NAME/$RUNID
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"; LOG=/root/job/job.out; OUT=/data/out_hid; PY=/data/venv_hid/bin/python
ARS=$S3/eks/amith/hidalgo; UK=61504920688; Z=/data/hid/audio.zip; TRS=/data/hid/trs.zip; TSHA=864056d7e7550335
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/K_HIDALGO_PREP_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
command -v aws >/dev/null || fail awscli
aws s3 ls "$MARK/K_HIDALGO_PREP_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "sudah DONE (skip-done)"; exit 0; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-volume; blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount; mkdir -p $OUT /data/hid
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); PERLU=140; [ "$(stat -c %s $Z 2>/dev/null)" = "$UK" ] && PERLU=75   # 1 Okt: zip sudah di volume (resume) → cukup ruang unzip ±62 GB + keluaran
[ "$AVAIL" -ge $PERLU ] || fail=disk fail "disk /data ${AVAIL}G<${PERLU}G"; say "volume $DEV di /data, sisa ${AVAIL}G"
( while true; do echo "DENYUT $(date -u +%T) zip $(stat -c %s $Z 2>/dev/null || echo 0)/$UK B" >> $LOG; aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "ds/*"; sleep 90; done ) &
say deps
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y python3-venv libsndfile1 ffmpeg unzip >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done; [ "$ok" = 1 ] || fail apt
if [ ! -f /data/venv_hid/.ok ]; then rm -rf /data/venv_hid; python3 -m venv /data/venv_hid || fail venv; $PY -m pip -q install --upgrade pip || fail pip-up
  $PY -m pip -q install soundfile numpy pyarrow || fail pip-deps; touch /data/venv_hid/.ok; fi
# 1) bahan dari B2 (resume: lewati bila ukuran/sha sudah cocok)
[ "$(stat -c %s $Z 2>/dev/null)" = "$UK" ] || { say "unduh zip audio B2 (61,5 GB)"; aws s3 cp $ARS/Western-Huasteca-Nahuatl-audios.zip $Z $REG --only-show-errors || fail s3-audio; }
[ "$(stat -c %s $Z)" = "$UK" ] || fail "ukuran $(stat -c %s $Z)!=$UK"
aws s3 cp $ARS/transkripsi/hidalgo_transkripsi_amith_20261001.zip $TRS $REG --only-show-errors || fail s3-trs
[ "$(sha256sum $TRS | cut -c1-16)" = "$TSHA" ] || fail trs-sha-beda
X=/data/hid/x; if [ ! -f $X/.ok ]; then rm -rf $X; mkdir -p $X; unzip -q $Z -d $X || fail unzip; touch $X/.ok; fi
say "wav terekstrak: $(find $X -name '*.wav' | wc -l)"
# 2) SMOKE (2 rekaman) lalu parquet penuh
say SMOKE; rm -rf $OUT/smoke; $PY /root/job/prep_hidalgo.py $TRS $X $OUT/smoke 2 2 2>&1 | tail -3 | tee $OUT/smoke.txt; grep -q "RINGKAS" $OUT/smoke.txt || fail smoke-prep
rm -rf $OUT/ds; $PY /root/job/prep_hidalgo.py $TRS $X $OUT/ds $(nproc) 2>&1 | tee $OUT/prep_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "prep rc=$rc"
NPQ=$(find $OUT/ds -name '*.parquet' | wc -l); [ "$NPQ" -ge 1 ] || fail parquet-kosong
aws s3 sync $OUT/ds/ $S3L/prep_amith/ds_amith/ $REG --only-show-errors --exclude "ringkasan_*" || fail s3-parquet
aws s3 cp $OUT/ds/ringkasan_hidalgo.json $S3L/prep_amith/ringkasan_hidalgo.json $REG --only-show-errors
NB2=$(aws s3 ls $S3L/prep_amith/ds_amith/version=0/corpus=hidalgo/ $REG --recursive | grep -c '\.parquet$'); [ "$NB2" = "$NPQ" ] || fail "b2-parquet $NB2!=$NPQ"
echo "DONE n=$NPQ HIDALGO $(tr -d '\n ' < $OUT/ds/ringkasan_hidalgo.json | cut -c1-400) runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
say "DONE $(cat /tmp/done.txt)"; aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 cp /tmp/done.txt "$MARK/K_HIDALGO_PREP_DONE-$RUNID" $REG || fail marker
sleep 5; poweroff
