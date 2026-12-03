#!/bin/bash
# UNGGAH-SMOKE (15 Sep 2026 22:10 WIB) — unggah zip v13 ke platform lomba sbg SMOKE TEST dari mesin CPU Verda. Perintah user 21:40 "ok unggah" + 22:05 (ditegaskan ulang).
# Tujuan: bukti di A100 juri ASLI bahwa zip 71,6 GB diterima, unzip + muat 2 model muat, main.py menulis CSV (smoke 5 klip; skor smoke diabaikan, staf 12 Sep).
# HANYA SMOKE: unggah/unggah_platform.py menolak mode lain (assert teruji) — submisi normal wajib izin terpisah & dijalankan manual.
# DOKCEK: cara sesi Nahuatl (track-nahuatl/JURNAL.md 14–15 Sep: CPU on-demand FIN-03, zip B2 → unggah playwright 19 GB ±24–47 mnt, "pending 0% uuid=None" setelah 98% = normal);
#   unggah.py jv (serve/vnc; smoke v5/v7 lulus) disalin ke unggah/unggah_platform.py (CH_PATH/STATE_JSON/BATAS_JAM dari env); tukar kode = blok k1_kemas.sh 116–131 (teruji 2010k1).
# Env: RUNID, ZIP_S3, MAINPY, STATE_S3 (sesi login; dihapus dari B2 segera setelah disalin, dihapus dari volume setelah unggah/gagal), CATATAN.
# Marker UNGGAH_SMOKE_DONE/FAIL-<RUNID> (DONE bawa n=baris smoke baru + sha zip). RESUME: zip lokal = ukuran B2 → tak diunduh ulang; skip-done bila marker DONE ada.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=unggah_smoke; S3=s3://lomba-arsip-khafid-2026/lomba/v2
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out; K=/data/unggah; RAH=/data/rahasia
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
hapus_rahasia(){ rm -rf $RAH 2>/dev/null; aws s3 rm "${STATE_S3:-s3://x/none}" $REG >/dev/null 2>&1; }
fail(){ say "FAIL alasan=$1"; hapus_rahasia; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/UNGGAH_SMOKE_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
source /root/job/lib_job.sh
lj_mount
mkdir -p $OUT $K $RAH; chmod 700 $RAH
aws s3 ls "$MARK/UNGGAH_SMOKE_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done: marker DONE sudah ada"; hapus_rahasia; poweroff; exit 0; }
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
if [ ! -s $RAH/state.json ]; then aws s3 cp "${STATE_S3:?STATE_S3 wajib}" $RAH/state.json $REG --only-show-errors || fail state-s3; fi
chmod 600 $RAH/state.json; aws s3 rm "$STATE_S3" $REG >/dev/null 2>&1; say "sesi login di volume; salinan B2 dihapus"
say deps; lj_deps_dasar
[ -x /data/venv_pw/bin/python ] || python3 -m venv /data/venv_pw || fail venv
lj_pip /data/venv_pw "playwright==1.62.0"
/data/venv_pw/bin/python -m playwright install --with-deps chromium >> $LOG 2>&1 || fail deps-chromium
lj_impor /data/venv_pw/bin/python playwright.sync_api
NEED=160; [ -f $K/submission_v2.zip ] && NEED=80; lj_disk_gate $NEED "zip 71,6 GB + salinan sementara saat zip menukar kode"
ZB=$(aws s3 ls "${ZIP_S3:?ZIP_S3 wajib}" $REG | awk '{print $3}'); [ -n "$ZB" ] || fail zip-b2-tak-ada
if [ -f $K/submission_v2.zip ] && [ ! -f $K/.ditambal ] && [ "$(stat -c %s $K/submission_v2.zip)" != "$ZB" ]; then say "zip lokal ≠ B2 $ZB → unduh ulang"; rm -f $K/submission_v2.zip; fi
if [ ! -f $K/submission_v2.zip ]; then say "unduh zip dari B2: $ZIP_S3"; aws s3 cp "$ZIP_S3" $K/submission_v2.zip $REG --only-show-errors || fail unduh-zip; rm -f $K/.ditambal; fi
if [ ! -f $K/.ditambal ]; then
  T=/tmp/patch_kode; rm -rf $T; mkdir -p $T
  cp /root/job/kemas/${MAINPY:?MAINPY wajib} $T/main.py && cp /root/job/kemas/lib_segmen.py $T/lib_segmen.py && cp /root/job/latih/lib_teks.py $T/lib_teks.py || fail salin-kode
  [ -f /root/job/kemas/LICENSE ] || fail license-hilang; cp /root/job/kemas/LICENSE $T/LICENSE
  say "tukar kode di dalam zip: main.py $(sha256sum $T/main.py | cut -c1-12) + lib_segmen + lib_teks + LICENSE"
  ( cd $T && zip -q $K/submission_v2.zip main.py lib_segmen.py lib_teks.py LICENSE ) || fail patch-kode
  unzip -p $K/submission_v2.zip LICENSE | grep -q "Mozilla Public License Version 2.0" || fail patch-license-verifikasi
  [ "$(unzip -p $K/submission_v2.zip main.py | sha256sum | cut -c1-12)" = "$(sha256sum $T/main.py | cut -c1-12)" ] || fail patch-kode-verifikasi
  touch $K/.ditambal
fi
MSHA=$(unzip -p $K/submission_v2.zip main.py | sha256sum | cut -c1-12)
unzip -l $K/submission_v2.zip > $OUT/isi_zip.txt || fail zip-rusak
grep -q "assets/model/" $OUT/isi_zip.txt && grep -q "assets/model_qwen/" $OUT/isi_zip.txt && grep -q "assets/model_qwen_pod/" $OUT/isi_zip.txt || fail zip-tanpa-aset-v13
ZSHA=$(sha256sum $K/submission_v2.zip | cut -d' ' -f1); ZSZ=$(stat -c %s $K/submission_v2.zip)
echo "zip=$ZSZ sha256=$ZSHA main=$MSHA mainpy=$MAINPY" | tee $OUT/zip.txt
cd /root/job/unggah
STATE_JSON=$RAH/state.json timeout 300 /data/venv_pw/bin/python status_platform.py > $OUT/status_sebelum.txt 2>&1 || fail sesi-login-status
grep -q SESI-HILANG $OUT/status_sebelum.txt && fail sesi-login-hilang
N0=$(grep -c '^ROW' $OUT/status_sebelum.txt); say "SMOKE alat lulus: sesi sah, $N0 baris submisi terlihat"
say "UNGGAH SMOKE mulai ($ZSZ B)"
STATE_JSON=$RAH/state.json BATAS_JAM=5.5 /data/venv_pw/bin/python unggah_platform.py $K/submission_v2.zip smoke "${CATATAN:-v13 SMOKE} main $MSHA" > $OUT/unggah.txt 2>&1; RC=$?
tail -5 $OUT/unggah.txt
[ $RC = 0 ] || fail "unggah-rc=$RC"
sleep 60
STATE_JSON=$RAH/state.json timeout 300 /data/venv_pw/bin/python status_platform.py > $OUT/status_sesudah.txt 2>&1 || fail status-sesudah
N1=$(grep -c '^ROW' $OUT/status_sesudah.txt); grep '^ROW' $OUT/status_sesudah.txt | grep -F "main $MSHA" > $OUT/baris_baru.txt
NB=$(wc -l < $OUT/baris_baru.txt); say "baris sebelum $N0 · sesudah $N1 · baris dgn catatan main $MSHA: $NB"
[ "$NB" -ge 1 ] || fail "baris-smoke-tak-terlihat N0=$N0 N1=$N1"
hapus_rahasia; say "sesi login dihapus dari volume"
aws s3 cp $K/submission_v2.zip "$OUTS3/submission_v2.zip" $REG --only-show-errors || fail s3-zip
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$NB zip=$ZSZ sha256=$ZSHA main=$MSHA runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
aws s3 cp /tmp/done.txt "$MARK/UNGGAH_SMOKE_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NB sha=$ZSHA"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
