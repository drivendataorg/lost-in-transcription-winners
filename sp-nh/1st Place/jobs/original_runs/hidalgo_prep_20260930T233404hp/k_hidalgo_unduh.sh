#!/bin/bash
# K_HIDALGO_UNDUH (30 Sep, perintah v31 B1b): zip audio Western Huasteca/Hidalgo (nhw) dari server Amith (lisensi lomba Amith 30 Sep)
# → volume → uji integritas CRC (unzip -t) → B2 lomba/nah/eks/amith/hidalgo/ (arsip kerja PRIBADI, TIDAK diterbitkan). Tanpa transkripsi → TIDAK dilatih.
# DOKCEK: kerangka = jobs/amith/k_zaca_prep.sh; aria2c -x8 (server mendukung Range, dicek jv lewat HTTP range 30 Sep).
set -u; export DEBIAN_FRONTEND=noninteractive
RUNID="${RUNID:?RUNID wajib}"; NAME=k_hidalgo_unduh; S3=s3://lomba-arsip-khafid-2026/lomba/nah; S3V2=$S3/v2; MARK=$S3V2/markers; OUTS3=$S3V2/$NAME/$RUNID
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"; LOG=/root/job/job.out; OUT=/data/out_hid
URL=http://www.balsas-nahuatl.org/MDC-challenge/Western-Huasteca-Nahuatl-audios.zip; UK=61504920688; Z=/data/hid/Western-Huasteca-Nahuatl-audios.zip; ARS=$S3/eks/amith/hidalgo
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/K_HIDALGO_UNDUH_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
command -v aws >/dev/null || fail awscli
aws s3 ls "$MARK/K_HIDALGO_UNDUH_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "sudah DONE (skip-done)"; exit 0; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-volume; blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount; mkdir -p $OUT /data/hid
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 70 ] || fail=disk fail "disk /data ${AVAIL}G<70G"; say "volume $DEV di /data, sisa ${AVAIL}G"
( while true; do echo "DENYUT $(date -u +%T) zip $(stat -c %s $Z 2>/dev/null || echo 0)/$UK B" >> $LOG; aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
say deps
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y aria2 unzip curl >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done; [ "$ok" = 1 ] || fail apt
# SMOKE: server menjawab Range & ukuran sama dgn catatan jv
H=$(curl -sI -m 30 -r 0-0 "$URL"); echo "$H" | head -8 > $OUT/smoke_head.txt; say "SMOKE $(echo "$H" | grep -iE '^HTTP|content-range|last-modified' | tr -d '\r' | tr '\n' ' ')"
echo "$H" | grep -qiE "content-range: bytes 0-0/$UK" || fail "smoke-ukur-beda"
# unduh (resume: aria2c -c melanjutkan berkas parsial)
T0=$(date +%s); aria2c -c -x 8 -s 8 -k 64M --file-allocation=none --summary-interval=300 --console-log-level=warn -d /data/hid -o Western-Huasteca-Nahuatl-audios.zip "$URL" >> $OUT/aria2.txt 2>&1 || fail aria2
[ "$(stat -c %s $Z)" = "$UK" ] || fail "ukuran $(stat -c %s $Z)!=$UK"; DT=$(( $(date +%s) - T0 )); say "unduh selesai ${DT}s ($(( UK / 1048576 / (DT>0?DT:1) )) MiB/s)"
# integritas: CRC seluruh entri
unzip -tqq $Z > $OUT/unzip_t.txt 2>&1; rc=$?; say "unzip -t rc=$rc $(tail -2 $OUT/unzip_t.txt | tr '\n' ' ')"; [ "$rc" = 0 ] || fail "crc rc=$rc"
unzip -Z1 $Z > $OUT/daftar.txt || fail daftar; N=$(wc -l < $OUT/daftar.txt); NW=$(grep -ci '\.wav$' $OUT/daftar.txt)
sha256sum $Z | cut -d' ' -f1 > $OUT/sha256.txt; say "entri $N (wav $NW) sha256 $(cat $OUT/sha256.txt)"
aws s3 ls $ARS/Western-Huasteca-Nahuatl-audios.zip $REG >/dev/null 2>&1 || aws s3 cp $Z $ARS/Western-Huasteca-Nahuatl-audios.zip $REG --only-show-errors || fail s3-zip
B=$(aws s3 ls $ARS/Western-Huasteca-Nahuatl-audios.zip $REG | awk '{print $3}'); [ "$B" = "$UK" ] || fail "b2-ukuran $B"
aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors
echo "HIDALGO n=$N wav=$NW crc=OK ukuran=$UK sha256=$(cat $OUT/sha256.txt) unduh_s=$DT runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
say "DONE n=$N"; aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 cp /tmp/done.txt "$MARK/K_HIDALGO_UNDUH_DONE-$RUNID" $REG || fail marker
sleep 5; poweroff
