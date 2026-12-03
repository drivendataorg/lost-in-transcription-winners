#!/bin/bash
# K_ZACA_PREP (30 Sep, v31): Zacatlán-Tepetzintla ASR (MDC cmls27zfd0043ma07mxvsz8zg, lisensi lomba Amith) → arsip mentah B2 + TSV B2
# + parquet ds_campur (corpus=zaca, teks MENTAH) → B2 lomba/prep_amith/ds_amith/. CPU saja. URL presigned MDC di /root/job/zaca_url.txt.
# DOKCEK: kerangka volume/marker/denyut = jobs/vox_nah/k_vc_nah.sh; parquet = jobs/ft_omni/prep_cv27.py (format CV, skema ds_campur).
set -u; export DEBIAN_FRONTEND=noninteractive
RUNID="${RUNID:?RUNID wajib}"; NAME=k_zaca_prep; S3=s3://lomba-arsip-khafid-2026/lomba/nah; S3V2=$S3/v2; S3L=s3://lomba-arsip-khafid-2026/lomba; MARK=$S3V2/markers; OUTS3=$S3V2/$NAME/$RUNID
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"; LOG=/root/job/job.out; OUT=/data/out_zaca; PY=/data/venv_zaca/bin/python
SHA=64fadc8f35037308370dd45c4ef97fcb678811fe26f65b6e39a84abecafb3a56; TGZ=/data/zaca/zacatlan_asr.tar.gz; ARS=$S3/eks/amith/zaca
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/K_ZACA_PREP_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
command -v aws >/dev/null || fail awscli
aws s3 ls "$MARK/K_ZACA_PREP_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "sudah DONE (skip-done)"; exit 0; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-volume; blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount; mkdir -p $OUT /data/zaca
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 15 ] || fail=disk fail "disk /data ${AVAIL}G<15G"; say "volume $DEV di /data, sisa ${AVAIL}G"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "ds/*"; sleep 90; done ) &
say deps
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y python3-venv libsndfile1 ffmpeg curl >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done; [ "$ok" = 1 ] || fail apt
if [ ! -f /data/venv_zaca/.ok ]; then rm -rf /data/venv_zaca; python3 -m venv /data/venv_zaca || fail venv; $PY -m pip -q install --upgrade pip || fail pip-up
  $PY -m pip -q install soundfile numpy pyarrow || fail pip-deps; touch /data/venv_zaca/.ok; fi
# 1) unduh + verifikasi keutuhan. 30 Sep 23:06: field 'checksum' MDC (64fadc8f…) ≠ sha256 berkas yang dilayani (82c211ad…) padahal
#    ukuran = sizeBytes MDC persis (Content-Range …/828349458) → gerbang = ukuran persis + gzip -t + tar tzf penuh; kedua sha DICATAT di marker.
UKZ=828349458
if [ "$(stat -c %s $TGZ 2>/dev/null)" != "$UKZ" ] || ! gzip -t $TGZ 2>/dev/null; then
  [ -s /root/job/zaca_url.txt ] || fail url-tiada
  say "unduh arsip Zacatlán ASR (828 MB)"; curl -sS -L --retry 5 --retry-delay 10 -o $TGZ "$(cat /root/job/zaca_url.txt)" || fail curl
fi
[ "$(stat -c %s $TGZ)" = "$UKZ" ] || fail "ukuran $(stat -c %s $TGZ)!=$UKZ"; gzip -t $TGZ || fail gzip-rusak; NTAR=$(tar tzf $TGZ | wc -l) || fail tar-daftar
GOT=$(sha256sum $TGZ | cut -d' ' -f1); say "UTUH ukuran=$UKZ gzip-t OK tar-entri=$NTAR sha256=$GOT (field checksum MDC=$SHA, beda)"
# 2) arsip mentah → B2 (TIDAK diterbitkan; salinan kerja pribadi)
aws s3 ls $ARS/zacatlan_asr.tar.gz $REG >/dev/null 2>&1 || aws s3 cp $TGZ $ARS/zacatlan_asr.tar.gz $REG --only-show-errors || fail s3-arsip
# 3) ekstrak + TSV & berkas teks kecil → B2 (untuk profil ejaan di VPS)
X=/data/zaca/x; if [ ! -f $X/.ok ]; then rm -rf $X; mkdir -p $X; tar xzf $TGZ -C $X || fail tar; touch $X/.ok; fi
say "isi arsip: $(find $X -type f | wc -l) berkas; ekstensi: $(find $X -type f | sed 's/.*\.//' | sort | uniq -c | sort -rn | head -6 | tr '\n' ' ')"
find $X -type f \( -name '*.tsv' -o -name '*.txt' -o -name '*.md' -o -name '*.json' -o -name '*.csv' \) -size -50M -print0 | while IFS= read -r -d '' f; do aws s3 cp "$f" "$ARS/teks/${f#$X/}" $REG --only-show-errors || exit 1; done || fail s3-teks
# 4) SMOKE (20 klip) lalu parquet penuh
say SMOKE; rm -rf $OUT/smoke; $PY /root/job/prep_zaca.py $X $OUT/smoke 2 20 2>&1 | tail -3 | tee $OUT/smoke.txt; grep -q "RINGKAS" $OUT/smoke.txt || fail smoke-prep
rm -rf $OUT/ds; $PY /root/job/prep_zaca.py $X $OUT/ds $(nproc) 2>&1 | tee $OUT/prep_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "prep rc=$rc"
NPQ=$(find $OUT/ds -name '*.parquet' | wc -l); [ "$NPQ" -ge 1 ] || fail parquet-kosong
aws s3 sync $OUT/ds/ $S3L/prep_amith/ds_amith/ $REG --only-show-errors || fail s3-parquet
NB2=$(aws s3 ls $S3L/prep_amith/ds_amith/version=0/corpus=zaca/ $REG --recursive | grep -c '\.parquet$'); [ "$NB2" = "$NPQ" ] || fail "b2-parquet $NB2!=$NPQ"
aws s3 cp $OUT/prep_stdout.txt "$OUTS3/prep_stdout.txt" $REG --only-show-errors
say "DONE n=$NPQ parquet (B2 $NB2) $(cat $OUT/ds/ringkasan_zaca.json | tr -d '\n ' | cut -c1-300)"
echo "ZACA n=$NPQ sha256=$GOT mdc_checksum=$SHA $(tr -d '\n ' < $OUT/ds/ringkasan_zaca.json | cut -c1-400) runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 cp /tmp/done.txt "$MARK/K_ZACA_PREP_DONE-$RUNID" $REG || fail marker
sleep 5; poweroff
