#!/bin/bash
# 21 Sep FASE-1 (instance CPU FIN-03, volume nah-kemas17): hitung sha256 zip v17x lalu jalankan serve/pra_unggah.sh
# (SRC=src_v11) DI INSTANCE — zip 26 GB tak muat di VPS. TIDAK mengunggah apa pun (fase-2 setelah izin user).
# env: VER=v17x KRUN=<RUNID krun> (wajib). Berkas pendukung di B2: v2/unggah/{src_v11.tgz,pra_unggah.sh,log_uji_<VER>.txt}
# DOKCEK: pola job sama dgn k_kemas_v2.sh (denyut S3, marker _DONE bawa hitung n=, _FAIL bawa alasan, poweroff, gerbang disk).
# RESUME/skip-done: bila /data/out_k/cekzip.txt sudah ada (putaran sebelumnya selesai) hasilnya ditampilkan lalu keluar.
set -u
VER="${VER:-v17x}"; KRUN="${KRUN:?KRUN wajib}"; SRCP="${SRC_PAKET:-src_v11}"   # 21 Sep: v19 = src_v12
B2="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
S3V2=s3://lomba-arsip-khafid-2026/lomba/nah/v2; MARK=$S3V2/markers; LOGF=/root/job/job.out; OUTK=/data/out_k
say(){ echo "[$(date -u +%H:%M:%S)] cekzip $*" | tee -a $LOGF; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/K_CEKZIP_FAIL-$RUNID" $B2; aws s3 cp /tmp/fail.txt "$MARK/CEK_ZIP_V17_FAIL-$RUNID" $B2; aws s3 cp $LOGF "$S3V2/k_kemas_v2/$RUNID/job.out" $B2; sleep 5; poweroff; exit 1; }
mkdir -p $OUTK
( while true; do aws s3 cp $LOGF "$S3V2/k_kemas_v2/$RUNID/job.out" $B2 >/dev/null 2>&1; aws s3 cp $LOGF "$S3V2/cek_zip_v17/$RUNID/job.out" $B2 >/dev/null 2>&1; aws s3 sync $OUTK "$S3V2/k_kemas_v2/$RUNID/out" $B2 --only-show-errors >/dev/null 2>&1; sleep 120; done ) &
SYNC=$!
say "deps: bash/awscli/python3 dipakai"
# 21 Sep: WAJIB mount volume data (pola sama k_kemas_v2.sh) — tanpa ini /data = disk OS kosong → 'zip-hilang' palsu
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-volume
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
command -v unzip >/dev/null || { apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq unzip >/dev/null 2>&1 || fail unzip; }
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "${AVAIL:-0}" -ge 5 ] || fail=disk fail "disk /data ${AVAIL}G<5G"
say "volume $DEV di /data, sisa ${AVAIL}G (min 5G, PHASE=cekzip)"
ZIP=/data/zip/submission_nah_${VER}.zip
[ -f "$ZIP" ] || fail zip-hilang
if [ -f $OUTK/cekzip.txt ]; then say "RESUME/skip-done: $OUTK/cekzip.txt sudah ada"; sed -n '1,5p' $OUTK/cekzip.txt; fi
say "SMOKE: baca anggota kecil zip"
unzip -p "$ZIP" main.py 2>/dev/null | head -c 60 | grep -q 'wrapper' || { unzip -p "$ZIP" main.py 2>/dev/null | head -c 60; say "PERINGATAN: main.py awal tak seperti pembungkus"; }
T=/home/ubuntu/track-nahuatl; mkdir -p $T/jobs/ft_omni $T/serve $T/jobs/kemas_v2/out_run${VER}_$KRUN
aws s3 cp $S3V2/unggah/$SRCP.tgz /tmp/$SRCP.tgz $B2 --only-show-errors || fail unduh-src
tar xzf /tmp/$SRCP.tgz -C $T/jobs/ft_omni || fail untar-src
aws s3 cp $S3V2/unggah/pra_unggah.sh $T/serve/pra_unggah.sh $B2 --only-show-errors || fail unduh-pra
aws s3 cp $S3V2/unggah/log_uji_${VER}.txt $T/jobs/kemas_v2/log_uji_${VER}.txt $B2 --only-show-errors || fail unduh-loguji
aws s3 sync $S3V2/k_kemas_v2/$KRUN/out/ $T/jobs/kemas_v2/out_run${VER}_$KRUN/ $B2 --only-show-errors || fail unduh-out
SHA=$(sha256sum "$ZIP" | cut -c1-16); say "SHA256-16 $SHA ukuran $(stat -c %s $ZIP) B"
grep -q "$SHA" $T/jobs/kemas_v2/log_uji_${VER}.txt && say "sha cocok dgn marker pack" || say "PERINGATAN: sha TIDAK ada di log pack — pra_unggah akan menolak"
cd $T && SRC=$SRCP UJI_DIR=$T/jobs/kemas_v2/out_run${VER}_$KRUN LOG_UJI=$T/jobs/kemas_v2/log_uji_${VER}.txt SHA_PRAHITUNG=$SHA bash $T/serve/pra_unggah.sh "$ZIP" "$SHA" 2>&1 | tee -a $LOGF $OUTK/cekzip.txt
RC=${PIPESTATUS[0]}
NR=$(grep -c . $OUTK/cekzip.txt)
say "HASIL-PRA-UNGGAH rc=$RC (0=BOLEH UNGGAH) SHA=$SHA"
kill $SYNC 2>/dev/null; aws s3 sync $OUTK "$S3V2/k_kemas_v2/$RUNID/out" $B2 --only-show-errors
echo "cekzip n=$NR rc=$RC sha=$SHA ver=$VER krun=$KRUN $(date -u +%FT%TZ)" > /tmp/done.txt
aws s3 cp /tmp/done.txt "$MARK/K_CEKZIP_DONE-$RUNID" $B2 || fail s3-marker; aws s3 cp /tmp/done.txt "$MARK/CEK_ZIP_V17_DONE-$RUNID" $B2   # 25 Sep: marker nama-job (peluncur memantau CEK_ZIP_V17_*; tanpa ini MATI-BISU palsu)
aws s3 cp $LOGF "$S3V2/k_kemas_v2/$RUNID/job.out" $B2
sleep 5; poweroff
