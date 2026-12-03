#!/bin/bash
# 21 Sep FASE-1 (instance CPU FIN-03, volume nah-kemas17): hitung sha256 zip v17x lalu jalankan serve/pra_unggah.sh
# (SRC=src_v11) DI INSTANCE — zip 26 GB tak muat di VPS. TIDAK mengunggah apa pun (fase-2 setelah izin user).
# env: VER=v17x KRUN=<RUNID krun> (wajib). Berkas pendukung di B2: v2/unggah/{src_v11.tgz,pra_unggah.sh,log_uji_<VER>.txt}
# DOKCEK: pola job sama dgn k_kemas_v2.sh (denyut S3, marker _DONE bawa hitung n=, _FAIL bawa alasan, gerbang disk).
# RESUME/skip-done: bila $LIT_DATA/out_k/cekzip.txt sudah ada (putaran sebelumnya selesai) hasilnya ditampilkan lalu keluar.
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop background loops when the job ends (the cloud VM used to power off)
VER="${VER:-v17x}"; KRUN="${KRUN:?KRUN wajib}"; SRCP="${SRC_PAKET:-src_v11}"   # 21 Sep: v19 = src_v12
B2=""   # bucket = local folder $LIT_STORE (lit_s3)
S3V2=$LIT_STORE/lomba/nah/v2; MARK=$S3V2/markers; LOGF=$LIT_DATA/logs/cek_zip_v17_${RUNID:?RUNID wajib}.out; OUTK=$LIT_DATA/out_k
say(){ echo "[$(date -u +%H:%M:%S)] cekzip $*" | tee -a $LOGF; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/fail_$RUNID.txt "$MARK/K_CEKZIP_FAIL-$RUNID" $B2; lit_s3 cp $LIT_DATA/tmp/fail_$RUNID.txt "$MARK/CEK_ZIP_V17_FAIL-$RUNID" $B2; lit_s3 cp $LOGF "$S3V2/k_kemas_v2/$RUNID/job.out" $B2; exit 1; }
mkdir -p $OUTK
( while true; do lit_s3 cp $LOGF "$S3V2/k_kemas_v2/$RUNID/job.out" $B2 >/dev/null 2>&1; lit_s3 cp $LOGF "$S3V2/cek_zip_v17/$RUNID/job.out" $B2 >/dev/null 2>&1; lit_s3 sync $OUTK "$S3V2/k_kemas_v2/$RUNID/out" $B2 --only-show-errors >/dev/null 2>&1; sleep 120; done ) &
SYNC=$!
say "deps: bash/python3 dipakai"
lit_need unzip sha256sum   # checked, not installed
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "${AVAIL:-0}" -ge 5 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<5G"
say "folder kerja $LIT_DATA, sisa ${AVAIL}G (min 5G, PHASE=cekzip)"
ZIP=$LIT_DATA/zip/submission_nah_${VER}.zip
[ -f "$ZIP" ] || { say "zip tak ada di volume → unduh dari B2 kemas/$VER (1 Okt: volume kemas boleh sudah dihapus)"; mkdir -p $LIT_DATA/zip; lit_s3 cp $LIT_STORE/lomba/nah/kemas/$VER/submission_nah_${VER}.zip "$ZIP" $B2 --only-show-errors || fail zip-hilang; }
if [ -f $OUTK/cekzip.txt ]; then say "RESUME/skip-done: $OUTK/cekzip.txt sudah ada"; sed -n '1,5p' $OUTK/cekzip.txt; fi
say "SMOKE: baca anggota kecil zip"
unzip -p "$ZIP" main.py 2>/dev/null | head -c 60 | grep -q 'wrapper' || { unzip -p "$ZIP" main.py 2>/dev/null | head -c 60; say "PERINGATAN: main.py awal tak seperti pembungkus"; }
T=$LIT_DATA/cekzip_track; mkdir -p $T/jobs/ft_omni $T/serve $T/jobs/kemas_v2/out_run${VER}_$KRUN   # work copy of the repo layout pra_unggah.sh expects (was a fixed home-directory checkout on the cloud VM)
lit_s3 cp $S3V2/unggah/$SRCP.tgz $LIT_DATA/tmp/$SRCP.tgz $B2 --only-show-errors || fail unduh-src
tar xzf $LIT_DATA/tmp/$SRCP.tgz -C $T/jobs/ft_omni || fail untar-src
lit_s3 cp $S3V2/unggah/pra_unggah.sh $T/serve/pra_unggah.sh $B2 --only-show-errors || fail unduh-pra
lit_s3 cp $S3V2/unggah/log_uji_${VER}.txt $T/jobs/kemas_v2/log_uji_${VER}.txt $B2 --only-show-errors || fail unduh-loguji
lit_s3 sync $S3V2/k_kemas_v2/$KRUN/out/ $T/jobs/kemas_v2/out_run${VER}_$KRUN/ $B2 --only-show-errors || fail unduh-out
SHA=$(sha256sum "$ZIP" | cut -c1-16); say "SHA256-16 $SHA ukuran $(stat -c %s $ZIP) B"
grep -q "$SHA" $T/jobs/kemas_v2/log_uji_${VER}.txt && say "sha cocok dgn marker pack" || say "PERINGATAN: sha TIDAK ada di log pack — pra_unggah akan menolak"
cd $T && SRC=$SRCP UJI_DIR=$T/jobs/kemas_v2/out_run${VER}_$KRUN LOG_UJI=$T/jobs/kemas_v2/log_uji_${VER}.txt SHA_PRAHITUNG=$SHA bash $T/serve/pra_unggah.sh "$ZIP" "$SHA" 2>&1 | tee -a $LOGF $OUTK/cekzip.txt
RC=${PIPESTATUS[0]}
NR=$(grep -c . $OUTK/cekzip.txt)
say "HASIL-PRA-UNGGAH rc=$RC (0=BOLEH UNGGAH) SHA=$SHA"
kill $SYNC 2>/dev/null; lit_s3 sync $OUTK "$S3V2/k_kemas_v2/$RUNID/out" $B2 --only-show-errors
echo "cekzip n=$NR rc=$RC sha=$SHA ver=$VER krun=$KRUN $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done_$RUNID.txt
lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/K_CEKZIP_DONE-$RUNID" $B2 || fail s3-marker; lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/CEK_ZIP_V17_DONE-$RUNID" $B2   # 25 Sep: marker nama-job (peluncur memantau CEK_ZIP_V17_*; tanpa ini MATI-BISU palsu)
lit_s3 cp $LOGF "$S3V2/k_kemas_v2/$RUNID/job.out" $B2
exit 0
