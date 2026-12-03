#!/bin/bash
# FP8-KEMAS (16 Sep 2026) — kecilkan bobot Omni bf16 → FP8 supaya paket submisi bisa DITERIMA platform.
# SEBAB: paket 71,6 GB gagal 2× di juri (`zip I/O error` / `File not found`, main.py tak pernah jalan); 9,66 GB & 19 GB berhasil.
# GOAL user 16 Sep: "cari cara agar v13 bisa dinilai papan, dan sukses".
# Tahap: unduh zip v13 dari B2 → ekstrak assets/model (59,1 GB) → hapus zip (hemat disk) → fp8_omni.py → verifikasi → unggah FP8 ke B2.
# TANPA GPU (FP8_DYNAMIC tak butuh kalibrasi/forward) → mesin CPU RAM besar, ±$0,8.
# DOKCEK: uv.lock runtime resmi → vllm 0.23.0 + compressed-tensors 0.17.0 ADA (FP8 compressed-tensors dimuat tanpa paket tambahan);
#   docs vLLM-Omni: kuantisasi di-scope ke thinker, audio encoder tetap BF16 (→ daftar ignore di fp8_omni.py).
# MUTU BELUM DIJAMIN di sini: eval dev 372 lewat vLLM WAJIB menyusul sebelum dikemas & dikirim.
# Env: RUNID, ZIP_S3, ZIP_SHA. Marker FP8_KEMAS_DONE/FAIL-<RUNID> (DONE bawa ukuran sebelum/sesudah + sha).
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=fp8_kemas; S3=s3://lomba-arsip-khafid-2026/lomba/v2
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out; K=/data/fp8
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/FP8_KEMAS_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
source /root/job/lib_job.sh
lj_mount
rm -rf $OUT; mkdir -p $OUT $K
aws s3 ls "$MARK/FP8_KEMAS_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G RAM $(free -g | awk '/Mem:/{print $7}')G" >> $LOG; sleep 120; done ) & SYNC=$!
say deps; lj_deps_dasar
# DINAMIS (praterbang K4): bila model bf16 SUDAH ada di volume (resume percobaan sebelumnya), yang masih perlu
# hanyalah keluaran FP8 ±31 GB + venv — bukan 150 GB. Gerbang statis menolak resume yang sah (insiden 1215fp).
NEED_DISK=150; [ -d /data/fp8/model_bf16 ] && NEED_DISK=45
lj_disk_gate $NEED_DISK "keluaran FP8 31 GB + venv (model bf16 $([ -d /data/fp8/model_bf16 ] && echo 'SUDAH ada di volume' || echo 'perlu diunduh 59 GB'))"
[ -x /data/venv_fp8/bin/python ] || python3 -m venv /data/venv_fp8 || fail venv
# torch DITARIK llmcompressor sendiri. Sempat kucoba memaksa roda CPU-only lewat lj_pip "torch --index-url …" —
# GAGAL, karena lj_pip memperlakukan seluruh string sebagai nama paket saat menyusun constraint (insiden 0830fp, ±$0,03).
# Roda CUDA lebih besar (±3 GB unduh) tapi jalan normal di CPU, dan FP8_DYNAMIC memang tak menyentuh GPU.
lj_pip /data/venv_fp8 "llmcompressor==0.13.0"
lj_impor /data/venv_fp8/bin/python llmcompressor
lj_impor /data/venv_fp8/bin/python compressed_tensors
/data/venv_fp8/bin/python -c "import transformers, torch, llmcompressor; print('VERSI', transformers.__version__, torch.__version__, getattr(llmcompressor, '__version__', '?'))" | tee -a $LOG
# ---- SMOKE: kuantisasi model MoE mungil (acak) lebih dulu — membuktikan llmcompressor + resep + gerbang verifikasi
# bekerja di mesin ini sebelum 60 GB dibakar selama ±1 jam. Insiden berulang kita: alat gagal di menit ke-50, bukan ke-1.
if [ ! -f $K/.smoke_ok ]; then
  say "SMOKE fp8 (model mungil)"
  /data/venv_fp8/bin/python /root/job/kemas/fp8_smoke.py /data/fp8/smoke 2>&1 | tee -a $LOG | tail -4
  grep -q "SMOKE-FP8-OK" $LOG || fail smoke-fp8
  rm -rf /data/fp8/smoke; touch $K/.smoke_ok
fi
# ---- sumber bobot: ekstrak dari zip v13 (satu-satunya salinan checkpoint gabungan yang kita punya) ----
export AWS_RETRY_MODE=adaptive AWS_MAX_ATTEMPTS=10
if [ ! -d $K/model_bf16 ]; then
  ZB=$(aws s3 ls "${ZIP_S3:?ZIP_S3 wajib}" $REG | awk '{print $3}'); [ -n "$ZB" ] || fail zip-b2-tak-ada
  # unduh tangguh BERSAMA (lib_job.sh): aws 2× lalu curl -C - yang benar-benar melanjutkan. Insiden 0910fp: 3× aws cp
  # putus di ±50 GB → job mati, padahal perbaikan resume sudah ada di job lain tapi tidak dibagikan. Kini satu fungsi.
  lj_unduh_besar "$ZIP_S3" $K/sub.zip "$ZB" $REG || fail unduh-zip
  [ "$(sha256sum $K/sub.zip | cut -d' ' -f1)" = "${ZIP_SHA:?ZIP_SHA wajib}" ] || fail sha-zip-beda
  say "sha zip COCOK; ekstrak assets/model"
  mkdir -p $K/x && ( cd $K/x && unzip -q -o $K/sub.zip 'assets/model/*' ) || fail ekstrak
  mv $K/x/assets/model $K/model_bf16 || fail pindah-model
  rm -rf $K/x $K/sub.zip; say "zip lokal dihapus (salinan tetap di B2); sisa disk $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G"
fi
BF=$(du -sb $K/model_bf16 | cut -f1); say "model bf16 $((BF/1073741824)) GB"
# ---- kuantisasi ----
# Buang keluaran percobaan SEBELUMNYA: volume dipakai ulang, dan shard lama yang tidak tertimpa akan BERCAMPUR
# dengan yang baru (mis. sisa shard bertalker dari 1245fp) → hasil campur aduk yang gerbang pun bisa salah baca.
rm -rf $K/model_fp8; say "keluaran FP8 lama dibuang (volume dipakai ulang)"
say "FP8 mulai (tanpa GPU; ±20-40 mnt)"
/data/venv_fp8/bin/python /root/job/kemas/fp8_omni.py $K/model_bf16 $K/model_fp8 2>&1 | tee -a $LOG | tail -5
# 26 Sep 10:5x INSIDEN 08dfp: proses FP8 mati di RTX PRO, tetapi grep "FP8-OK" menemukan "SMOKE-FP8-OK" (uji mungil) → DONE fp8=0GB.
# Gerbang kini: baris "] FP8-OK" dari proses UTAMA (bukan SMOKE-) + config.json ada + ukuran FP8 ≥ 40% bf16.
[ "$(grep -cE '^\[ *[0-9.]+s\] FP8-OK$' $LOG)" -ge 1 ] || fail fp8-gerbang-tak-lulus   # hitung eksplisit (grep -v pada masukan kosong berperilaku beda antar-implementasi)
[ -f $K/model_fp8/config.json ] || fail fp8-config-tak-ada
FP=$(du -sb $K/model_fp8 | cut -f1); say "model fp8 $((FP/1073741824)) GB (dari $((BF/1073741824)) GB)"
[ "$FP" -lt "$((BF * 3 / 4))" ] || fail "fp8-tidak-cukup-kecil $FP vs $BF"
[ "$FP" -gt "$((BF * 2 / 5))" ] || fail "fp8-terlalu-kecil $FP vs $BF (keluaran kosong/terpotong)"
# ---- arsip ke B2 (sumber kemasan berikutnya) ----
say "unggah model FP8 ke B2"
aws s3 sync $K/model_fp8 "$OUTS3/model_fp8" $REG --only-show-errors || fail s3-model
find $K/model_fp8 -type f -printf '%s %P\n' | sort > $OUT/isi_fp8.txt
( cd $K/model_fp8 && sha256sum config.json > $OUT/sha_config.txt ) 2>/dev/null
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$(find $K/model_fp8 -type f | wc -l) bf16=$BF fp8=$FP hemat=$((100 - FP*100/BF))% runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
aws s3 cp /tmp/done.txt "$MARK/FP8_KEMAS_DONE-$RUNID" $REG || fail s3-marker
say "DONE fp8=$((FP/1073741824))GB"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
