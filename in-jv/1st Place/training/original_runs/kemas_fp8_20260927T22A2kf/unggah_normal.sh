#!/bin/bash
# UNGGAH-NORMAL (16 Sep 2026 07:10 WIB) — kirim v13 ke papan sbg SUBMISI NORMAL dari mesin CPU Verda.
# IZIN user 16 Sep 07:05 WIB: "pasang pemantau kuota submisi normal, jika sudah ter reset maka kirim v13 sebagai submisi
#   normal, kawal sampai selesai dan kirim hasil wer papan ke saya lewat popup". Jatah saat diluncurkan: 2 of 3 terpakai (1 tersisa).
# BEDA dgn unggah_smoke.sh: (1) mode normal + IZIN_SUBMISI_NORMAL (gerbang di unggah_platform.py); (2) zip TIDAK ditambal lagi —
#   yang dikirim adalah arsip PERSIS yang sudah diunggah sbg smoke (sha 70674c55…, main c7a8eead022c), jadi tak ada risiko kode berubah;
#   sha diverifikasi sebelum unggah (gagal-nyaring bila beda). Butuh ±80 GB disk, bukan 160.
# DOKCEK (16 Sep, dibaca sebelum menulis): (a) track-nahuatl/serve/pra_unggah.sh — gerbang 25 butir sebelum unggah; butir "zip yang diuji
#   resmi = sha ini" diadopsi jadi gerbang KODE di bawah (sha per-berkas, bukan sha zip, karena `zip -q` mengubah timestamp entri).
#   (b) track-nahuatl/JURNAL.md 15 Sep 19:12 — "Cancel current code job" → satu code job aktif per peserta → gerbang AKT di bawah;
#   21:23 — unggah normal v16 dari CPU FIN-03 on-demand berhasil (1.421 dtk utk 19 GB ≈ 13 MB/dtk → 71,6 GB ≈ 92 mnt, BATAS_JAM 5,5 cukup);
#   06:05 — pola "pending 0% uuid=None" setelah 98% adalah NORMAL, bukan gagal; job gagal TIDAK memakan jatah (boleh kirim ulang).
#   (c) docs/mdc/format-kode.txt:150 — smoke ≤1 mnt (sebab id-1826 gagal); submisi normal batas 2 jam, itulah jalur yang dipakai di sini.
# Env: RUNID, ZIP_S3, ZIP_SHA (wajib, diverifikasi), STATE_S3 (sesi login; dihapus dari B2 setelah disalin & dari volume setelah selesai), CATATAN.
# Marker UNGGAH_NORMAL_DONE/FAIL-<RUNID>. RESUME: zip lokal seukuran B2 → tak diunduh ulang; marker DONE ada → skip.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=unggah_normal; S3=s3://lomba-arsip-khafid-2026/lomba/v2
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out; K=/data/unggah; RAH=/data/rahasia
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
hapus_rahasia(){ rm -rf $RAH 2>/dev/null; aws s3 rm "${STATE_S3:-s3://x/none}" $REG >/dev/null 2>&1; }
fail(){ say "FAIL alasan=$1"; hapus_rahasia; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/UNGGAH_NORMAL_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
source /root/job/lib_job.sh
lj_mount
# Bersihkan keluaran run SEBELUMNYA yang tertinggal di volume (16 Sep): volume dipakai ulang antar-percobaan, dan out/ lama
# ikut tersalin ke prefix B2 run baru → aku sempat membaca "UNGGAH-SELESAI" milik run lama sebagai kemajuan run baru.
# Hasil basi yang menyamar sebagai hasil baru adalah jebakan diagnosis, bukan sekadar berantakan.
rm -rf $OUT; mkdir -p $OUT $K $RAH; chmod 700 $RAH
aws s3 ls "$MARK/UNGGAH_NORMAL_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done: marker DONE sudah ada"; hapus_rahasia; poweroff; exit 0; }
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
if [ ! -s $RAH/state.json ]; then aws s3 cp "${STATE_S3:?STATE_S3 wajib}" $RAH/state.json $REG --only-show-errors || fail state-s3; fi
chmod 600 $RAH/state.json; aws s3 rm "$STATE_S3" $REG >/dev/null 2>&1; say "sesi login di volume; salinan B2 dihapus"
say deps; lj_deps_dasar
[ -x /data/venv_pw/bin/python ] || python3 -m venv /data/venv_pw || fail venv
lj_pip /data/venv_pw "playwright==1.62.0"
/data/venv_pw/bin/python -m playwright install --with-deps chromium >> $LOG 2>&1 || fail deps-chromium
lj_impor /data/venv_pw/bin/python playwright.sync_api
NEED=85; [ -f $K/submission_v2.zip ] && NEED=10; lj_disk_gate $NEED "zip 71,6 GB (tanpa tambal: tak butuh salinan kedua)"
ZB=$(aws s3 ls "${ZIP_S3:?ZIP_S3 wajib}" $REG | awk '{print $3}'); [ -n "$ZB" ] || fail zip-b2-tak-ada
# UNDUH TANGGUH (16 Sep, insiden 0020un): `aws s3 cp` tunggal PUTUS di 17 GB dari 71,6 GB ("Connection broken: IncompleteRead")
#   → seluruh job gagal & instance dimatikan. 71,6 GB terlalu besar untuk bergantung pada satu percobaan.
#   Jalur 1-2 = aws s3 cp (multipart paralel, cepat) dgn retry botocore dinaikkan; parsialnya TIDAK bisa dilanjutkan
#   (multipart menulis ke offset acak → bisa berlubang), jadi tiap percobaan mulai bersih.
#   Jalur 3+ = curl -C - atas presigned URL (sekuensial → byte 0..N dijamin sah → resume antar percobaan benar-benar aman).
#   Yang menggerbang kebenaran tetap sha256 di bawah, bukan jalur mana yang dipakai.
lj_unduh_besar "$ZIP_S3" $K/submission_v2.zip "$ZB" $REG || fail unduh-zip   # jalur tangguh bersama (lib_job.sh)
# GERBANG ISI: yang dikirim WAJIB byte-identik dgn zip yang sudah lolos uji A100 + smoke platform.
say "verifikasi sha256 zip (±6 mnt utk 71,6 GB)"
ZSHA=$(sha256sum $K/submission_v2.zip | cut -d' ' -f1); ZSZ=$(stat -c %s $K/submission_v2.zip)
[ "$ZSHA" = "${ZIP_SHA:?ZIP_SHA wajib}" ] || fail "sha-zip-beda diharap=${ZIP_SHA:0:12} dapat=${ZSHA:0:12}"
say "sha COCOK ${ZSHA:0:12} · $ZSZ B"
unzip -l $K/submission_v2.zip > $OUT/isi_zip.txt || fail zip-rusak
grep -q "assets/model/" $OUT/isi_zip.txt && grep -q "assets/model_qwen/" $OUT/isi_zip.txt && grep -q "assets/model_qwen_pod/" $OUT/isi_zip.txt || fail zip-tanpa-aset-v13
unzip -p $K/submission_v2.zip LICENSE | grep -q "Mozilla Public License Version 2.0" || fail license-mpl-hilang
# GERBANG KODE (pelajaran pra_unggah.sh Nahuatl butir "zip yang diuji resmi = sha ini"): sha256 SELURUH zip berbeda antara
# zip yang diuji A100 (2d8d6944…) dan zip ini (70674c55…) hanya karena timestamp entri `zip -q` saat menambal; yang menentukan
# hasil adalah KODE + ASET. Jadi yang digerbang = sha tiap berkas kode, harus sama dgn yang lulus k1 2310k1 DAN dgn repo git.
MSHA=$(unzip -p $K/submission_v2.zip main.py | sha256sum | cut -c1-12)
SSHA=$(unzip -p $K/submission_v2.zip lib_segmen.py | sha256sum | cut -c1-12)
TSHA=$(unzip -p $K/submission_v2.zip lib_teks.py | sha256sum | cut -c1-12)
# 19 Sep 07:30: sha main DULU di-hardcode v13 (c7a8eead022c) → kiriman v14 0710k7 FAIL main.py-beda. Kini WAJIB dari env (= main yang lulus k1 paket itu).
[ "$MSHA" = "${MAIN_SHA12:?MAIN_SHA12 wajib (sha12 main.py yang lulus k1)}" ] || fail "main.py-beda dapat=$MSHA harap=$MAIN_SHA12"
[ "$SSHA" = "c7242515057d" ] || fail "lib_segmen.py-beda dapat=$SSHA harap=c7242515057d"
[ "$TSHA" = "bbb6d611629f" ] || fail "lib_teks.py-beda dapat=$TSHA harap=bbb6d611629f"
say "kode di zip COCOK dgn yang lulus uji A100: main $MSHA · segmen $SSHA · teks $TSHA"
echo "zip=$ZSZ sha256=$ZSHA main=$MSHA segmen=$SSHA teks=$TSHA" | tee $OUT/zip.txt
cd /root/job/unggah
STATE_JSON=$RAH/state.json timeout 300 /data/venv_pw/bin/python status_platform.py > $OUT/status_sebelum.txt 2>&1 || fail sesi-login-status
grep -q SESI-HILANG $OUT/status_sebelum.txt && fail sesi-login-hilang
JT=$(grep -m1 '^JATAH' $OUT/status_sebelum.txt); say "$JT"
# GERBANG JATAH: "Submissions used X of Y" — kirim hanya bila X < Y (masih ada slot), supaya tak menabrak batas.
X=$(echo "$JT" | awk '{print $2}'); Y=$(echo "$JT" | awk '{print $4}')
[ -n "$X" ] && [ -n "$Y" ] && [ "$X" -lt "$Y" ] || fail "jatah-habis ($JT)"
N0=$(grep -c '^ROW' $OUT/status_sebelum.txt); say "sesi sah, $N0 baris submisi terlihat, slot tersisa $((Y-X))"
# GERBANG CODE JOB AKTIF (JURNAL Nahuatl 15 Sep 19:12: halaman menampilkan "Cancel current code job" → tampaknya satu code job
# aktif per peserta; submisi normal v16 harus menunggu smoke selesai). Bila ada job berjalan, unggah 95 mnt bisa sia-sia.
AKT=$(grep -cE '^ROW (Starting|Running|Pending|Queued)' $OUT/status_sebelum.txt)
[ "$AKT" = "0" ] || fail "ada-code-job-aktif ($AKT baris Starting/Running) — tunggu selesai sebelum kirim normal"
say "tidak ada code job aktif → aman mengirim"
say "UNGGAH NORMAL mulai ($ZSZ B) — ini MASUK PAPAN"
IZIN_SUBMISI_NORMAL=v22-26sep2026 STATE_JSON=$RAH/state.json BATAS_JAM=5.5 \
  /data/venv_pw/bin/python unggah_platform.py $K/submission_v2.zip normal "${CATATAN:-v13} main $MSHA" > $OUT/unggah.txt 2>&1; RC=$?
tail -5 $OUT/unggah.txt
[ $RC = 0 ] || fail "unggah-rc=$RC"
sleep 60
STATE_JSON=$RAH/state.json timeout 300 /data/venv_pw/bin/python status_platform.py > $OUT/status_sesudah.txt 2>&1 || fail status-sesudah
N1=$(grep -c '^ROW' $OUT/status_sesudah.txt); grep '^ROW' $OUT/status_sesudah.txt | grep -F "main $MSHA" | grep -v 'Smoke test' > $OUT/baris_baru.txt
NB=$(wc -l < $OUT/baris_baru.txt); say "baris sebelum $N0 · sesudah $N1 · baris normal dgn main $MSHA: $NB"
[ "$NB" -ge 1 ] || fail "baris-submisi-tak-terlihat N0=$N0 N1=$N1"
head -1 $OUT/baris_baru.txt | cut -c1-200
hapus_rahasia; say "sesi login dihapus dari volume"
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$NB zip=$ZSZ sha256=$ZSHA main=$MSHA runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
echo "baris: $(head -1 $OUT/baris_baru.txt | cut -c1-300)" >> /tmp/done.txt
aws s3 cp /tmp/done.txt "$MARK/UNGGAH_NORMAL_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NB sha=${ZSHA:0:12}"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
