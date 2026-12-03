#!/bin/bash
# C1 — SPEECH COLLAGE: bangun korpus campur kode dari segmen Jember (audio ASLI). 12 Sep 2026.
# HIPOTESIS (tertulis sebelum terbang): kantong galat terbesar ~1.400 kata Jawa salah-dengar hanya turun dgn
#   AKUSTIK ASLI, dan dosis TTS sudah jenuh. Collage menciptakan ADJACENCY Jawa-Indonesia yang belum ada.
#   Taksiran: t0 membaik 0,4-1,5 poin. GERBANG: t0 (diuji job terpisah) harus >=0,4 lebih baik dari 0,2082;
#   kalau <0,2 tutup tuas ini dan jangan lanjut ke tingkat kata.
# BIAYA: CPU on-demand 4 vCPU ≈ $0,05/j · ffmpeg 4x per klip · n=9000 taksiran 1,5-2,5 j ≈ $0,1. TANPA GPU.
# DOKCEK: TSV Jember = 6.678 segmen BER-PENANDA-WAKTU (kolom: Audio file name, start, end, text) — dibaca langsung
#   dari berkas di 12 Sep; 6.142 segmen lolos saringan durasi 1-10 dtk. ffmpeg ada di image Verda (apt).
#   Sumber = JEMBER SAJA (data lomba) supaya kepatuhan bersih dan aksennya sama dgn domain uji.
# RESUME (skip-done): klip yang sudah ada di <out>/wav dilewati → relaunch MELANJUTKAN, bukan mengulang.
# Env: RUNID (wajib), N (9000). Keluaran: B2 lomba/v2/collage/<RUNID>/. Marker: C1_COLLAGE_DONE/FAIL-<RUNID>.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; N="${N:-9000}"
# MODE=campur (antar-sesi, rancangan pertama) | sesi (satu sesi perekaman = satu penutur; 12 Sep 2026)
MODE="${MODE:-campur}"; MODEARG="--mode $MODE"
NAME=c1_collage; S3=$LIT_STORE/lomba/v2
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out_collage
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/C1_COLLAGE_FAIL-$RUNID" $REG; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background log/sync loops when the job ends
mkdir -p $OUT
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk ${AVAIL}G<25G"
# 12 Sep 2026 — DUA loop, bukan satu. Sebelumnya log & sync ada di loop yang SAMA: begitu isi out/ membesar
# (9.000 wav), satu iterasi sinkronisasi jadi bermenit-menit → unggahan log ikut tersendat dan job tampak
# "bisu" padahal sedang bekerja (kejadian 10:49–10:57 hari ini, bikin aku salah kira mesinnya mati).
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; sleep 60; done ) &
HEART=$!
( while true; do lit_s3 sync $LIT_DATA/out_collage "$OUTS3/out" $REG --only-show-errors; sleep 300; done ) &
SYNC=$!
say deps; lit_need ffmpeg; lit_need_pyh   # system packages are checked, not installed
command -v ffmpeg >/dev/null || fail deps-ffmpeg
say "unduh bahan Jember (sesi mp3 + TSV)"
[ -f $LIT_DATA/jember.tar.gz ] || lit_s3 cp "$S3/raw/jember_sesi.tar.gz" $LIT_DATA/jember.tar.gz $REG --only-show-errors || fail unduh-jember
mkdir -p $LIT_DATA/jem && tar -xzf $LIT_DATA/jember.tar.gz -C $LIT_DATA/jem || fail tar-jember
D=$(find $LIT_DATA/jem -maxdepth 1 -type d -name "*Jember*" | head -1); [ -n "$D" ] || fail dir-jember
TSV=$(find "$D" -maxdepth 1 -name "*.tsv" | head -1); MP3="$D/mp3 audio"
[ -f "$TSV" ] || fail tsv; [ -d "$MP3" ] || fail mp3dir
say "bahan siap: $(ls "$MP3" | wc -l) mp3 · TSV $(wc -l < "$TSV") baris"
say "SMOKE 8 klip"
rm -rf "${OUT:?}"/smoke; mkdir -p $OUT/smoke
python3 $JOB/c1_collage.py --tsv "$TSV" --mp3dir "$MP3" --out $OUT/smoke --n 8 $MODEARG 2>&1 | tee -a $OUT/c1.log || fail smoke
[ "$(ls $OUT/smoke/wav 2>/dev/null | wc -l)" -ge 6 ] || fail smoke-hasil
say "SMOKE lulus: $(ls $OUT/smoke/wav | wc -l) klip"
mkdir -p $OUT   # FULL MELANJUTKAN yang sudah ada (RESUME). 12 Sep: dulu $OUT dihapus di sini,
                # sehingga eviksi = mengulang dari nol dan resume di Python tak pernah terpakai.
say "FULL n=$N (mode=$MODE)"
python3 $JOB/c1_collage.py --tsv "$TSV" --mp3dir "$MP3" --out $OUT --n "$N" $MODEARG 2>&1 | tee -a $OUT/c1_full.log || fail full
NH=$(grep -c . $OUT/manifest.jsonl 2>/dev/null || echo 0)
[ "$NH" -ge $((N*8/10)) ] || fail "hitung-manifest-$NH"
DUR=$(python3 -c "
import json,wave
t=0.0
for l in open('$OUT/manifest.jsonl'):
    r=json.loads(l); w=wave.open('$OUT/'+r['audio']); t+=w.getnframes()/w.getframerate()
print(round(t/3600,2))")
say "selesai: $NH klip · $DUR jam"
# 12 Sep 2026: `kill $SYNC` DULU di sini → seluruh fase pengemasan artefak (salin 9.000 wav + tar 3,4 GB
# + unggah) berjalan TANPA denyut dan TANPA log terunggah, sehingga "sedang mengemas" tak bisa dibedakan
# dari "sudah mati". Sekarang denyut dimatikan paling akhir, tepat sebelum exit 0.
# --- ARTEFAK FORMAT-EXTRA supaya t0 bisa memakai collage sbg sumber latih tambahan.
# t0_varian0.sh mengharapkan raw/<nama>_wav.tar berisi wav_<nama>/ + raw/<nama>_train.jsonl
# dgn audio berjalur '<nama>/<berkas>' dan sumber != dev (gerbang extra-dev-bocor).
# Artefak format-EXTRA hanya berguna bila N cukup besar utk dipakai t0 (t0_varian0 menolak <1000 baris).
# 12 Sep: dulu blok ini SELALU jalan, sehingga lari SAMPEL (N=40, utk sidang telinga) selalu berakhir
# FAIL tepat di langkah terakhir — padahal seluruh keluarannya sudah jadi. Itu menyesatkan.
NEX=0   # dipakai di baris penutup; tanpa ini `set -u` mematikan skrip pada lari SAMPEL (N<1000)
if [ "$N" -ge 1000 ]; then
  say "susun artefak format-EXTRA"
  rm -rf "${LIT_DATA:?}"/ex && mkdir -p $LIT_DATA/ex/wav_collage
  cp $OUT/wav/*.wav $LIT_DATA/ex/wav_collage/ || fail extra-cp
  tar -cf $LIT_DATA/ex/collage_wav.tar -C $LIT_DATA/ex wav_collage || fail extra-tar
  # 12 Sep 2026: dulu memakai c1_extra_jsonl.py yang hanya menulis {id,sumber,audio,text,text_raw,tag}
  # → gerbang t0 `extra-skema` MENOLAKNYA (butuh {duration,prompt,ref} + audio ABSOLUT + teks ber-<asr_text>).
  # Sekarang memakai penulis bersama lib_extra.py (satu sumber kebenaran utk semua pipa EXTRA).
  python3 - <<'PY' || fail extra-jsonl
import os, sys; sys.path.insert(0, os.environ['LIT_TOOLS']); D = os.environ['LIT_DATA']
from lib_extra import tulis_extra
n = tulis_extra(open(f'{D}/out_collage/manifest.jsonl', encoding='utf-8'),
                f'{D}/ex/collage_train.jsonl', 'collage', f'{D}/out_collage/wav', 'wav_collage')
assert n >= 1000, f'hanya {n} baris EXTRA'
PY
  NEX=$(grep -c . $LIT_DATA/ex/collage_train.jsonl); NWE=$(ls $LIT_DATA/ex/wav_collage | wc -l)
  [ "$NEX" -ge 1000 ] && [ "$NWE" -ge "$NEX" ] || fail "extra-hitung jsonl=$NEX wav=$NWE"
  lit_s3 cp $LIT_DATA/ex/collage_train.jsonl "$S3/raw/collage_train.jsonl" $REG --only-show-errors || fail s3-extra-jsonl
  lit_s3 cp $LIT_DATA/ex/collage_wav.tar "$S3/raw/collage_wav.tar" $REG --only-show-errors || fail s3-extra-tar
else
  say "N=$N < 1000 → artefak format-EXTRA dilewati (lari SAMPEL: dipakai utk sidang telinga saja)"
fi
lit_s3 sync $OUT/wav "$OUTS3/wav" $REG --only-show-errors || fail s3-wav
lit_s3 cp $OUT/manifest.jsonl "$OUTS3/manifest.jsonl" $REG --only-show-errors || fail s3-manifest
echo "n=$NH jam=$DUR extra=$NEX runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt
lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/C1_COLLAGE_DONE-$RUNID" $REG || fail s3-marker-done
say "DONE n=$NH jam=$DUR"; lit_s3 cp $LOG "$OUTS3/job.out" $REG
kill $SYNC 2>/dev/null   # denyut dimatikan PALING AKHIR (lihat catatan di atas)
exit 0
