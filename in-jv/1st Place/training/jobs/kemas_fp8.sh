#!/bin/bash
# KEMAS-FP8 (16 Sep 2026) — rakit zip submisi v13 dengan bobot Omni FP8 (±39 GB) menggantikan bf16 (71,6 GB).
# SEBAB: paket 71,6 GB DITOLAK platform 3× (`zip I/O error: Input/output error` / `File not found`; main.py tak pernah jalan),
#   sedangkan 9,66 GB (v10) & 19 GB (Nahuatl) berhasil. Ukuran & durasi unggah satu-satunya variabel di tangan kita.
# SYARAT JALAN: hanya dijalankan SETELAH job uji mutu memberi vonis LULUS (WER FP8 ≤ ambang). Kemasan tanpa vonis = paket
#   yang muat tapi lebih buruk — itu tidak membawa kita ke juara 1, jadi job ini MEMERIKSA marker vonis lebih dulu.
# Isi zip (sama persis dgn v13 kecuali bobot Omni): main.py + lib_segmen.py + lib_teks.py + LICENSE (MPL) +
#   assets/model (FP8, dari B2) + assets/model_qwen + assets/model_qwen_pod (diekstrak dari zip v13 lama).
# DOKCEK: docs/mdc/format-kode.txt:55-70 (main.py WAJIB di akar zip; aset bebas struktur) — dipenuhi dgn zip dari dalam
#   direktori rakitan, bukan membungkus folder induk; unggah_normal.sh (gerbang sha per-berkas kode) tetap berlaku sesudahnya.
# Env: RUNID, QWEN_S3, QWEN_POD_S3 (release; were ZIP_LAMA_S3, ZIP_LAMA_SHA), MODEL_FP8_S3, VONIS_S3 (marker vonis mutu yang harus LULUS), MAINPY.
# Marker KEMAS_FP8_DONE/FAIL-<RUNID> (DONE bawa ukuran + sha zip baru).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=kemas_fp8; S3=$LIT_STORE/lomba/v2
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out; K=$LIT_DATA/kemasfp8; R=$K/rakit
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/KEMAS_FP8_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; exit 1; }
source $JOB/lib_job.sh
rm -rf "${OUT:?}"; mkdir -p $OUT $K
lit_s3 ls "$MARK/KEMAS_FP8_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
# --- GERBANG VONIS: kemas hanya bila mutu FP8 sudah dinyatakan LULUS oleh job uji mutu ---
# Jalur marker vonis datang dari ENV, bukan ditulis literal: peluncur menolak skrip yang memuat >1 awalan marker
# (ia tak bisa menebak mana yang ditulis job ini) — dan ia membaca SELURUH berkas, komentar termasuk, jadi
# nama penanda job lain tak boleh muncul di sini sama sekali. VONIS_S3 = jalur lengkap penanda sukses job uji mutu.
lit_s3 cp "${VONIS_S3:?VONIS_S3 wajib (marker vonis mutu)}" $LIT_DATA/tmp/vonis.txt $REG --only-show-errors || fail "vonis-mutu-tak-ada"
cat $LIT_DATA/tmp/vonis.txt >> $LOG; grep -q "vonis=LULUS" $LIT_DATA/tmp/vonis.txt || fail "vonis-bukan-LULUS: $(cat $LIT_DATA/tmp/vonis.txt | head -c 200)"
say "vonis mutu LULUS → boleh mengemas"
say deps; lj_deps_dasar
# 25 Sep (insiden 23kf6): resume dgn aset LENGKAP → zip dari percobaan sebelumnya pasti dibangun ulang (baris rm -f di bawah) → hapus SEBELUM
# gerbang disk, dan kebutuhan tinggal zip baru (±75 G) + margin.
if [ -f $R/assets/model/config.json ] && { [ -z "${MODEL_FP8_B_S3:-}" ] || [ -f $R/assets/model_b/config.json ] || [ -f $K/model_b_asli/config.json ]; } && { [ -z "${MODEL_FP8_C_S3:-}" ] || [ -f $R/assets/model_c/config.json ] || [ -f $K/model_c_asli/config.json ]; } && [ -f $R/assets/model_qwen_pod/config.json ]; then rm -f $K/submission_v2.zip $K/smoke.zip; RESUME_ASET=1; else RESUME_ASET=0; fi
# 25 Sep (insiden 23kf3): PUNCAK sebenarnya, bukan jumlah — zip lama (71,6) dihapus SEBELUM FP8×2 (67) + zip baru (75) + qwen (7,6) ≈ 150 G
NEED=160; [ -d $R/assets/model_qwen ] && NEED=90; [ -n "${MODEL_FP8_B_S3:-}" ] && NEED=$(( NEED==160 ? 165 : 150 )); [ -n "${MODEL_FP8_C_S3:-}" ] && NEED=$((NEED+45)); [ "$RESUME_ASET" = 1 ] && NEED=$([ -n "${MODEL_FP8_C_S3:-}" ] && echo 110 || echo 85); lj_disk_gate $NEED "zip lama 71,6 + aset qwen 7,6 + FP8 31 + zip baru 39"
mkdir -p $R/assets
# --- aset Qwen ---
# Release: copied from the Qwen3-ASR run outputs, without a previous archive (the original run extracted them from the earlier archive
#   unggah_smoke/20260915T2210us via ZIP_LAMA_S3/ZIP_LAMA_SHA; that archive is not published). The 11 files per model are those of the archive
#   (weights/archive_sources.tsv): QWEN_S3 = $LIT_STORE/lomba/v2/s2_devakhir/<RUNID>/final → assets/model_qwen,
#   QWEN_POD_S3 = $LIT_STORE/lomba/v2/t1_teks/<RUNID>/final_foldnodev → assets/model_qwen_pod.
if [ ! -d $R/assets/model_qwen_pod ]; then
  QINC=""; for f in model.safetensors config.json generation_config.json tokenizer.json tokenizer_config.json added_tokens.json chat_template.json preprocessor_config.json merges.txt special_tokens_map.json vocab.json; do QINC="$QINC --include $f"; done
  for p in "model_qwen=${QWEN_S3:?QWEN_S3 wajib (s2_devakhir final)}" "model_qwen_pod=${QWEN_POD_S3:?QWEN_POD_S3 wajib (t1_teks final_foldnodev)}"; do d=${p%%=*}; u=${p#*=}; [ -d $R/assets/$d ] && continue   # resume: this model is already complete
    mkdir -p $R/assets/$d.tmp; lit_s3 sync "$u" $R/assets/$d.tmp $REG --only-show-errors --exclude '*' $QINC || fail unduh-$d
    [ "$(ls $R/assets/$d.tmp | wc -l)" = 11 ] || fail "aset-$d-bukan-11-berkas"; mv $R/assets/$d.tmp $R/assets/$d; done
  say "aset Qwen dari keluaran run: $QWEN_S3, $QWEN_POD_S3"
fi
for d in model_qwen model_qwen_pod; do [ -f $R/assets/$d/config.json ] || [ -f $K/qwen_asli/$d/config.json ] || fail "aset-$d-tak-lengkap"; done
say "aset Qwen siap: $(du -sh $R/assets/model_qwen | cut -f1) + $(du -sh $R/assets/model_qwen_pod | cut -f1)"
# --- bobot Omni FP8 ---
if [ ! -f $R/assets/model/config.json ]; then
  mkdir -p $R/assets/model; lit_s3 sync "${MODEL_FP8_S3:?MODEL_FP8_S3 wajib}" $R/assets/model $REG --only-show-errors || fail unduh-fp8
fi
python3 -c "
import json
c=json.load(open('$R/assets/model/config.json'))
qc=c.get('quantization_config') or (c.get('text_config',{}) or {}).get('quantization_config')
assert qc, 'assets/model BUKAN FP8'
print('assets/model FP8 OK')" >> $LOG 2>&1 || fail model-bukan-fp8
say "assets/model FP8 siap: $(du -sh $R/assets/model | cut -f1)"
# --- 24 Sep KOLAM (opsional): model Omni FP8 tambahan → assets/model_b (MODEL_FP8_B_S3) dan 25 Sep assets/model_c (MODEL_FP8_C_S3) ---
SXS=""; [ -n "${MODEL_FP8_B_S3:-}" ] && SXS="b"; [ -n "${MODEL_FP8_C_S3:-}" ] && SXS="$SXS c"
for sx in $SXS; do
  SRC_S3=$([ $sx = b ] && echo "$MODEL_FP8_B_S3" || echo "$MODEL_FP8_C_S3"); MD=$R/assets/model_$sx
  [ "${MODEL_B_SELISIH:-0}" = 1 ] && [ "${SELISIH_ULANG:-0}" != 1 ] && [ -f ${MD}_delta/manifest.json ] && [ -f $K/model_${sx}_asli/config.json ] && { say "resume: delta model_$sx sudah ada (bit-identik terbukti sebelumnya)"; continue; }
  [ -f $K/model_${sx}_asli/config.json ] && [ ! -f $MD/config.json ] && { rm -rf "${MD:?}"; mv $K/model_${sx}_asli $MD; }
  if [ ! -f $MD/config.json ]; then mkdir -p $MD; lit_s3 sync "$SRC_S3" $MD $REG --only-show-errors || fail unduh-fp8-$sx; fi
  python3 -c "
import json
c=json.load(open('$MD/config.json'))
qc=c.get('quantization_config') or (c.get('text_config',{}) or {}).get('quantization_config')
assert qc, 'assets/model_$sx BUKAN FP8'
print('assets/model_$sx FP8 OK')" >> $LOG 2>&1 || fail model-$sx-bukan-fp8
  [ "$(sha256sum $R/assets/model/$(ls $R/assets/model | grep -m1 safetensors$) | cut -c1-16)" != "$(sha256sum $MD/$(ls $MD | grep -m1 safetensors$) | cut -c1-16)" ] || fail model-$sx-sama-dgn-model
  say "assets/model_$sx FP8 siap (BERBEDA dari model): $(du -sh $MD | cut -f1)"
done
# --- 25 Sep OPSI B (user): MODEL_B_SELISIH=1 → tiap model tambahan dikirim sbg SELISIH BYTE thd model (lib_selisih.py); BUKTI bit-identik WAJIB ---
if [ "${MODEL_B_SELISIH:-0}" = 1 ]; then
  # 25 Sep 21:3x: SELISIH_ULANG=1 → buang delta lama (mis. ganti kodek zlib→lzma); SELISIH_KODEK=lzma|zlib (bawaan lzma, uji 21kp: rasio 0,362 vs 0,416)
  if [ "${SELISIH_ULANG:-0}" = 1 ]; then for sx in $SXS; do rm -rf "${R:?}"/assets/model_${sx}_delta; done; say "SELISIH_ULANG=1: delta lama dibuang"; fi
  python3 -c "import numpy" 2>/dev/null || lit_need_pkg python3-numpy   # system packages are checked, not installed
  for sx in $SXS; do
    MD=$R/assets/model_$sx
    [ -f ${MD}_delta/manifest.json ] && [ -f $K/model_${sx}_asli/config.json ] && [ ! -f $MD/config.json ] && { say "resume: selisih model_$sx dilewati"; continue; }
    [ -f $MD/config.json ] || { rm -rf "${MD:?}"; mv $K/model_${sx}_asli $MD; } || fail selisih-tanpa-model-$sx
    rm -rf "${MD:?}"_delta "${K:?}"/uji_rakit
    python3 - "$R/assets/model" "$MD" "${MD}_delta" "$K/uji_rakit" >> $LOG 2>&1 <<'PYS' || fail selisih-atau-rakit-gagal-$sx
import os, sys, time; sys.path.insert(0, os.path.join(os.environ['LIT_TOOLS'], 'kemas')); import lib_selisih as L
a, b, d, u = sys.argv[1:5]; t = time.time()
import os; st = L.buat_selisih(a, b, d, kodek=os.environ.get('SELISIH_KODEK', 'lzma')); print('SELISIH', b, st, os.environ.get('SELISIH_KODEK', 'lzma'), f'{time.time()-t:.0f}s', flush=True); t = time.time()
L.rakit(d, a, u, nproc=4, cek_sha=True); print(f'RAKIT-UJI bit-identik OK {b} {time.time()-t:.0f}s', flush=True)
PYS
    grep -q "RAKIT-UJI bit-identik OK $MD" $LOG || fail rakit-tidak-bit-identik-$sx
    rm -rf "${K:?}"/uji_rakit; mv $MD $K/model_${sx}_asli
    say "SELISIH model_$sx: delta $(du -sh ${MD}_delta | cut -f1) (bit-identik terbukti; model asli dikeluarkan dari zip)"
  done
fi
# --- 25 Sep 21:xx (uji satu-Qwen): QWEN_HANYA=<dir> → hanya model Qwen itu yg masuk zip (yg lain dipindah ke $K/qwen_asli utk resume) ---
if [ -n "${QWEN_HANYA:-}" ]; then
  mkdir -p $K/qwen_asli
  for q in model_qwen model_qwen_pod; do
    [ "$q" = "$QWEN_HANYA" ] && continue
    [ -d $R/assets/$q ] && mv $R/assets/$q $K/qwen_asli/$q
  done
  [ -f $R/assets/$QWEN_HANYA/config.json ] || { [ -d $K/qwen_asli/$QWEN_HANYA ] && mv $K/qwen_asli/$QWEN_HANYA $R/assets/$QWEN_HANYA; }
  [ -f $R/assets/$QWEN_HANYA/config.json ] || fail qwen-hanya-tak-ada
  say "QWEN_HANYA=$QWEN_HANYA: aset Qwen lain dikeluarkan dari zip"
else
  for q in model_qwen model_qwen_pod; do [ -d $K/qwen_asli/$q ] && [ ! -d $R/assets/$q ] && mv $K/qwen_asli/$q $R/assets/$q; done
fi
# --- 27 Sep (v23-A): anggota omniASR (opsional): OMNIASR_S3 → assets/${OA_DIR} (+ tokenizer written_v2 dari job dir bila tak ada, lang_ids jav/ind diasersi) + omni_hf.py di akar zip (pola kemas_v14.sh) ---
OMNIASR_S3="${OMNIASR_S3:-}"; OA_DIR="${OA_DIR:-model_omniasr7}"
if [ -n "$OMNIASR_S3" ]; then
  OAD=$R/assets/$OA_DIR
  if [ ! -f $OAD/omni_config.json ]; then mkdir -p $OAD; lit_s3 sync "$OMNIASR_S3" $OAD $REG --only-show-errors || fail unduh-omniasr; fi
  ls $OAD/*.model >/dev/null 2>&1 || cp $JOB/port_omni3b/omniASR_tokenizer_written_v2.model $OAD/ || fail salin-spm-oa
  python3 - $OAD/omni_config.json <<'PY' >> $LOG 2>&1 || fail lang-id-omniasr
import json, sys
c = json.load(open(sys.argv[1])); L = c.get("lang_ids") or {}
assert c["n_langs"] == 1694 and L.get("jav_Latn") == 623 and L.get("ind_Latn") == 601, ("lang_ids", L)   # dipasang gabung_lora_omni7b.py / kemas_v14
print("omniasr lang_ids OK", c.get("source", "")[:120])
PY
  [ "$(ls $OAD/*.model | wc -l)" = 1 ] && ls $OAD/*.safetensors >/dev/null 2>&1 || fail omniasr-tak-utuh
  UOA=$(du -sb $OAD | cut -f1); [ "$UOA" -gt 15000000000 ] || fail "omniasr-kecil $UOA"
  cp $JOB/port_omni3b/omni_hf.py $R/omni_hf.py || fail salin-omni-hf
  # K7b: omni_hf.py di zip TIDAK dijalankan di sini (kemas = CPU, hanya menyalin). Di runtime juri tak ada flash-attn → port memakai bawaan sdpa (pengecualian 24 Sep,
  #   kode paket beku); FA2 di port hanya bila OMNI_ATTN=flash_attention_2 dan itu gagal-nyaring lewat `import flash_attn` (omni_hf.atur_atensi) — bukan jatuh diam-diam.
  grep -q 'def atur_atensi' $R/omni_hf.py || fail omni-hf-tanpa-atur-atensi
  rm -f $R/assets/model_b $R/assets/model_c 2>/dev/null; say "assets/$OA_DIR: $(du -sh $OAD | cut -f1) + omni_hf.py"
fi
# --- 27 Sep 22:2x (v23-A2): aset Whisper (opsional): WHISPER=1 → assets/model_whisper = Systran/faster-whisper-large-v3 (CT2, MIT, ±3,1 GB; faster-whisper 1.2.1 ADA di image juri — DOKCEK kemas_v14) ---
if [ "${WHISPER:-0}" = 1 ]; then
  WH_REPO="${WH_REPO:-Systran/faster-whisper-large-v3}"
  if [ ! -f $R/assets/model_whisper/model.bin ]; then
    [ -x $LIT_DATA/venv_hf/bin/python ] || lit_venv $LIT_DATA/venv_hf || fail venv-hf
    lj_pip $LIT_DATA/venv_hf "huggingface_hub"
    say "unduh $WH_REPO"; mkdir -p $R/assets/model_whisper
    $LIT_DATA/venv_hf/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('$WH_REPO', local_dir='$R/assets/model_whisper', max_workers=8)" || fail unduh-whisper
  fi
  [ -f $R/assets/model_whisper/model.bin ] && [ -f $R/assets/model_whisper/config.json ] || fail whisper-tak-utuh
  WB=$(stat -c %s $R/assets/model_whisper/model.bin); [ "$WB" -gt 2500000000 ] || fail "whisper-model.bin-kecil $WB"
  rm -rf "${R:?}"/assets/model_whisper/.cache; say "assets/model_whisper: $(du -sh $R/assets/model_whisper | cut -f1) (model.bin $WB B)"
fi
# --- kode + lisensi (dari repo, sha digerbang di job unggah) ---
# 24 Sep: LOG BISU (standar track Nahuatl safe_submission_entry; checklist resmi "does not print or log any information about the test dataset"):
# main.py = pembungkus main_bisu.py (log platform hanya inference starting/running/complete/failed); kode inferensi = inference_impl.py (MAINPY apa adanya).
cp $JOB/kemas/${MAINPY:?MAINPY wajib} $R/inference_impl.py || fail salin-impl
cp $JOB/kemas/main_bisu.py $R/main.py || fail salin-main-bisu
cmp -s $JOB/kemas/main_bisu.py $R/main.py && grep -q "inference_impl.py" $R/main.py || fail main-bukan-pembungkus-bisu
cp $JOB/kemas/lib_segmen.py $R/lib_segmen.py && cp $JOB/latih/lib_teks.py $R/lib_teks.py || fail salin-lib
cp $JOB/kemas/lib_selisih.py $R/lib_selisih.py || fail salin-lib-selisih
[ -f $JOB/kemas/LICENSE ] || fail license-hilang
cp $JOB/kemas/LICENSE $R/LICENSE
say "kode: main $(sha256sum $R/main.py | cut -c1-12) impl $(sha256sum $R/inference_impl.py | cut -c1-12) segmen $(sha256sum $R/lib_segmen.py | cut -c1-12) teks $(sha256sum $R/lib_teks.py | cut -c1-12)"
# --- SMOKE: rakit zip KECIL (kode saja) + jalankan gerbang isi yang sama, sebelum mengemas 39 GB ---
# Membuktikan perintah zip, jalur berkas, dan cara memverifikasi isi benar-benar bekerja di mesin ini dalam hitungan
# detik. Kalau zip penuh yang gagal, kita sudah membakar ±20 mnt merakit 39 GB lebih dulu.
say SMOKE
rm -f $K/smoke.zip
( cd $R && zip -q -r -0 $K/smoke.zip main.py inference_impl.py lib_segmen.py lib_selisih.py lib_teks.py LICENSE $( [ -f omni_hf.py ] && echo omni_hf.py ) ) || fail smoke-zip
unzip -l $K/smoke.zip > $OUT/isi_smoke.txt || fail smoke-zip-rusak
grep -q "main.py" $OUT/isi_smoke.txt || fail smoke-tanpa-main
unzip -p $K/smoke.zip LICENSE | grep -q "Mozilla Public License Version 2.0" || fail smoke-license
[ "$(unzip -p $K/smoke.zip main.py | sha256sum | cut -c1-12)" = "$(sha256sum $R/main.py | cut -c1-12)" ] || fail smoke-main-beda
rm -f $K/smoke.zip; say "SMOKE zip OK (kode terverifikasi; lanjut ke paket penuh)"
# --- zip: STORE (bobot tak terkompres; kompresi hanya memperlambat unzip di juri tanpa mengecilkan safetensors) ---
rm -f $K/submission_v2.zip
( cd $R && zip -q -r -0 $K/submission_v2.zip main.py inference_impl.py lib_segmen.py lib_selisih.py lib_teks.py LICENSE $( [ -f omni_hf.py ] && echo omni_hf.py ) assets ) || fail zip
ZSZ=$(stat -c %s $K/submission_v2.zip); ZSHA=$(sha256sum $K/submission_v2.zip | cut -d' ' -f1)
say "zip baru: $((ZSZ/1073741824)) GB sha ${ZSHA:0:12}"
# --- gerbang isi: dibuka, bukan ditebak ---
unzip -l $K/submission_v2.zip > $OUT/isi_zip.txt || fail zip-rusak
# 25 Sep 21:5x: QWEN_HANYA → hanya Qwen terpilih yg wajib ada (cek lama menggagalkan paket pod-only 22kfP padahal zip 55 GB utuh)
if [ -n "${QWEN_HANYA:-}" ]; then WAJIB_Q="assets/$QWEN_HANYA/"; else WAJIB_Q="assets/model_qwen/ assets/model_qwen_pod/"; fi
for p in "main.py" "assets/model/" $WAJIB_Q; do grep -q "$p" $OUT/isi_zip.txt || fail "zip-tanpa-$p"; done
unzip -p $K/submission_v2.zip LICENSE | grep -q "Mozilla Public License Version 2.0" || fail license-mpl-hilang
[ "$(unzip -p $K/submission_v2.zip main.py | sha256sum | cut -c1-12)" = "$(sha256sum $R/main.py | cut -c1-12)" ] || fail main-di-zip-beda
# 25 Sep (paket kolam 2 model): pagu ukuran bisa ditimpa ZIP_MAKS_GIB (bawaan 50). Pagu 50 = garis KONSERVATIF kita (71,6 GB gagal 3× di platform, 53,6 GB lolos),
# BUKAN aturan panitia. Di atas 50 GiB, SMOKE PLATFORM WAJIB lulus sebelum submisi normal (rantai kirim menggerbangnya).
ZMAX=$(( ${ZIP_MAKS_GIB:-50} * 1073741824 ))
[ "$ZSZ" -lt "$ZMAX" ] || fail "zip-masih-besar $((ZSZ/1073741824))GB (pagu ${ZIP_MAKS_GIB:-50} GiB)"
[ "$ZSZ" -lt 53687091200 ] || say "PERINGATAN: zip $((ZSZ/1073741824)) GiB > 50 GiB → smoke platform WAJIB sebelum submisi normal"
say "gerbang isi zip LULUS"
lit_s3 cp $K/submission_v2.zip "$OUTS3/submission_v2.zip" $REG --only-show-errors || fail s3-zip
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$(grep -c . $OUT/isi_zip.txt) zip=$ZSZ sha256=$ZSHA main=$(sha256sum $R/main.py | cut -c1-12) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt
lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/KEMAS_FP8_DONE-$RUNID" $REG || fail s3-marker
say "DONE zip=$((ZSZ/1073741824))GB sha=${ZSHA:0:12}"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
