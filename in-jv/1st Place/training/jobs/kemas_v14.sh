#!/bin/bash
# KEMAS-V14 (17 Sep 2026 22:10 WIB, goal ≤0,2175) — paket v14 = zip v13-FP8 (38,9 GB, sudah dinilai papan 0,2225) + main_v14.py + anggota zero-shot:
#   assets/model_whisper (Systran/faster-whisper-large-v3, MIT, ±3,1 GB; dijalankan faster-whisper 1.2.1 yg ADA di image juri) dan, bila OMNIASR_S3 diberi,
#   assets/model_omniasr (port omniASR-LLM-3B bf16, Apache-2.0) + omni_hf.py di akar. Porsi suara ditulis EKSPLISIT ke assets/lit_konfig.json (dibaca main_v14).
# DOKCEK: docs/mdc/format-kode.txt:55-70 (main.py di akar zip; aset bebas struktur); uv.lock runtime (faster-whisper 1.2.1, ctranslate2 4.8.2, transformers 4.57.6).
# Env: RUNID, ZIP_LAMA_S3, ZIP_LAMA_SHA, MAINPY (main_v14.py), PW (0.15), PA (0.05 bila OMNIASR_S3, else 0), OMNIASR_S3 (opsional), WH_REPO (Systran/faster-whisper-large-v3).
# Marker KEMAS_V14_DONE/FAIL-<RUNID> (DONE bawa ukuran + sha zip + sha main). Resume: aset yg sudah ada dilewati.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=kemas_v14; S3=$LIT_STORE/lomba/v2
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out; K=$LIT_DATA/kemasv14; R=$K/rakit
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
MAINPY="${MAINPY:-main_v14.py}"; PW="${PW:-0.15}"; OMNIASR_S3="${OMNIASR_S3:-}"; PA="${PA:-$([ -n "$OMNIASR_S3" ] && echo 0.05 || echo 0)}"; WH_REPO="${WH_REPO:-Systran/faster-whisper-large-v3}"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/KEMAS_V14_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; exit 1; }
fail "kemas_v14 built the v14 package from a previous archive (ZIP_LAMA_S3) and is not part of this release: build the package with kemas_fp8.sh and k1_kemas.sh (README, step 7)"   # release: no previous archive is published
source $JOB/lib_job.sh
rm -rf "${OUT:?}"; mkdir -p $OUT $K $R/assets
lit_s3 ls "$MARK/KEMAS_V14_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
[ -n "$OMNIASR_S3" ] || [ "$PA" = 0 ] || fail "PA=$PA tanpa OMNIASR_S3"
say deps; lj_deps_dasar; lit_need zip unzip   # system packages are checked, not installed
NEED=150; [ -d $R/assets/model_qwen_pod ] && NEED=70; lj_disk_gate $NEED "zip lama 39 + aset 39 + whisper 3 + omniasr ≤8 + zip baru ≤50"
# --- aset dari zip v13-FP8: assets/model (FP8) + model_qwen + model_qwen_pod ---
if [ ! -f $R/assets/model/config.json ] || [ ! -d $R/assets/model_qwen_pod ]; then
  ZB=$(lit_s3 ls "${ZIP_LAMA_S3:?ZIP_LAMA_S3 wajib}" $REG | awk '{print $3}'); [ -n "$ZB" ] || fail zip-lama-tak-ada
  lj_unduh_besar "$ZIP_LAMA_S3" $K/lama.zip "$ZB" $REG || fail unduh-zip-lama
  [ "$(sha256sum $K/lama.zip | cut -d' ' -f1)" = "${ZIP_LAMA_SHA:?ZIP_LAMA_SHA wajib}" ] || fail sha-zip-lama-beda
  say "sha zip lama COCOK; ekstrak assets/"
  ( cd $R && unzip -q -o $K/lama.zip 'assets/model/*' 'assets/model_qwen/*' 'assets/model_qwen_pod/*' ) || fail ekstrak-aset
  rm -f $K/lama.zip
fi
python3 -c "
import json; c=json.load(open('$R/assets/model/config.json')); qc=c.get('quantization_config') or (c.get('text_config') or {}).get('quantization_config'); assert qc, 'assets/model BUKAN FP8'; print('assets/model FP8 OK')" >> $LOG 2>&1 || fail model-bukan-fp8
[ -f $R/assets/model_qwen/config.json ] && [ -f $R/assets/model_qwen_pod/config.json ] || fail aset-qwen-hilang
say "aset v13: model $(du -sh $R/assets/model | cut -f1) · qwen $(du -sh $R/assets/model_qwen | cut -f1) · pod $(du -sh $R/assets/model_qwen_pod | cut -f1)"
# --- Whisper large-v3 (CTranslate2) dari HF ---
if [ ! -f $R/assets/model_whisper/model.bin ]; then
  [ -x $LIT_DATA/venv_hf/bin/python ] || lit_venv $LIT_DATA/venv_hf || fail venv-hf
  lj_pip $LIT_DATA/venv_hf "huggingface_hub"
  say "unduh $WH_REPO"; mkdir -p $R/assets/model_whisper
  $LIT_DATA/venv_hf/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('$WH_REPO', local_dir='$R/assets/model_whisper', max_workers=8)" || fail unduh-whisper
fi
[ -f $R/assets/model_whisper/model.bin ] && [ -f $R/assets/model_whisper/config.json ] || fail whisper-tak-utuh
WB=$(stat -c %s $R/assets/model_whisper/model.bin); [ "$WB" -gt 2500000000 ] || fail "whisper-model.bin-kecil $WB"
rm -rf "${R:?}"/assets/model_whisper/.cache; say "assets/model_whisper: $(du -sh $R/assets/model_whisper | cut -f1) (model.bin $WB B)"
# --- omniASR port (opsional) ---
if [ -n "$OMNIASR_S3" ]; then
  if [ ! -f $R/assets/${OA_DIR:-model_omniasr}/omni_config.json ]; then mkdir -p $R/assets/${OA_DIR:-model_omniasr}; lit_s3 sync "$OMNIASR_S3" $R/assets/${OA_DIR:-model_omniasr} $REG --only-show-errors || fail unduh-omniasr; fi
  # 7B_v2 (port Nahuatl): tanpa tokenizer & tanpa jav_Latn di config → tokenizer written_v2 dari job dir + jav_Latn 623 dari tabel resmi (asersi silang = dump_omni7b_seg)
  if ! ls $R/assets/${OA_DIR:-model_omniasr}/*.model >/dev/null 2>&1; then cp $JOB/port_omni3b/omniASR_tokenizer_written_v2.model $R/assets/${OA_DIR:-model_omniasr}/ || fail salin-spm-7b; fi
  python3 - $R/assets/${OA_DIR:-model_omniasr}/omni_config.json <<'PY' >> $LOG 2>&1 || fail lang-id-omniasr
import json, sys
p = sys.argv[1]; c = json.load(open(p)); L = c.get('lang_ids') or {}
if 'jav_Latn' not in L:
    for k, v in {'azz_Latn': 104, 'nhw_Latn': 1073, 'nhi_Latn': 1069}.items(): assert L[k] == v, (k, L.get(k), v)
    assert c['n_langs'] == 1694, c['n_langs']; L['jav_Latn'] = 623; L['ind_Latn'] = 601; c['lang_ids'] = L; json.dump(c, open(p, 'w'), indent=1)
print('omniasr lang_ids', c['lang_ids'], 'sumber', c.get('source'))
PY
  [ -f $R/assets/${OA_DIR:-model_omniasr}/omni_config.json ] && ls $R/assets/${OA_DIR:-model_omniasr}/*.safetensors >/dev/null 2>&1 && ls $R/assets/${OA_DIR:-model_omniasr}/*.model >/dev/null 2>&1 || fail omniasr-tak-utuh
  [ "$(ls $R/assets/${OA_DIR:-model_omniasr}/*.model | wc -l)" = 1 ] || fail omniasr-tokenizer-ganda
  cp $JOB/port_omni3b/omni_hf.py $R/omni_hf.py || fail salin-omni-hf
  say "assets/model_omniasr: $(du -sh $R/assets/${OA_DIR:-model_omniasr} | cut -f1)"
fi
# --- kode + konfigurasi eksplisit ---
cp $JOB/kemas/$MAINPY $R/main.py || fail salin-main
cp $JOB/kemas/lib_segmen.py $R/lib_segmen.py && cp $JOB/latih/lib_teks.py $R/lib_teks.py || fail salin-lib
[ -f $JOB/kemas/LICENSE ] || fail license-hilang; cp $JOB/kemas/LICENSE $R/LICENSE
# 18 Sep: konfig juga membawa dekode Whisper (beam/prompt, uji_fw 0125fv) dan DAFTAR model omniASR dgn bobot masing-masing (analisis 91/95)
WH_BEAM="${WH_BEAM:-1}"; OA_DIR="${OA_DIR:-model_omniasr}"
# prompt Whisper dikirim base64 (peluncur: --env hanya KEY=VAL tanpa spasi); WH_PROMPT mentah tetap didukung utk uji lokal
WH_PROMPT_B64="${WH_PROMPT_B64:-}"; WH_PROMPT="${WH_PROMPT:-}"
[ -z "$WH_PROMPT_B64" ] || WH_PROMPT=$(printf %s "$WH_PROMPT_B64" | base64 -d) || fail prompt-b64
python3 - "$R/assets/lit_konfig.json" "$PW" "$PA" "$WH_BEAM" "$WH_PROMPT" "$OA_DIR" <<'PY' >> $LOG 2>&1 || fail konfig
import json, sys
p, pw, pa, beam, prompt, oadir = sys.argv[1:7]
k = {'P_W': float(pw), 'P_A': float(pa), 'WH_LANG': 'id', 'OA_LANG': 'jav_Latn', 'WH_BEAM': int(beam), 'WH_PROMPT': prompt or None,
     'OA': ([[oadir, float(pa)]] if float(pa) > 0 else []),
     'resep': 'v14 = v13 + Whisper-ZS(P_W, beam/prompt) + omniASR-ZS(P_A); bobot dari analisis 91/95 (LOSO penutur), dikunci sebelum kemas'}
json.dump(k, open(p, 'w'), indent=1, ensure_ascii=False); print(open(p, encoding='utf-8').read())
PY
say "kode: main $(sha256sum $R/main.py | cut -c1-12) segmen $(sha256sum $R/lib_segmen.py | cut -c1-12) teks $(sha256sum $R/lib_teks.py | cut -c1-12) · P_W=$PW P_A=$PA"
# 18 Sep (0445km FAIL 64 GB): direktori rakit dipakai ulang lintas-run → aset model LAMA (mis. model_omniasr 3B) ikut terbungkus. Buang yang BUKAN daftar putih.
PUTIH="model model_qwen model_qwen_pod model_whisper lit_konfig.json"; [ -z "$OMNIASR_S3" ] || PUTIH="$PUTIH ${OA_DIR:-model_omniasr}"
for d in $R/assets/*; do b=$(basename "$d"); case " $PUTIH " in *" $b "*) ;; *) say "buang aset tak terpakai: $b ($(du -sh "$d" | cut -f1))"; rm -rf "${d:?}";; esac; done
say "aset akhir: $(ls $R/assets | tr '\n' ' ') · total $(du -sh $R/assets | cut -f1)"
# --- SMOKE: zip kode saja + gerbang isi ---
say SMOKE; rm -f $K/smoke.zip
KODE="main.py lib_segmen.py lib_teks.py LICENSE assets/lit_konfig.json"; [ -f $R/omni_hf.py ] && KODE="$KODE omni_hf.py"
( cd $R && zip -q -r -0 $K/smoke.zip $KODE ) || fail smoke-zip
unzip -l $K/smoke.zip > $OUT/isi_smoke.txt || fail smoke-zip-rusak; grep -q "main.py" $OUT/isi_smoke.txt || fail smoke-tanpa-main
unzip -p $K/smoke.zip LICENSE | grep -q "Mozilla Public License Version 2.0" || fail smoke-license
[ "$(unzip -p $K/smoke.zip main.py | sha256sum | cut -c1-12)" = "$(sha256sum $R/main.py | cut -c1-12)" ] || fail smoke-main-beda
rm -f $K/smoke.zip; say "SMOKE zip OK"
# --- zip penuh (STORE) ---
rm -f $K/submission_v2.zip
( cd $R && zip -q -r -0 $K/submission_v2.zip $KODE assets ) || fail zip
ZSZ=$(stat -c %s $K/submission_v2.zip); ZSHA=$(sha256sum $K/submission_v2.zip | cut -d' ' -f1); say "zip baru: $((ZSZ/1073741824)) GB sha ${ZSHA:0:12}"
unzip -l $K/submission_v2.zip > $OUT/isi_zip.txt || fail zip-rusak
for p in "main.py" "assets/lit_konfig.json" "assets/model/" "assets/model_qwen/" "assets/model_qwen_pod/" "assets/model_whisper/model.bin"; do grep -q "$p" $OUT/isi_zip.txt || fail "zip-tanpa-$p"; done
[ -z "$OMNIASR_S3" ] || { grep -q "assets/${OA_DIR:-model_omniasr}/omni_config.json" $OUT/isi_zip.txt && grep -q "omni_hf.py" $OUT/isi_zip.txt || fail zip-tanpa-omniasr; }
unzip -p $K/submission_v2.zip LICENSE | grep -q "Mozilla Public License Version 2.0" || fail license-mpl-hilang
[ "$(unzip -p $K/submission_v2.zip main.py | sha256sum | cut -c1-12)" = "$(sha256sum $R/main.py | cut -c1-12)" ] || fail main-di-zip-beda
# Batas ukuran: BUKAN aturan panitia. Bukti: 38,9 GB mulus di platform · 71,6 GB gagal 3× di `zip -sf` panitia (main.py tak pernah jalan). Titik putus di antaranya TIDAK diketahui.
# 18 Sep (izin user "kirim smoke untuk 7b"): MAKS_ZIP bisa dinaikkan utk menguji ukuran lewat SMOKE platform (gratis, 10/hari, tak memakan jatah submisi).
[ "$ZSZ" -lt "${MAKS_ZIP:-58000000000}" ] || fail "zip-terlalu-besar $((ZSZ/1073741824))GB (batas $(( ${MAKS_ZIP:-58000000000} / 1073741824 )) GiB; 71,6 GB terbukti ditolak platform)"
say "gerbang isi zip LULUS"
lit_s3 cp $K/submission_v2.zip "$OUTS3/submission_v2.zip" $REG --only-show-errors || fail s3-zip
ZB2=$(lit_s3 ls "$OUTS3/submission_v2.zip" $REG | awk '{print $3}'); [ "$ZB2" = "$ZSZ" ] || fail "ukuran-b2-beda $ZB2 vs $ZSZ"
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$(grep -c . $OUT/isi_zip.txt) zip=$ZSZ sha256=$ZSHA main=$(sha256sum $R/main.py | cut -c1-12) pw=$PW pa=$PA runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt
lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/KEMAS_V14_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$(grep -c . $OUT/isi_zip.txt) zip=$((ZSZ/1073741824))GB sha=${ZSHA:0:12}"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
