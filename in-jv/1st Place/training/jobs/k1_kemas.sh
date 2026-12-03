#!/bin/bash
# resume/skip-done: klon runtime, image Docker, dan unduhan model dilewati bila sudah ada di volume.
# K1 — KEMAS submisi v2 dari model final + UJI RUNTIME RESMI (image Docker lomba): dev set penuh 372 klip (skor score.py resmi) + smoke 5 klip (batas 60 dtk) + waktu.
# Env: MODEL=<subdir di $LIT_DATA/train, mis. foldfull_<runid>> (atau S3URI=s3://.../final_foldfull). Marker: K1_KEMAS_DONE/FAIL-<RUNID>. Keluaran: zip di S3 lomba/v2/kemas/<RUNID>/, skor & waktu.
# DOKCEK (27–28 Agu): runtime resmi = github drivendataorg/lost-in-transcription-runtime (justfile: docker build runtime/ --target runtime → image local.invalid/...:dev; dev-run = docker run dgn mount
#  data/data → /code_execution/data, submission/submission.zip, --network none; env LOST_IN_TRANSCRIPTION_IS_SMOKE=1). score.py: `uv run --script score.py <gt> --predicted-path <csv>`.
#  Pola sama dgn rtest/remote.sh v1 (lulus 26 Agu). Docker + NVIDIA Container Toolkit must already be installed (checked by lit_need_docker_gpu).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; MODEL="${MODEL:-}"; S3URI="${S3URI:-}"; ZIP_S3="${ZIP_S3:-}"   # 14 Sep: ZIP_S3 dipakai baris ~74 SEBELUM default lama (baris ~92) → crash-loop set -u 166× (0720k1, ≈$1,7)
# --- aset v9 (V9=1 → Whisper + W1 + KenLM ikut dikemas; pemilih kesepakatan silang) ---
V9="${V9:-0}"; WH_ID="${WH_ID:-openai/whisper-large-v3}"
W1_S3="${W1_S3:-lomba/v2/w1_w2vbert/20260910T1940w1/final}"; LM_S3="${LM_S3:-lomba/v2/w2_skor/20260911T0900w2/out}"
NAME=k1_kemas; S3=$LIT_STORE/lomba/v2; REG=""; S3L=$LIT_STORE/lomba
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/K1_KEMAS_FAIL-$RUNID" $REG; lit_s3 sync $LIT_DATA/out_k1 "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
for d in $LIT_DATA/train/*/; do [ -f "$d/final/.complete" ] && rm -rf "${d:?}"/checkpoint-* ; done 2>/dev/null; K=$LIT_DATA/kemas/$RUNID; mkdir -p $LIT_DATA/kemas; find "${LIT_DATA:?}"/kemas -mindepth 1 -maxdepth 1 ! -name "$RUNID" -exec rm -rf {} + ; mkdir -p $K/out $K/src $LIT_DATA/out_k1; rm -rf "${LIT_DATA:?}"/out_k1/*   # 15 Sep 23:40: kemas RUNID sendiri DIPERTAHANKAN (relaunch tak unduh ulang zip 70 GB)
# BERSIH AWAL (19:00): sisa run sebelumnya menahan puluhan GB — salinan aset & model yang SUDAH masuk zip, serta
# direktori kemas run lain. Dibersihkan SEBELUM gerbang disk supaya relaunch tidak gagal hanya karena sampahnya sendiri.
for D in $LIT_DATA/kemas/*/src/assets $LIT_DATA/kemas/*/model $LIT_DATA/assets $LIT_DATA/models/t1 $LIT_DATA/train/w7b_* ; do
  [ -e "$D" ] && { echo "buang $D ($(du -sh $D 2>/dev/null | cut -f1))"; rm -rf "${D:?}"; }
done   # $LIT_DATA/assets: whisper+w1 SUDAH ada di dalam zip; bila zip perlu dibangun ulang, aset diunduh lagi (murah)
rm -f $LIT_DATA/rt/submission/submission.zip 2>/dev/null
du -xd1 $LIT_DATA 2>/dev/null | sort -h | tail -8
df -h $LIT_DATA | tail -1
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<25G"
# 12 Sep: denyut juga mencetak sisa ruang DISK SISTEM (/), sebab BuildKit menulis ke /var/lib/buildkit.
# Tanpa ini, penyusutan disk sistem tak terlihat selama build (insiden 1330k1).
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G sistem $(df --output=avail -BG / | tail -1 | tr -dc 0-9)G" >> $LOG; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out_k1 "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &   # 6 Sep aturan user: volume selalu dipantau
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; nvidia-smi -L || fail deps-gpu
# 15 Sep 21:45 insiden 2300k1: di RTX PRO 6000 (Blackwell, compute capability 12.0) vLLM memilih MoE flashinfer-cutlass sm120 yang JIT-compile → image runtime tanpa nvcc →
# Omni gagal. Juri = A100 (8.0); H100 (9.0) lulus v12. Uji runtime di kartu ≥12.0 TIDAK SAH (jalur kernel beda dari juri) → gagal SEBELUM unduh zip / build.
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' '); say "GPU compute capability $CC"
case "$CC" in 8.0|8.6|8.9|9.0) ;; *) fail "gpu-cc-$CC-tak-sah-utk-uji-runtime (juri A100 cc 8.0; cc≥12 memicu MoE JIT tanpa nvcc)";; esac
# Docker with the NVIDIA runtime must already be set up for this user; the job checks it and never installs or reconfigures Docker.
lit_need_docker_gpu
docker info >/dev/null 2>&1 || fail deps-docker-daemon; say "docker root: $(docker info -f '{{.DockerRootDir}}')"
for i in 1 2 3 4 5 6; do docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi -L >/dev/null 2>&1 && break; say "docker/nvidia belum siap ($i) → tunggu 20 dtk (insiden restart 06:09)"; sleep 20; [ $i = 6 ] && fail deps-nvidia-container; done
lit_need git curl unzip   # system packages are checked, not installed
if [ ! -f $LIT_DATA/venv_train/.ok ]; then   # 9 Sep (FAIL venv 0945k1 di volume baru): bangun venv seperti t0/h2 (torch cu128 + qwen-asr) — kemas butuh safetensors/qwen_asr
  lit_need gcc g++ make ffmpeg; lit_need_pyh   # system packages are checked, not installed
  lit_venv $LIT_DATA/venv_train && $LIT_DATA/venv_train/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_train/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $LIT_DATA/venv_train/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" "datasets" "accelerate" "librosa" "soundfile" "numpy" "huggingface_hub" || fail venv-pip
  touch $LIT_DATA/venv_train/.ok
fi
export PATH=$LIT_DATA/venv_train/bin:$PATH; export HF_HOME=$LIT_DATA/hf
lit_need uv   # uv (for score.py) must be on PATH; it is not installed by the job
# --- model ---
if [ -n "$ZIP_S3" ]; then M=""; say "ZIP_S3 diberikan → model & aset TIDAK diunduh (sudah ada di dalam zip)"
elif [ -n "$MODEL" ]; then M=$LIT_DATA/train/$MODEL/final; else M=$K/model; mkdir -p $M; lit_s3 sync "$S3URI" $M $REG --only-show-errors || fail s3-model; fi
if [ -n "$M" ]; then [ -f $M/config.json ] || fail "model $M tidak ada"; say "model: $M ($(du -sh $M | cut -f1))"; fi
# --- kemas (buka model, zip penuh + zip pipeline) ---
AST=""
if [ "$V9" = 1 ] && [ -z "$ZIP_S3" ]; then
  say "aset v9: Whisper + W1 + KenLM"
  WHD=$LIT_DATA/assets/whisper
  [ -f $WHD/config.json ] || { mkdir -p $WHD; python $JOB/kemas/51_unduh_whisper.py "$WH_ID" "$WHD" || fail unduh-whisper; }
  W1D=$LIT_DATA/assets/w1; [ -f $W1D/config.json ] || { mkdir -p $W1D; lit_s3 sync "$LIT_STORE/$W1_S3" $W1D $REG --only-show-errors || fail unduh-w1; }
  LMD=$LIT_DATA/assets/lm; mkdir -p $LMD
  [ -f $LMD/jv_5g.bin ] || lit_s3 cp "$LIT_STORE/$LM_S3/jv_5g.bin" $LMD/jv_5g.bin $REG --only-show-errors || fail unduh-lm
  [ -f $LMD/unigrams.txt ] || lit_s3 cp "$LIT_STORE/$LM_S3/unigrams.txt" $LMD/unigrams.txt $REG --only-show-errors || fail unduh-unigram
  [ -f $W1D/vocab.json ] || fail w1-vocab-hilang
  AST="--whisper $WHD --w1 $W1D --lm $LMD/jv_5g.bin --unigram $LMD/unigrams.txt"
  cp $JOB/latih/lib_teks.py $K/src/lib_teks.py || fail lib-teks
  say "aset v9 siap: $(du -sh $WHD | cut -f1) whisper · $(du -sh $W1D | cut -f1) w1 · $(du -sh $LMD | cut -f1) lm"
fi
ZIP_S3="${ZIP_S3:-}"
# 15 Sep 23:45: zip lokal hasil relaunch dipakai HANYA bila ukurannya = objek B2 (unduhan terputus tak boleh lolos gerbang >1 GB)
if [ -n "$ZIP_S3" ] && [ -f $K/out/submission_v2.zip ]; then ZB=$(lit_s3 ls "$ZIP_S3" $REG | awk '{print $3}'); [ "$(stat -c %s $K/out/submission_v2.zip)" = "$ZB" ] || { say "zip lokal $(stat -c %s $K/out/submission_v2.zip) ≠ B2 $ZB → unduh ulang"; rm -f $K/out/submission_v2.zip; }; fi
if [ -n "$ZIP_S3" ] && [ ! -f $K/out/submission_v2.zip ]; then
  say "unduh zip jadi dari B2: $ZIP_S3"; mkdir -p $K/out
  # 18 Sep 21:35: 2225k7 FAIL unduh-zip (IncompleteRead, lit_s3 cp 60 GB) → jalur tangguh bersama lib_job (Range paralel, tiap bagian diulang sendiri; = unggah_normal)
  source $JOB/lib_job.sh || fail lib-job
  ZB=$(lit_s3 ls "$ZIP_S3" $REG | awk '{print $3}'); [ -n "$ZB" ] || fail ukuran-zip-b2
  lj_unduh_besar "$ZIP_S3" $K/out/submission_v2.zip "$ZB" $REG || fail unduh-zip
fi
if [ -f $K/out/submission_v2.zip ] && [ "$(stat -c %s $K/out/submission_v2.zip)" -gt 1000000000 ]; then
  say "zip sudah ada ($(du -sh $K/out/submission_v2.zip | cut -f1)) — lewati pengemasan (resume)"
  # TUKAR KODE di dalam zip: aset (9,6 GB) tidak berubah, tetapi main.py/lib boleh diperbarui tanpa mengemas ulang.
  # Alasan: satu siklus perbaikan main.py = 30 dtk, bukan 16 mnt unduh+salin+zip ulang. Isi lain zip tidak disentuh.
  if [ "${PATCH_KODE:-1}" = 1 ]; then
    lit_need zip   # system packages are checked, not installed
    T=$LIT_DATA/tmp/patch_kode; rm -rf "${T:?}"; mkdir -p $T
    # 26 Sep (v22): LAYOUT BISU (zip memuat inference_impl.py) → MAINPY menimpa inference_impl.py, main.py TETAP pembungkus main_bisu.py.
    # Dulu MAINPY selalu menimpa main.py → di zip bisu itu membuang pembungkus log-bisu (gerbang smoke-log-tidak-bisu akan menangkap, tapi terlambat).
    if unzip -l $K/out/submission_v2.zip | grep -q " inference_impl.py$"; then IMPL=inference_impl.py; cp $JOB/kemas/main_bisu.py $T/main.py || fail patch-bisu; else IMPL=main.py; fi
    cp $JOB/kemas/${MAINPY:-main.py} $T/$IMPL; cp $JOB/kemas/lib_segmen.py $T/lib_segmen.py; cp $JOB/latih/lib_teks.py $T/lib_teks.py
    # 12 Sep 2026: LICENSE (MPL-2.0) WAJIB ikut ke dalam zip — aturan pemenang: "Winning solutions need to be
    # made available under The MPL License ... in order to be eligible for recognition and prize money".
    # Sebelum ini zip tidak memuat berkas lisensi sama sekali. Berkasnya hidup di v2/jobs/kemas/LICENSE.
    [ -f $JOB/kemas/LICENSE ] || fail license-hilang
    cp $JOB/kemas/LICENSE $T/LICENSE
    say "tukar kode di dalam zip ($IMPL): main.py $(sha256sum $T/main.py | cut -c1-12) impl $(sha256sum $T/$IMPL | cut -c1-12) + lib_segmen + lib_teks + LICENSE"
    # 18 Sep (G1/G2 skala B): KONFIG_B64 → assets/lit_konfig.json disuntik ke zip (bobot ZS, NSAMP, QWEN_VLLM) — uji varian TANPA kemas ulang
    TAMBAH=""
    if [ -n "${KONFIG_B64:-}" ]; then mkdir -p $T/assets; printf %s "$KONFIG_B64" | base64 -d > $T/assets/lit_konfig.json || fail konfig-b64; python3 -c "import json; print('konfig suntik:', json.load(open('$T/assets/lit_konfig.json')))" >> $LOG || fail konfig-json; TAMBAH="assets/lit_konfig.json"; fi
    # 28 Sep 2026: TAMBAH_URL="url1 url2" → berkas diunduh di sini dan disuntik ke assets/ (mis. wheel flash-attn +cu130torch2.11 utk tahap Qwen; image juri tanpa flash-attn, paket memasangnya offline)
    for _u in ${TAMBAH_URL:-}; do mkdir -p $T/assets; _b=$(basename "$_u"); curl -fsSL -o "$T/assets/$_b" "$_u" || fail tambah-url-$_b; say "tambah aset: $_b $(stat -c %s $T/assets/$_b) bita sha $(sha256sum $T/assets/$_b | cut -c1-12)"; TAMBAH="$TAMBAH assets/$_b"; done
    # 2 Okt 2026 (tuas WL/KW jv): TAMBAH_DIR_S3="assets/<dir>=s3://… …" → direktori BARU (mis. Whisper-2 CT2) disuntik ke zip; dir WAJIB belum ada di zip; model.bin wajib; ukuran entri diverifikasi setelah zip.
    TAMBAH_DIRF=""
    for _p in ${TAMBAH_DIR_S3:-}; do _r=${_p%%=*}; _u=${_p#*=}
      unzip -Z1 $K/out/submission_v2.zip | grep -q "^$_r/" && fail "tambah-dir-sudah-ada-$(basename $_r)"
      mkdir -p $T/$_r; _ok=0; for _c in 1 2 3 4; do lit_s3 sync "$_u" $T/$_r $REG --only-show-errors --exclude ".complete" && { _ok=1; break; }; say "tambah dir $_r: unduh gagal (percobaan $_c) → ulang 15 dtk"; sleep 15; done   # 2 Okt 08:5x: 08wsk4 IncompleteRead B2
      [ $_ok = 1 ] || fail "tambah-dir-unduh-$(basename $_r)"
      _zb=$(lit_s3 ls "${_u%/}/model.bin" $REG | awk '{print $3}'); [ -n "$_zb" ] && [ "$(stat -c %s $T/$_r/model.bin)" = "$_zb" ] || fail "tambah-dir-ukuran-model-$(basename $_r)"
      [ -s $T/$_r/model.bin ] || fail "tambah-dir-tanpa-model-$(basename $_r)"
      _f=$(cd $T && find $_r -type f | sort); say "tambah dir $_r dari $_u: $(echo "$_f" | wc -l) berkas $(du -sb $T/$_r | cut -f1) bita · model.bin sha $(sha256sum $T/$_r/model.bin | cut -c1-12)"
      TAMBAH="$TAMBAH $(echo $_f)"; TAMBAH_DIRF="$TAMBAH_DIRF $(echo $_f)"
    done
    # 28 Sep 2026 (7B-jv s2): GANTI_OA_S3=<dir port di B2> → isi assets/${OA_DIR:-model_omniasr7}/ diganti port baru; NAMA berkas wajib sudah ada di zip (hanya isi berganti,
    #   berkas lama yang tak ada di port baru — mis. tokenizer suntikan kemas — tetap); lang_ids jav 623/ind 601 diasersi; ukuran entri zip diverifikasi setelah zip.
    if [ -n "${GANTI_OA_S3:-}" ]; then
      OAR=assets/${OA_DIR:-model_omniasr7}; mkdir -p $T/$OAR; lit_s3 sync "$GANTI_OA_S3" $T/$OAR $REG --only-show-errors --exclude ".complete" || fail unduh-ganti-oa
      LAMA=$(unzip -Z1 $K/out/submission_v2.zip | grep "^$OAR/" | grep -v '/$' | sort); BARU=$(cd $T && find $OAR -type f | sort)
      [ -n "$BARU" ] && [ -z "$(comm -13 <(echo "$LAMA") <(echo "$BARU"))" ] || fail "ganti-oa-nama-baru-tak-ada-di-zip"
      for _w in $(echo "$LAMA" | grep '\.safetensors$'); do echo "$BARU" | grep -qx "$_w" || fail "ganti-oa-shard-tak-terganti-$(basename $_w)"; done
      python3 -c "import json; c=json.load(open('$T/$OAR/omni_config.json')); assert c['lang_ids']['jav_Latn']==623 and c['lang_ids']['ind_Latn']==601, c['lang_ids']; print('ganti OA: lang_ids OK ·', c.get('source','')[-80:])" >> $LOG || fail ganti-oa-lang
      say "ganti OA dari $GANTI_OA_S3: $(echo "$BARU" | wc -l) berkas $(du -sb $T/$OAR | cut -f1) bita"; TAMBAH="$TAMBAH $(echo $BARU)"
    fi
    ( cd $T && zip -q $K/out/submission_v2.zip main.py $([ $IMPL = main.py ] || echo $IMPL) lib_segmen.py lib_teks.py LICENSE $TAMBAH ) || fail patch-kode
    unzip -p $K/out/submission_v2.zip LICENSE | grep -q "Mozilla Public License Version 2.0" || fail patch-license-verifikasi
    if [ -n "${GANTI_OA_S3:-}" ]; then for _f in $BARU; do _z=$(unzip -Zl $K/out/submission_v2.zip "$_f" | awk 'NR==1{print $4}'); [ "$_z" = "$(stat -c %s $T/$_f)" ] || fail "ganti-oa-ukuran-$(basename $_f)"; done; say "verifikasi ganti OA: ukuran $(echo $BARU | wc -w) entri zip = berkas baru"; fi
    for _f in $TAMBAH_DIRF; do _z=$(unzip -Zl $K/out/submission_v2.zip "$_f" | awk 'NR==1{print $4}'); [ "$_z" = "$(stat -c %s $T/$_f)" ] || fail "tambah-dir-ukuran-$(basename $_f)"; done; [ -z "$TAMBAH_DIRF" ] || say "verifikasi tambah dir: $(echo $TAMBAH_DIRF | wc -w) entri zip = berkas baru"
    say "verifikasi LICENSE di dalam zip: MPL-2.0 OK"
    unzip -p $K/out/submission_v2.zip main.py | sha256sum | cut -c1-12 | xargs -I{} echo "verifikasi main.py di dalam zip: {}"
    [ "$(unzip -p $K/out/submission_v2.zip main.py | sha256sum | cut -c1-12)" = "$(sha256sum $T/main.py | cut -c1-12)" ] || fail patch-kode-verifikasi
    [ "$(unzip -p $K/out/submission_v2.zip $IMPL | sha256sum | cut -c1-12)" = "$(sha256sum $JOB/kemas/${MAINPY:-main.py} | cut -c1-12)" ] || fail patch-impl-verifikasi
    [ $IMPL = main.py ] || { [ "$(unzip -p $K/out/submission_v2.zip main.py | sha256sum | cut -c1-12)" = "$(sha256sum $JOB/kemas/main_bisu.py | cut -c1-12)" ] || fail patch-bisu-verifikasi; say "verifikasi bisu: main.py = main_bisu.py · $IMPL = ${MAINPY:-main.py}"; }
  fi
  # 29 Sep 2026 (paket Q = zip A2-ulang dgn inti Omni FP8 lain): GANTI_MODEL_S3=<dir model_fp8 di B2> → isi assets/model/ diganti IN-PLACE; nama & jumlah shard wajib sama
  #   dgn zip (model-0000X-of-0000N.safetensors + index/config), weight_map index identik; ukuran entri zip diverifikasi; kode zip TIDAK disentuh (PATCH_KODE=0 sah).
  if [ -n "${GANTI_MODEL_S3:-}" ]; then
    lit_need zip   # system packages are checked, not installed
    TM=$LIT_DATA/tmp/ganti_model; rm -rf "${TM:?}"; mkdir -p $TM/assets/model
    lit_s3 sync "$GANTI_MODEL_S3" $TM/assets/model $REG --only-show-errors --exclude ".complete" || fail unduh-ganti-model
    LAMA_M=$(unzip -Z1 $K/out/submission_v2.zip | grep "^assets/model/" | grep -v '/$' | sort); BARU_M=$(cd $TM && find assets/model -type f | sort)
    [ -n "$BARU_M" ] && [ -z "$(comm -13 <(echo "$LAMA_M") <(echo "$BARU_M"))" ] || fail "ganti-model-nama-baru-tak-ada-di-zip"
    for _w in $(echo "$LAMA_M" | grep '\.safetensors$'); do echo "$BARU_M" | grep -qx "$_w" || fail "ganti-model-shard-tak-terganti-$(basename $_w)"; done
    unzip -p $K/out/submission_v2.zip assets/model/model.safetensors.index.json > $TM/index_lama.json || fail ganti-model-index-lama
    python3 - $TM <<'PYM' >> $LOG 2>&1 || fail ganti-model-index
import json, sys; T = sys.argv[1]
a = json.load(open(f'{T}/index_lama.json'))['weight_map']; b = json.load(open(f'{T}/assets/model/model.safetensors.index.json'))['weight_map']
assert set(a) == set(b) and set(a.values()) == set(b.values()), (len(set(a) ^ set(b)), set(a.values()) ^ set(b.values()))
print('ganti model: weight_map identik', len(b), 'tensor', sorted(set(b.values())))
PYM
    say "ganti model Omni dari $GANTI_MODEL_S3: $(echo "$BARU_M" | wc -l) berkas $(du -sb $TM/assets/model | cut -f1) bita"
    ( cd $TM && zip -q $K/out/submission_v2.zip $(echo $BARU_M) ) || fail ganti-model-zip
    for _f in $BARU_M; do _z=$(unzip -Zl $K/out/submission_v2.zip "$_f" | awk 'NR==1{print $4}'); [ "$_z" = "$(stat -c %s $TM/$_f)" ] || fail "ganti-model-ukuran-$(basename $_f)"; done
    _sh=$(echo "$BARU_M" | grep '\.safetensors$' | head -1); [ "$(unzip -p $K/out/submission_v2.zip $_sh | sha256sum | cut -c1-16)" = "$(sha256sum $TM/$_sh | cut -c1-16)" ] || fail ganti-model-sha-shard
    say "verifikasi ganti model: ukuran $(echo "$BARU_M" | wc -l) entri cocok · sha $(basename $_sh) cocok"; rm -rf "${TM:?}"
  fi
else
say "KEMAS (main=${MAINPY:-main.py} v9=$V9)"; cp $JOB/kemas/${MAINPY:-main.py} $K/src/main.py; cp $JOB/kemas/main_smoke.py $K/src/main_smoke.py; cp $JOB/kemas/lib_segmen.py $K/src/lib_segmen.py || fail lib-segmen; [ -f $JOB/kemas/LICENSE ] && cp $JOB/kemas/LICENSE $K/src/LICENSE; cd $K && python $JOB/kemas/50_kemas.py --model $M --out $K/out/submission_v2.zip --manifest $JOB/manifest --src $K/src $AST 2>&1 | tail -8 || fail kemas
fi
ls -l $K/out/*.zip | tee -a $LIT_DATA/out_k1/kemas.txt; sha256sum $K/out/submission_v2.zip | tee -a $LIT_DATA/out_k1/kemas.txt
# 19:35: zip v9 9,66 GB → aset tersimpan 3x di volume (asli $LIT_DATA/assets + salinan $K/src/assets + di dalam zip) → disk tinggal 2G
# dan docker build mati. Karena itu: UNGGAH zip lebih dulu (jangan sampai hilang), lalu BUANG salinan yang sudah masuk zip.
say "unggah zip ke B2 sebelum uji (agar tak hilang bila disk/mesin bermasalah)"
lit_s3 cp $K/out/submission_v2.zip "$OUTS3/submission_v2.zip" $REG --only-show-errors || fail s3-zip-awal
rm -rf "${K:?}"/src/assets "${K:?}"/model "${LIT_DATA:?}"/kemas/*/model 2>/dev/null
df -h $LIT_DATA | tail -1; say "disk sesudah bersih-aset: $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G"
# AMBANG DINAIKKAN 12 Sep 2026 dari 20G ke 120G. Sebab: build docker (uv sync torch+vllm+tensorflow)
# bisa menembus 83G (insiden 1300k1). Volume 200G dipakai karena itu yang terbukti.
AV2=$(df --output-avail -BG $LIT_DATA 2>/dev/null | tail -1 | tr -dc 0-9); [ -z "$AV2" ] && AV2=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)
ZIPGB=$(du -BG $K/out/submission_v2.zip 2>/dev/null | cut -f1 | tr -dc 0-9); ZIPGB=${ZIPGB:-0}; NEED=$((90 + ZIPGB)); [ "$NEED" -lt 120 ] && NEED=120
# 14 Sep (1800k1 Omni FAIL 119G<120G): kebutuhan = build ≤83G + EKSTRAKSI zip di dalam container (≈ ukuran zip) + margin → NEED = max(120, 90 + zipGB); zip 63 GB → 153G.
[ "$AV2" -ge "$NEED" ] || fail=disk fail "disk $LIT_DATA sesudah kemas ${AV2}G<${NEED}G (zip ${ZIPGB}G: build docker ≤83G + ekstraksi zip)"
# GERBANG BARU 12 Sep 2026 — DISK SISTEM, bukan $LIT_DATA. Temuan insiden 1330k1: selama build, DENYUT-DISK $LIT_DATA
# TIDAK BERGERAK (tetap 169G dari 05:38 sampai 05:45) sementara uv sync mati "No space left on device".
# Sebabnya: **BuildKit menyimpan keadaannya di /var/lib/buildkit** -> seluruh lapisan build jatuh ke disk OS.
# Bukti pendukung: build yang BERHASIL (1935k1u) memakai volume OS 100G; yang GAGAL memakai 50G.
# Karena itu gerbang disk $LIT_DATA saja LOLOS PALSU; yang menentukan adalah sisa ruang di /.
AVAIL_ROOT=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
say "ruang disk SISTEM (tempat BuildKit menulis): ${AVAIL_ROOT}G"
[ "$AVAIL_ROOT" -ge 55 ] || fail=disk fail "disk SISTEM ${AVAIL_ROOT}G<55G (BuildKit menulis ke /var/lib/buildkit, BUKAN ke $LIT_DATA)"

# --- runtime resmi ---
say SMOKE; RT=$LIT_DATA/rt; [ -d $RT/.git ] || git clone -q https://github.com/drivendataorg/lost-in-transcription-runtime.git $RT || fail git-runtime
# bersihkan sisa percobaan sebelumnya ($LIT_DATA/rt persisten); kontainer berjalan sebagai uid 1000 → submission/ & data/ harus bisa ditulis/dibaca
cd $RT && git pull -q; mkdir -p data submission; rm -rf "${RT:?}"/data/data "${RT:?}"/data/data_full "${RT:?}"/submission/submission.csv "${RT:?}"/submission/log.txt; mkdir -p data/data
# 6 Sep: devset bisa tak ada di volume (lit-v2-data FIN-03 dibangun tanpa $LIT_DATA/raw/devset → FAIL devset 20260905T2340k1) → unduh sendiri, verifikasi sha + 372 klip
if [ ! -d $LIT_DATA/raw/devset/indonesian_dev/clips ]; then
  say "devset tak ada di volume → unduh lomba/devset.tar.gz"; mkdir -p $LIT_DATA/raw/devset
  lit_s3 cp $LIT_STORE/lomba/devset.tar.gz $LIT_DATA/raw/devset.tar.gz $REG --only-show-errors || fail unduh-devset
  [ "$(sha256sum $LIT_DATA/raw/devset.tar.gz | cut -c1-16)" = effcb1b34991e3ba ] || fail sha-devset
  tar -xzf $LIT_DATA/raw/devset.tar.gz -C $LIT_DATA/raw/devset || fail untar-devset
  [ "$(ls $LIT_DATA/raw/devset/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
fi
cp -r $LIT_DATA/raw/devset/indonesian_dev/* data/data/ 2>/dev/null || fail devset; chmod -R a+rwX submission data
[ -d data/data/clips ] || fail devset-clips; python - <<'PY' || fail format
import csv, os; names=sorted(os.listdir('data/data/clips')); w=csv.writer(open('data/data/submission_format.csv','w',newline='')); w.writerow(['audio_filename','transcript']); [w.writerow([n,'']) for n in names]; print('format', len(names))
PY
IMG=local.invalid/lost-in-transcription-competition:dev; RUN="docker run --rm --gpus all --shm-size=8g --mount type=bind,source=$RT/data/data,target=/code_execution/data,readonly --mount type=bind,source=$RT/submission/,target=/code_execution/submission --network none"
# smoke normalnya memakai zip pipeline-only (tanpa model, cepat). Dalam mode ZIP_S3 zip itu tidak dibuat →
# smoke memakai ZIP PENUH (justru lebih representatif: yang diuji persis berkas yang akan dikirim).
if [ -f $K/out/submission_v2_pipe.zip ]; then cp $K/out/submission_v2_pipe.zip submission/submission.zip
else say "pipe-zip tidak ada (mode ZIP_S3) → smoke memakai zip PENUH"; rm -f submission/submission.zip; ln $K/out/submission_v2.zip submission/submission.zip || cp $K/out/submission_v2.zip submission/submission.zip; fi
# 16 Sep 00:05 (kelas insiden: image dibangun ULANG dari internet tiap k1 → timeout unduh 2010k1, disk 14 Sep, 20–30 mnt/uji): CACHE IMAGE di B2.
#   Kunci = sha256(runtime/Dockerfile SESUDAH patch uv + runtime/uv.lock + runtime/pyproject.toml) → sama persis resep = image sama. Ada di B2 → docker load (tanpa internet);
#   tak ada → build (3×) lalu docker save + unggah SEKALI. Image yang dimuat diverifikasi: tag ada + vllm/transformers/qwen_asr dapat diimpor di dalamnya.
DF=runtime/Dockerfile; [ -f $DF ] || fail dockerfile-hilang
python3 $JOB/patch_dockerfile_uv.py $DF || fail dockerfile-patch   # RUN uv sync multi-baris (sed satu-baris tak cocok, 16 Sep 00:15)
grep -q "UV_HTTP_TIMEOUT=600" $DF || fail dockerfile-patch-gagal
IMGKEY=$(cat runtime/Dockerfile runtime/uv.lock runtime/pyproject.toml 2>/dev/null | sha256sum | cut -c1-16); IMGS3=$S3/cache/runtime_img_$IMGKEY.tar
if ! docker image inspect $IMG >/dev/null 2>&1 && lit_s3 ls "$IMGS3" $REG >/dev/null 2>&1; then
  say "cache image runtime ada di B2 ($IMGKEY) → docker load (tanpa build/internet)"
  lit_s3 cp "$IMGS3" $LIT_DATA/runtime_img.tar $REG --only-show-errors || fail cache-img-unduh
  [ "$(stat -c %s $LIT_DATA/runtime_img.tar)" = "$(lit_s3 ls "$IMGS3" $REG | awk '{print $3}')" ] || fail cache-img-ukuran
  docker load -i $LIT_DATA/runtime_img.tar > $LIT_DATA/out_k1/load.txt 2>&1 || fail cache-img-load; rm -f $LIT_DATA/runtime_img.tar
  docker image inspect $IMG >/dev/null 2>&1 || fail "cache-img: tag $IMG tak ada sesudah load"
  docker run --rm --entrypoint /code_execution/.venv/bin/python $IMG -c "import vllm, transformers, qwen_asr; print('image cache OK', vllm.__version__)" >> $LIT_DATA/out_k1/load.txt 2>&1 || fail cache-img-impor
  say "image runtime dimuat dari cache: $(tail -1 $LIT_DATA/out_k1/load.txt)"
fi
OFFI=lostintranscriptionprodacr.azurecr.io/lost-in-transcription-competition:latest   # image resmi (justfile RUNTIME_IMAGE_REF, dicek 28 Agu) — tarik dulu, build hanya bila gagal
if ! docker image inspect $IMG >/dev/null 2>&1; then
  say "tarik image resmi $OFFI"; if docker pull $OFFI > $LIT_DATA/out_k1/pull.txt 2>&1; then docker tag $OFFI $IMG; say "image resmi dipakai (tanpa build)"; else say "pull gagal → build lokal"; tail -2 $LIT_DATA/out_k1/pull.txt; fi
fi
if ! docker image inspect $IMG >/dev/null 2>&1; then
  say "docker build (resep justfile: runtime/ --target runtime)"
  # 15 Sep 23:40 (2010k1 FAIL build 2×: uv "Failed to download nvidia-cudnn-cu12 … network timeout (UV_HTTP_TIMEOUT 30s)"): naikkan batas unduh uv di Dockerfile
  #   (ENV sebelum RUN uv sync; hanya memengaruhi uv saat build, bukan inferensi) + ulang 3× TANPA menghapus cache build (unduhan yang sudah jadi dipakai ulang).
  OKB=0; for cb in 1 2 3; do
    if DOCKER_BUILDKIT=1 docker build runtime/ --platform=linux/amd64 --target runtime --tag $IMG > $LIT_DATA/out_k1/build$cb.txt 2>&1; then OKB=1; break; fi
    say "build percobaan $cb gagal: $(grep -m1 -E 'Failed|error' $LIT_DATA/out_k1/build$cb.txt | cut -c1-160)"; sleep 30
  done
  [ "$OKB" = 1 ] || { tail -5 $LIT_DATA/out_k1/build3.txt; fail build; }
  if ! lit_s3 ls "$IMGS3" $REG >/dev/null 2>&1; then
    say "simpan image runtime ke cache B2 ($IMGKEY) utk k1 berikutnya"
    docker save $IMG -o $LIT_DATA/runtime_img.tar && lit_s3 cp $LIT_DATA/runtime_img.tar "$IMGS3" $REG --only-show-errors && say "cache image tersimpan $(du -sh $LIT_DATA/runtime_img.tar | cut -f1)" || say "PERINGATAN: simpan cache image gagal (uji tetap lanjut; k1 berikutnya build lagi)"
    rm -f $LIT_DATA/runtime_img.tar
  fi
fi
# smoke dulu (5 klip, batas 60 dtk)
# 14 Sep 22:10: zip Omni >20 GB → SMAX 1800 (terukur 1800k1: unzip 63 GB di dalam kontainer 408 dtk SEBELUM main.py; JIT vLLM belum terukur di image ini). Gerbang pengikat tetap full ≤7.200 dtk.
CKP=$LIT_DATA/out_k1/fase_$RUNID; mkdir -p $CKP   # 25 Sep (keputusan user: spot boleh ASAL tak mengulang): checkpoint per TAHAP UJI di volume
[ -d data/data_full ] && { rm -rf "${RT:?}"/data/data; mv data/data_full data/data; }   # pulihkan data bila terputus di tengah smoke
[ -d data/data_dev ] && { rm -rf "${RT:?}"/data/data; mv data/data_dev data/data; }     # pulihkan data bila terputus di tengah skala
if [ -f $CKP/smoke_ok ]; then SM=$(cat $CKP/smoke_ok); say "RESUME: smoke sudah lulus (${SM}s) — lewati"; else
mv data/data data/data_full && mkdir -p data/data/clips && head -1 data/data_full/submission_format.csv > data/data/submission_format.csv && for n in $(tail -n +2 data/data_full/submission_format.csv | head -5 | cut -d, -f1); do cp data/data_full/clips/$n data/data/clips/; echo "$n," >> data/data/submission_format.csv; done; chmod -R a+rX data
# 27 Sep 19:1x SMOKE_VERBOSE=1 (DEBUG saja, bukan jalur platform): smoke dijalankan dgn LIT_VERBOSE=1 supaya traceback inference_impl terlihat (pembungkus bisu menelan semuanya;
#   v23-A gagal 2× 'smoke-csv' tanpa jejak). Sesudah smoke verbose, job BERHENTI (fail smoke-verbose-debug) — gerbang log-bisu & DONE tidak pernah dilewati.
rm -f submission/submission.csv submission/log.txt; T0=$(date +%s); $RUN -e LOST_IN_TRANSCRIPTION_IS_SMOKE=1 ${SMOKE_VERBOSE:+-e LIT_VERBOSE=1} $IMG > $LIT_DATA/out_k1/run_smoke.txt 2>&1; T1=$(date +%s); SM=$((T1-T0));
if [ "${SMOKE_VERBOSE:-0}" = 1 ]; then lit_s3 cp $LIT_DATA/out_k1/run_smoke.txt "$OUTS3/out/run_smoke_verbose.txt" $REG --only-show-errors; say "SMOKE VERBOSE selesai ($SM dtk): $(grep -c . $LIT_DATA/out_k1/run_smoke.txt) baris, csv=$([ -f submission/submission.csv ] && echo ada || echo tidak)"; fail smoke-verbose-debug; fi; SMAX=60; [ -f $K/out/submission_v2_pipe.zip ] || SMAX=300; [ "$(stat -c %s $K/out/submission_v2.zip 2>/dev/null || echo 0)" -gt 20000000000 ] && SMAX=1800   # smoke dgn ZIP PENUH memuat 3 model (Qwen+Whisper+W1) → 60 dtk tak relevan; batas dilonggarkan
say "smoke wall $SM dtk (batas $SMAX; $([ -f $K/out/submission_v2_pipe.zip ] && echo pipeline-only || echo zip-penuh))"; cp submission/log.txt $LIT_DATA/out_k1/log_smoke.txt 2>/dev/null; [ -f submission/submission.csv ] || fail smoke-csv; [ "$SM" -le "$SMAX" ] || fail "smoke-lambat-${SM}s"
# 24 Sep GERBANG LOG BISU: jalur platform (smoke, tanpa LIT_VERBOSE) wajib hanya literal status; nol baris kode kita (clips:/[A]/[B]/wrote/MBR)
if unzip -l $K/out/submission_v2.zip 2>/dev/null | grep -q " inference_impl.py$"; then grep -q "^inference complete" $LIT_DATA/out_k1/run_smoke.txt || fail smoke-bisu-tanpa-complete; if grep -E "clips:|\] \[(A|B|omni|qwen)\]|wrote [0-9]+ rows|MBR\+ROVER|kandidat:" $LIT_DATA/out_k1/run_smoke.txt | head -3 | grep -q .; then fail smoke-log-tidak-bisu; fi; say "LOG BISU smoke: $(grep -c "^inference " $LIT_DATA/out_k1/run_smoke.txt) baris status, nol baris kode kita"; fi
grep -E "DIAG|wrote|clips:" $LIT_DATA/out_k1/run_smoke.txt | tail -5; rm -rf "${RT:?}"/data/data; mv data/data_full data/data
echo $SM > $CKP/smoke_ok; fi
# dev penuh
# INSIDEN 11 Sep 21:44 — baris ini DULU satu baris panjang berisi 10 perintah, dan pkl 19:10 aku menyisipkan
# komentar "#" di TENGAHNYA. Komentar bash berlaku sampai AKHIR BARIS, sehingga seluruh eksekusi 372 klip
# ikut terkomentari: smoke lulus, lalu "FULL" hanya dicetak, lalu score.py menilai CSV smoke 5 baris.
# Tak ada gerbang yang menahannya → run yang TIDAK PERNAH BERJALAN nyaris menulis marker DONE.
# Perbaikan struktural: satu perintah satu baris, komentar selalu di barisnya sendiri, + gerbang baris 372.
say FULL
rm -f submission/submission.zip
# hardlink, bukan cp: zip v9 9,66 GB — salinan kedua menghabiskan disk (harus satu filesystem)
ln $K/out/submission_v2.zip submission/submission.zip || cp $K/out/submission_v2.zip submission/submission.zip
if [ -f $CKP/full_ok ]; then FT=$(cat $CKP/full_ok); NCSV=372; cp $LIT_DATA/out_k1/submission_dev.csv submission/submission.csv; say "RESUME: full dev sudah lulus (${FT}s) — lewati"; else
rm -f submission/submission.csv submission/log.txt
T0=$(date +%s)
timeout 7500 $RUN -e LIT_VERBOSE=1 $IMG > $LIT_DATA/out_k1/run_full.txt 2>&1   # 24 Sep: verbose HANYA di uji lokal (gerbang DEGRADASI butuh log); smoke = jalur platform (bisu)
T1=$(date +%s); FT=$((T1-T0))
say "full wall $FT dtk (batas 7200)"
cp submission/log.txt $LIT_DATA/out_k1/log_full.txt 2>/dev/null
[ -f submission/submission.csv ] || { tail -20 $LIT_DATA/out_k1/run_full.txt; fail full-csv; }
# GERBANG BARU (menutup jalur DONE-palsu): CSV wajib berisi 372 baris data, bukan sisa smoke 5 baris.
NCSV=$(( $(grep -c . submission/submission.csv) - 1 ))
[ "$NCSV" = 372 ] || { tail -20 $LIT_DATA/out_k1/run_full.txt; fail "full-csv-baris-$NCSV-bukan-372"; }
# GERBANG BARU: waktu wajib terukur (FT kosong = blok full tak dieksekusi sama sekali).
[ -n "${FT:-}" ] && [ "$FT" -gt 0 ] || fail "full-tanpa-waktu FT=${FT:-kosong}"
[ "$FT" -le 7200 ] || fail "full-lambat-${FT}s"   # 14 Sep 22:15: sebelumnya hanya dicetak, tak digerbang (timeout 7500 saja)
say "gerbang full lulus: $NCSV baris · $FT dtk"
cp submission/submission.csv $LIT_DATA/out_k1/submission_dev.csv; grep -E "DIAG|wrote|clips:" $LIT_DATA/out_k1/run_full.txt | tail -8
# 18 Sep: keluaran tahap (main_v14_diag) = kandidat JALUR PAKET per unit → wajib ikut keluar (analisis offline 96); dev dan skala dipisah
mkdir -p $LIT_DATA/out_k1/tahap_dev; cp submission/tahap_*.json $LIT_DATA/out_k1/tahap_dev/ 2>/dev/null; cp submission/submission.csv $LIT_DATA/out_k1/tahap_dev/; ls $LIT_DATA/out_k1/tahap_dev | head -8
echo $FT > $CKP/full_ok; fi
# 25 Sep (keputusan user "pakai no2"): BANDING_ENV (mis. "LIT_MAXSEQ=32") = jalankan dev 372 SEKALI LAGI dgn env pembanding → bukti setara.
# Gerbang (ditulis sebelum hasil): |WER paket − WER pembanding| ≤ 0,0010 (0,10 poin); selain itu FAIL banding-tak-setara.
if [ -n "${BANDING_ENV:-}" ] && [ -f $CKP/banding_ok ]; then say "RESUME: banding sudah lulus — lewati"; elif [ -n "${BANDING_ENV:-}" ]; then
  cp submission/submission.csv $LIT_DATA/out_k1/sub_paket.csv; rm -f submission/submission.csv submission/log.txt submission/tahap_*.json submission/*.parsial 2>/dev/null
  EB=""; for kv in $BANDING_ENV; do EB="$EB -e $kv"; done; T0B=$(date +%s)
  timeout 7500 $RUN -e LIT_VERBOSE=1 $EB $IMG > $LIT_DATA/out_k1/run_banding.txt 2>&1; say "banding wall $(( $(date +%s) - T0B )) dtk ($BANDING_ENV)"
  [ -f submission/submission.csv ] || fail banding-csv
  cp submission/submission.csv $LIT_DATA/out_k1/sub_banding.csv
  WP=$(uv run --script score.py $JOB/kemas/ground_truth_dev.csv --predicted-path $LIT_DATA/out_k1/sub_paket.csv 2>&1 | grep -oE "[0-9]+\.[0-9]+" | tail -1)
  WB=$(uv run --script score.py $JOB/kemas/ground_truth_dev.csv --predicted-path $LIT_DATA/out_k1/sub_banding.csv 2>&1 | grep -oE "[0-9]+\.[0-9]+" | tail -1)
  SAMA=$(python -c "import csv;a=list(csv.reader(open('$LIT_DATA/out_k1/sub_paket.csv')));b=list(csv.reader(open('$LIT_DATA/out_k1/sub_banding.csv')));print(sum(x==y for x,y in zip(a[1:],b[1:])),'/',len(a)-1)")
  say "BANDING: WER paket $WP · pembanding $WB · baris identik $SAMA"; echo "banding paket=$WP pembanding=$WB identik=$SAMA env=$BANDING_ENV" >> $LIT_DATA/out_k1/banding.txt
  python -c "import sys; sys.exit(0 if abs(float('$WP')-float('$WB'))<=0.0010 else 1)" || fail "banding-tak-setara-$WP-vs-$WB"
  cp $LIT_DATA/out_k1/sub_paket.csv submission/submission.csv; echo ok > $CKP/banding_ok
fi
uv run --script score.py $JOB/kemas/ground_truth_dev.csv --predicted-path submission/submission.csv 2>&1 | tail -3 | tee $LIT_DATA/out_k1/skor.txt; W=$(grep -oE "[0-9]+\.[0-9]+" $LIT_DATA/out_k1/skor.txt | tail -1)
# 18 Sep (user: N16 tanpa fallback, robust papan privat): gerbang TANPA DEGRADASI di run dev + (SKALA_N>0) uji waktu skala tes = klip dev disalin bergilir s/d SKALA_N nama baru
if grep -qE "DEGRADASI|ANGGARAN:" $LIT_DATA/out_k1/run_full.txt submission/log.txt 2>/dev/null; then grep -E "DEGRADASI|ANGGARAN:" $LIT_DATA/out_k1/run_full.txt | head -5; fail dev-degradasi-terpicu; fi
FT2=0
if [ "${SKALA_N:-0}" -gt 0 ] && [ -f $CKP/skala_ok ]; then FT2=$(cat $CKP/skala_ok); say "RESUME: skala sudah lulus (${FT2}s) — lewati"; elif [ "${SKALA_N:-0}" -gt 0 ]; then
  say "SKALA: $SKALA_N klip (dev disalin bergilir) — uji waktu kasus tes"
  rm -rf "${RT:?}"/data/data_skala && mkdir -p data/data_skala/clips && python - "$SKALA_N" <<'PYS' || fail skala-data
import csv, os, shutil, sys
N = int(sys.argv[1]); src = sorted(os.listdir('data/data/clips')); w = csv.writer(open('data/data_skala/submission_format.csv', 'w', newline='')); w.writerow(['audio_filename', 'transcript'])
for i in range(N):
    n = src[i % len(src)]; b = f"s{i:05d}_{n}"; os.link(f'data/data/clips/{n}', f'data/data_skala/clips/{b}'); w.writerow([b, ''])
print('skala', N, 'dari', len(src))
PYS
  mv data/data data/data_dev && mv data/data_skala data/data && chmod -R a+rwX data submission
  rm -f submission/submission.csv submission/log.txt; T0=$(date +%s)
  timeout 7500 $RUN -e LIT_VERBOSE=1 $IMG > $LIT_DATA/out_k1/run_skala.txt 2>&1
  T1=$(date +%s); FT2=$((T1-T0)); cp submission/log.txt $LIT_DATA/out_k1/log_skala.txt 2>/dev/null
  mkdir -p $LIT_DATA/out_k1/tahap_skala; cp submission/tahap_*.json $LIT_DATA/out_k1/tahap_skala/ 2>/dev/null; cp submission/submission.csv $LIT_DATA/out_k1/tahap_skala/ 2>/dev/null
  rm -rf "${RT:?}"/data/data && mv data/data_dev data/data
  say "skala wall $FT2 dtk (batas 7200)"; grep -E "\] \[(omni|qwen0|qwen1|whisper|omniasr)\] .*s · berkas|wrote|kandidat:" $LIT_DATA/out_k1/run_skala.txt | tail -10
  NS2=$(( $(grep -c . submission/submission.csv 2>/dev/null || echo 1) - 1 )); [ "$NS2" = "$SKALA_N" ] || fail "skala-csv-baris-$NS2"
  [ "$FT2" -le 7200 ] || fail "skala-lambat-${FT2}s"
  if grep -qE "DEGRADASI|ANGGARAN:" $LIT_DATA/out_k1/run_skala.txt 2>/dev/null; then grep -E "DEGRADASI|ANGGARAN:" $LIT_DATA/out_k1/run_skala.txt | head -5; fail skala-degradasi-terpicu; fi
  say "gerbang skala lulus: $NS2 baris · $FT2 dtk · tanpa degradasi"; echo $FT2 > $CKP/skala_ok
fi
lit_s3 cp $K/out/submission_v2.zip "$OUTS3/submission_v2.zip" $REG --only-show-errors || fail s3-zip
[ -f $K/out/submission_v2_pipe.zip ] && lit_s3 cp $K/out/submission_v2_pipe.zip "$OUTS3/submission_v2_pipe.zip" $REG --only-show-errors
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out_k1 "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=372 wer_resmi=$W smoke=${SM}s full=${FT}s skala=${SKALA_N:-0}:${FT2}s model=${MODEL:-$S3URI} sha=$(sha256sum $K/out/submission_v2.zip | cut -c1-16) shafull=$(sha256sum $K/out/submission_v2.zip | cut -d" " -f1) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/K1_KEMAS_DONE-$RUNID" $REG || fail s3-marker
# 25 Sep 22:xx (user "ok gas, ambil semua tuas"): FASE PENDEK = INFORMASI, BUKAN gerbang. Paket dijalankan pada set potongan 2–6 dtk
# ($S3/uji_pendek/set_pendek.tgz dari 120_potong_pendek.py; tes resmi ±2–40 dtk, dev terpendek 6,3 dtk). Jalan SETELAH marker DONE → vonis k1 tak tertunda.
# Kegagalan di fase ini TIDAK menggagalkan k1 (marker DONE sudah terkirim); hasil → $OUTS3/out/pendek/ (hasil.txt).
if [ "${PENDEK:-1}" = 1 ] && lit_s3 ls $S3/uji_pendek/set_pendek.tgz $REG >/dev/null 2>&1; then
  say "PENDEK: set ditemukan — paket dijalankan pada potongan pendek"
  rm -rf "${LIT_DATA:?}"/pendek "${RT:?}"/data/data_pendek && mkdir -p $LIT_DATA/pendek data/data_pendek && mkdir -p $LIT_DATA/out_k1/pendek
  if lit_s3 cp $S3/uji_pendek/set_pendek.tgz $LIT_DATA/pendek/set.tgz $REG --only-show-errors && tar -xzf $LIT_DATA/pendek/set.tgz -C $LIT_DATA/pendek; then
    cp -r $LIT_DATA/pendek/clips data/data_pendek/clips
    python -c "import csv,os;n=sorted(os.listdir('data/data_pendek/clips'));w=csv.writer(open('data/data_pendek/submission_format.csv','w',newline=''));w.writerow(['audio_filename','transcript']);[w.writerow([x,'']) for x in n];print('pendek',len(n))"
    mv data/data data/data_dev && mv data/data_pendek data/data && chmod -R a+rwX data submission
    rm -f submission/submission.csv submission/log.txt submission/tahap_*.json; T0P=$(date +%s)
    timeout 7500 $RUN -e LIT_VERBOSE=1 $IMG > $LIT_DATA/out_k1/run_pendek.txt 2>&1
    FTP=$(( $(date +%s) - T0P )); rm -rf "${RT:?}"/data/data && mv data/data_dev data/data
    cp submission/submission.csv $LIT_DATA/out_k1/pendek/submission_pendek.csv 2>/dev/null; cp $LIT_DATA/pendek/metadata.tsv $LIT_DATA/pendek/ground_truth.csv $LIT_DATA/out_k1/pendek/
    WPD=$(uv run --script score.py $LIT_DATA/pendek/ground_truth.csv --predicted-path submission/submission.csv 2>&1 | grep -oE "[0-9]+\.[0-9]+" | tail -1)
    say "PENDEK: WER potongan ${WPD:-GAGAL} · wall ${FTP}s · $(grep -c . $LIT_DATA/pendek/ground_truth.csv) baris gt"
    lit_s3 sync $LIT_DATA/out_k1/pendek "$OUTS3/out/pendek" $REG --only-show-errors; lit_s3 cp $LIT_DATA/out_k1/run_pendek.txt "$OUTS3/out/run_pendek.txt" $REG --only-show-errors
    echo "wer_pendek=${WPD:-GAGAL} wall=${FTP}s runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/pendek.txt; lit_s3 cp $LIT_DATA/tmp/pendek.txt "$OUTS3/out/pendek/hasil.txt" $REG   # bukan marker: praterbang mewajibkan 1 awalan marker per job
  else say "PENDEK: unduh/untar set gagal (informasi saja, k1 tetap DONE)"; fi
else say "PENDEK: set belum ada / PENDEK=0 — dilewati"; fi
say "DONE n=372 wer_resmi=$W smoke=${SM}s full=${FT}s"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
