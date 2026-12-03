#!/bin/bash
# K_CTC7B — omniASR_CTC-7B-v2: SISTEM KEDUA beda keluarga (CTC; tanpa loop/halusinasi) utk digabung ROVER/MBR dgn LLM v14.
# PHASE=port (CPU on-demand, volume nah-ctc7b): venv torch-cpu → unduh ckpt 26 GB (dl.fbaipublicfiles; resume -C; ukuran wajib 26023732143) → dev16k →
#   SMOKE mmap (kunci RAM rendah) → port_ctc7b.py (pemetaan fairseq2→HF murni + sanity greedy CTC 20 klip nhi; gerbang WER<100 = deteksi port rusak) → B2 nah/hf_ctc7b. DONE n=<tensor> wer=<sanity>.
# PHASE=fold (GPU): venv torch cu128 → hf_ctc7b (volume/B2) + parquet ds_campur + dev16k → SMOKE (maks-latih 6) → latih_ctc.py fold 1..N_FOLD (dev per penutur ×oversample + replay slr92 2000, AUG/AUG_EQ v13, LoRA r32+lm_head; ep0 = zero-shot gratis) → B2 v2/k_ctc7b/<RUNID>. Resume/skip-done per fold (hyp_ep<epochs>.tsv ada → lewati).
# DOKCEK: port_ctc7b.py (pemetaan = port CTC-1B terbukti; dimensi dari bobot), latih_ctc.py (data = resep v13 latih_encoder), nah_luncur.py (praterbang BOLEH TERBANG).
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop background loops when the job ends (the cloud VM used to power off)
RUNID="${RUNID:?RUNID wajib}"; PHASE="${PHASE:-port}"; NAME=k_ctc7b; S3=$LIT_STORE/lomba/nah; S3V2=$S3/v2; S3L=$LIT_STORE/lomba; MARK=$S3V2/markers; OUTS3=$S3V2/$NAME/$RUNID
REG=""   # bucket = local folder $LIT_STORE (lit_s3)
LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out_ctc7b; PY=$LIT_DATA/venv_ctc/bin/python; export OUT
exec > >(tee -a "$LOG") 2>&1   # job log (the cloud launcher used to capture it)
CK_URL=https://dl.fbaipublicfiles.com/mms/omniASR-CTC-7B-v2.pt; CK_LEN=26023732143; CK=$LIT_DATA/omniASR-CTC-7B-v2.pt
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID phase=$PHASE $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/fail_$RUNID.txt "$MARK/K_CTC7B_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; exit 1; }
selesai(){ kill ${SYNC:-0} 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; echo "$1 runid=$RUNID phase=$PHASE $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/K_CTC7B_DONE-$RUNID" $REG || fail s3-marker; say "DONE $1"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0; }
lit_s3 ls "$MARK/K_CTC7B_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "sudah DONE (skip-done)"; exit 0; }
mkdir -p $OUT; rm -rf "${OUT:?}"/*
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 60 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<60G"; say "folder kerja $LIT_DATA, sisa ${AVAIL}G PHASE=$PHASE"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
GPU_ADA=0; nvidia-smi -L >/dev/null 2>&1 && GPU_ADA=1
say "deps PHASE=$PHASE GPU_ADA=$GPU_ADA"; case "$PHASE" in fold|ctclm|final|foldlm) [ "$GPU_ADA" = 1 ] || fail deps-gpu;; port) say "port: CPU-biasa=$([ "$GPU_ADA" = 0 ] && echo ya || echo tidak)";; *) fail phase-tak-dikenal;; esac
# system tools are checked, not installed
lit_need python3 curl unzip; lit_need_pyh
VENV_OK=0
if $PY -c "import torch, transformers, safetensors, sentencepiece, soundfile, numpy, jiwer" 2>/dev/null; then VENV_OK=1; if [ "$PHASE" = fold ] || [ "$GPU_ADA" = 1 ]; then $PY -c "import torch; import sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || VENV_OK=0; fi; fi
if [ "$VENV_OK" = 0 ]; then
  VT=cpu; [ "$PHASE" = fold ] || [ "$GPU_ADA" = 1 ] && VT=cu128; say "venv $LIT_DATA/venv_ctc (torch 2.8.0 $VT)"; rm -rf "${LIT_DATA:?}"/venv_ctc; lit_venv $LIT_DATA/venv_ctc || fail venv
  $PY -m pip install -q --upgrade pip || fail pip-up
  if [ "$VT" = cpu ]; then $PY -m pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu || fail pip-torch; else $PY -m pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch; fi
  $PY -m pip install -q "transformers==4.57.6" safetensors sentencepiece soundfile numpy jiwer "pyarrow==21.0.0" "pandas==2.3.3" typer || fail pip-deps
fi
$PY -c "import torch, transformers; print('deps ok', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())" || fail deps-impor
$PY -c "import pandas, typer" 2>/dev/null || { say "tambah pandas typer (score_official.py)"; $PY -m pip install -q "pandas==2.3.3" typer || fail pip-pandas; }   # 15 Sep: score_official.py impor pandas+typer level-modul; venv tanpa itu → port rc=1 (insiden port 170258)
if ! [ "$(ls $LIT_DATA/dev16k/*.wav 2>/dev/null | wc -l)" = 337 ]; then say "unduh dev16k"; lit_s3 cp $S3/dev16k.tgz $LIT_DATA/dev16k.tgz $REG --only-show-errors || fail s3-dev; rm -rf "${LIT_DATA:?}"/dev16k "${LIT_DATA:?}"/dev16k_tmp; mkdir -p $LIT_DATA/dev16k $LIT_DATA/dev16k_tmp; tar xzf $LIT_DATA/dev16k.tgz -C $LIT_DATA/dev16k_tmp || fail tar-dev; find $LIT_DATA/dev16k_tmp -name '*.wav' -exec mv -t $LIT_DATA/dev16k/ {} + ; find $LIT_DATA/dev16k_tmp -maxdepth 3 -name dev_metadata.tsv -exec mv {} $LIT_DATA/dev_metadata.tsv \; ; rm -rf "${LIT_DATA:?}"/dev16k_tmp "${LIT_DATA:?}"/dev16k.tgz; fi   # release: dev_metadata.tsv now taken from dev16k.tgz (README Inputs)
[ "$(ls $LIT_DATA/dev16k/*.wav 2>/dev/null | wc -l)" = 337 ] || fail dev-count
[ ! -f $JOB/dev_metadata.tsv ] || cp $JOB/dev_metadata.tsv $LIT_DATA/dev_metadata.tsv; [ -f $LIT_DATA/dev_metadata.tsv ] || fail dev-meta; cp $JOB/omniASR_tokenizer_written_v2.model $LIT_DATA/ || fail salin-bahan
# ---------- PHASE=port ----------
if [ "$PHASE" = port ]; then
  if [ ! -f $CK ] || [ "$(stat -c %s $CK)" != "$CK_LEN" ]; then
    say "unduh ckpt CTC-7B-v2 (26 GB; resume -C)"; for i in 1 2 3; do curl -sSL -C - --retry 5 --retry-delay 10 -m 10800 -o $CK $CK_URL && break; say "curl gagal $i"; sleep 20; done; fi
  SZ=$(stat -c %s $CK 2>/dev/null || echo 0); [ "$SZ" = "$CK_LEN" ] || fail "ckpt-ukuran=$SZ harap=$CK_LEN"
  say "SMOKE mmap ckpt + impor"
  $PY - <<'PY' 2>&1 | tee $OUT/smoke.txt || fail smoke-mmap
import torch, time, os; LD = os.environ['LIT_DATA']
t = time.time(); ck = torch.load(LD + '/omniASR-CTC-7B-v2.pt', map_location='cpu', weights_only=False, mmap=True)
sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
ks = ['encoder.layers.0.self_attn.q_proj.weight', 'encoder.layers.127.ffn.output_proj.weight', 'final_proj.weight']
print('SMOKE mmap OK', round(time.time() - t, 1), 's', {k: tuple(sd[k].shape) for k in ks}, flush=True)
PY
  grep -q 'SMOKE mmap OK' $OUT/smoke.txt || fail smoke-marker
  say "PORT penuh + sanity 20 klip nhi (cpu)"
  PD=cpu; [ "$GPU_ADA" = 1 ] && PD=cuda
  $PY $JOB/port_ctc7b.py --ckpt $CK --spm $LIT_DATA/omniASR_tokenizer_written_v2.model --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --out $LIT_DATA/hf_ctc7b --n-sanity 20 --device $PD --wer-maks 1.0 2>&1 | tee $OUT/port.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "port rc=$rc"; grep -q 'PORT-OK' $OUT/port.txt || fail port-marker
  say "unggah hf_ctc7b ke B2"
  lit_s3 sync $LIT_DATA/hf_ctc7b $S3/hf_ctc7b/ $REG --only-show-errors || fail s3-hf7b
  NB=$(grep -oE 'PORT-OK n=[0-9]+' $OUT/port.txt | grep -oE '[0-9]+'); WR=$(grep -oE 'sanity WER nhi[^:]*: [0-9.]+' $OUT/port.txt | grep -oE '[0-9.]+$')
  [ -n "$NB" ] && [ "$NB" -ge 100 ] || fail port-count-$NB
  selesai "PORT n=$NB wer_nhi=$WR"
fi
# ---------- PHASE=fold ----------
if [ "$PHASE" = fold ]; then
  [ -f $LIT_DATA/hf_ctc7b/config.json ] || { say "tarik hf_ctc7b dari B2"; lit_s3 sync $S3/hf_ctc7b/ $LIT_DATA/hf_ctc7b/ $REG --only-show-errors || fail s3-hf7b-tarik; }
  [ -f $LIT_DATA/hf_ctc7b/config.json ] && [ -f $LIT_DATA/hf_ctc7b/omniASR_tokenizer_written_v2.model ] || fail hf7b-tak-utuh
  DS=$LIT_DATA/ds/ds_campur
  if ! [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ]; then say "unduh paket_latih J3 (10,8 GB, 3 bagian)"; for p in 0 1 2; do lit_s3 cp $S3L/prep_nhi/paket_latih.tar.part$p $LIT_DATA/paket_latih.tar.part$p $REG --only-show-errors || fail s3-paket$p; done; cat $LIT_DATA/paket_latih.tar.part0 $LIT_DATA/paket_latih.tar.part1 $LIT_DATA/paket_latih.tar.part2 > $LIT_DATA/paket_latih.tar && rm -f $LIT_DATA/paket_latih.tar.part?; mkdir -p $LIT_DATA/ds; tar xf $LIT_DATA/paket_latih.tar -C $LIT_DATA/ds || fail paket-tar; rm -f $LIT_DATA/paket_latih.tar; fi
  [ "$(find $DS -name '*.parquet' | wc -l)" -ge 3 ] || fail parquet-kurang
  say "SMOKE latih (6 klip, 2 eval)"
  $PY $JOB/latih_ctc.py --hf $LIT_DATA/hf_ctc7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --out $OUT/smoke --outk $OUT/smoke_out --dev-fold 2/2 --fold-by speaker --oversample 1 --replay-n 4 --maks-latih 6 --eval-maks 2 --epochs 1 --batch-detik 40 --batch-maks 2 --aug 0 --r 8 --alpha 16 --seed 9 2>&1 | tee $OUT/smoke_latih.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "smoke-latih rc=$rc"; grep -q 'CTC-SELESAI' $OUT/smoke_latih.txt || fail smoke-latih-marker
  for K in $(seq 1 ${N_FOLD:-2}); do
    mkdir -p $OUT/foldctc/$K
    say "FOLDCTC $K/${N_FOLD:-2} r=${LORA_R:-32} lr_lora=${LR_LORA:-2e-4} lr_head=${LR_HEAD:-5e-5} oversample=${OVERSAMPLE:-5} replay=${REPLAY_N:-2000} aug=${AUG:-0.8} eq=${AUG_EQ:-1}"
    $PY $JOB/latih_ctc.py --hf $LIT_DATA/hf_ctc7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --out $LIT_DATA/out_ctc7b_fold_$K --outk $OUT/foldctc/$K --dev-fold $K/${N_FOLD:-2} --fold-by speaker --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} --epochs ${EPOCHS_CTC:-1} --lr-lora ${LR_LORA:-2e-4} --lr-head ${LR_HEAD:-5e-5} --r ${LORA_R:-32} --alpha ${LORA_ALPHA:-64} --batch-detik ${BATCH_DETIK:-120} --batch-maks ${BATCH_MAKS:-8} --warmup 20 --aug ${AUG:-0.8} --aug-eq ${AUG_EQ:-1} --sasaran ${LORA_SASARAN:-q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense} 2>&1 | tee -a $OUT/foldctc/$K/train_stdout.txt; rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] || fail "foldctc-$K rc=$rc"; grep -q 'CTC-SELESAI' $OUT/foldctc/$K/train_stdout.txt || fail foldctc-marker-$K
    lit_s3 sync $LIT_DATA/out_ctc7b_fold_$K "$OUTS3/foldctc_$K" $REG --only-show-errors --exclude 'state.pt' || fail s3-foldctc-$K
  done
  $PY - <<'PY' 2>&1 | tee $OUT/ringkasan_ctc.txt
import json, os; LD = os.environ['LIT_DATA']
for K in (1, 2):
    p = f"{LD}/out_ctc7b_fold_{K}/metrics.json"
    if not os.path.exists(p): print(f'FOLDCTC {K}: tak ada metrics'); continue
    m = json.load(open(p)); print(f"FOLDCTC-GABUNGAN fold {K} n={m.get('n_eval', '?')} ep0={m['ep0']} best={m.get('best')}")
print('FOLDCTC-SELESAI n=337')
PY
  grep -q 'FOLDCTC-SELESAI n=337' $OUT/ringkasan_ctc.txt || fail ringkasan-marker
  selesai "FOLDCTC n=337 $(grep FOLDCTC-GABUNGAN $OUT/ringkasan_ctc.txt | head -2 | tr '\n' ';' | cut -c1-160)"
fi

# ---------- PHASE=ctclm (29 Sep RENCANA-V29 amandemen 1) ----------
# CTC-7B fold 15 Sep (RUNID CTC_SRC) + KenLM n-gram (SLR92+WSP+dev fold-latih) via pyctcdecode → hyp per (alpha,beta) utk uji ROVER pemilih ($0 lokal). Tanpa latih.
if [ "$PHASE" = ctclm ]; then
  CTC_SRC=${CTC_SRC:-20260914T181724}
  [ -f $LIT_DATA/hf_ctc7b/config.json ] || { say "tarik hf_ctc7b dari B2"; lit_s3 sync $S3/hf_ctc7b/ $LIT_DATA/hf_ctc7b/ $REG --only-show-errors || fail s3-hf7b-tarik; }
  [ -f $LIT_DATA/hf_ctc7b/config.json ] && [ -f $LIT_DATA/hf_ctc7b/omniASR_tokenizer_written_v2.model ] || fail hf7b-tak-utuh
  DS=$LIT_DATA/ds/ds_campur
  if ! [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ]; then say "unduh paket_latih J3 (10,8 GB, 3 bagian)"; for p in 0 1 2; do lit_s3 cp $S3L/prep_nhi/paket_latih.tar.part$p $LIT_DATA/paket_latih.tar.part$p $REG --only-show-errors || fail s3-paket$p; done; cat $LIT_DATA/paket_latih.tar.part0 $LIT_DATA/paket_latih.tar.part1 $LIT_DATA/paket_latih.tar.part2 > $LIT_DATA/paket_latih.tar && rm -f $LIT_DATA/paket_latih.tar.part?; mkdir -p $LIT_DATA/ds; tar xf $LIT_DATA/paket_latih.tar -C $LIT_DATA/ds || fail paket-tar; rm -f $LIT_DATA/paket_latih.tar; fi
  [ "$(find $DS -name '*.parquet' | wc -l)" -ge 3 ] || fail parquet-kurang
  AM=""; if [ "${AMITH_LM:-0}" = 1 ]; then for c in zaca hidalgo; do lit_s3 sync $S3L/prep_amith/ds_amith/version=0/corpus=$c/ $DS/version=0/corpus=$c/ $REG --only-show-errors || fail s3-amith-$c; [ "$(find $DS/version=0/corpus=$c -name '*.parquet' | wc -l)" -ge 1 ] || fail amith-$c-kosong; done; export BUANG_EJ=1; AM="--amith 1"; say "AMITH_LM=1: teks Zacatlán+Hidalgo masuk LM (BUANG_EJ=1)"; fi   # 1 Okt (sesi jv)
  for K in 1 2; do lit_s3 sync $S3V2/k_ctc7b/$CTC_SRC/foldctc_$K/ $LIT_DATA/foldctc_$K/ $REG --only-show-errors --exclude '*_last*' || fail s3-foldctc-$K; [ -f $LIT_DATA/foldctc_$K/lora_best.safetensors ] && [ -f $LIT_DATA/foldctc_$K/head_best.safetensors ] || fail foldctc-tak-utuh-$K; done
  if [ ! -x $LIT_DATA/lm/bin/lmplz ] || ldd $LIT_DATA/lm/bin/lmplz 2>/dev/null | grep -q "not found"; then   # 29 Sep: lmplz ada tapi pustaka boost hilang (insiden cC) → bangun ulang
    say "bangun kenlm lmplz (sdist PyPI 0.3.0)"; lit_need gcc g++ make cmake curl; lit_need_pkg libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev   # build deps are checked, not installed
    rm -rf "${LIT_DATA:?}"/lm/src; mkdir -p $LIT_DATA/lm/src $LIT_DATA/lm/bin; curl -sSL -o $LIT_DATA/lm/kenlm.tar.gz https://files.pythonhosted.org/packages/02/6e/f4e159cef39ea4ef2244b4aa32857d447d60a5d0ee269e1b1f8d3723c03e/kenlm-0.3.0.tar.gz || fail kenlm-unduh
    tar xzf $LIT_DATA/lm/kenlm.tar.gz -C $LIT_DATA/lm/src --strip-components=1 || fail kenlm-tar
    mkdir -p $LIT_DATA/lm/src/build && cd $LIT_DATA/lm/src/build && cmake .. -DCMAKE_BUILD_TYPE=Release >$LIT_DATA/lm/cmake.log 2>&1 && make -j"$(nproc)" lmplz build_binary >$LIT_DATA/lm/make.log 2>&1 || { tail -20 $LIT_DATA/lm/make.log; fail build-kenlm; }
    cp bin/lmplz bin/build_binary $LIT_DATA/lm/bin/; cd $JOB
  fi
  $LIT_DATA/lm/bin/lmplz --help >/dev/null 2>&1; [ -x $LIT_DATA/lm/bin/lmplz ] || fail lmplz-tak-ada
  $PY -c "import pyctcdecode, kenlm" 2>/dev/null || { say "pip pyctcdecode 0.5.0 + kenlm 0.3.0 (versi runtime resmi)"; $PY -m pip install -q "pyctcdecode==0.5.0" "kenlm==0.3.0" || fail pip-ctcdecode; }
  say "SMOKE ctclm (4 klip fold 2, 1 konfigurasi)"
  $PY $JOB/dekode_ctclm.py --hf $LIT_DATA/hf_ctc7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --fold-root $LIT_DATA --lm-bin $LIT_DATA/lm/bin --out $OUT/ctclm_smoke --smoke 4 $AM 2>&1 | tee $OUT/ctclm_smoke.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "smoke-ctclm rc=$rc"; grep -q 'CTCLM-SELESAI n=4' $OUT/ctclm_smoke.txt || fail smoke-ctclm-marker
  rm -f $LIT_DATA/lm/f*_*g.arpa
  say "CTCLM penuh (2 fold, alphas=${ALPHAS:-0.3,0.6,1.0} betas=${BETAS:-0.5,1.5} beam=${BEAM:-64})"
  $PY $JOB/dekode_ctclm.py --hf $LIT_DATA/hf_ctc7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --fold-root $LIT_DATA --lm-bin $LIT_DATA/lm/bin $AM --out $OUT/ctclm --alphas ${ALPHAS:-0.3,0.6,1.0} --betas ${BETAS:-0.5,1.5} --beam ${BEAM:-64} 2>&1 | tee $OUT/ctclm.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "ctclm rc=$rc"; grep -q 'CTCLM-SELESAI n=337' $OUT/ctclm.txt || fail ctclm-marker
  N1=$(cat $OUT/ctclm/1/hyp_greedy.tsv | wc -l); N2=$(cat $OUT/ctclm/2/hyp_greedy.tsv | wc -l); [ $((N1 + N2)) = 337 ] || fail "ctclm-hitung=$((N1 + N2))"
  selesai "CTCLM n=$((N1 + N2)) $(grep -oE 'CTCLM-SELESAI.*' $OUT/ctclm.txt | cut -c1-260)"
fi

# ---------- PHASE=final (29 Sep v29, izin user "Bangun paket") ----------
# CTC-7B final = resep fold 15 Sep persis (oversample 5, replay slr92 2000, AUG 0,8/EQ 1, LoRA r32/a64 + FFN, lm_head, 1 epoch, benih 1) tetapi SEMUA dev (--dev-fold all/1)
# → KenLM 4-gram dari SEMUA teks (SLR92 selaraskan + WSP + dev ×3) → dekode 337 in-sample greedy + a0,3 b0,5 (cek kewarasan) → B2 $OUTS3/final (+ lm_4g.arpa).
if [ "$PHASE" = final ]; then
  CTC_SRC=${CTC_SRC:-20260914T181724}
  [ -f $LIT_DATA/hf_ctc7b/config.json ] || { say "tarik hf_ctc7b dari B2"; lit_s3 sync $S3/hf_ctc7b/ $LIT_DATA/hf_ctc7b/ $REG --only-show-errors || fail s3-hf7b-tarik; }
  [ -f $LIT_DATA/hf_ctc7b/config.json ] && [ -f $LIT_DATA/hf_ctc7b/omniASR_tokenizer_written_v2.model ] || fail hf7b-tak-utuh
  DS=$LIT_DATA/ds/ds_campur
  if ! [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ]; then say "unduh paket_latih J3 (10,8 GB, 3 bagian)"; for p in 0 1 2; do lit_s3 cp $S3L/prep_nhi/paket_latih.tar.part$p $LIT_DATA/paket_latih.tar.part$p $REG --only-show-errors || fail s3-paket$p; done; cat $LIT_DATA/paket_latih.tar.part0 $LIT_DATA/paket_latih.tar.part1 $LIT_DATA/paket_latih.tar.part2 > $LIT_DATA/paket_latih.tar && rm -f $LIT_DATA/paket_latih.tar.part?; mkdir -p $LIT_DATA/ds; tar xf $LIT_DATA/paket_latih.tar -C $LIT_DATA/ds || fail paket-tar; rm -f $LIT_DATA/paket_latih.tar; fi
  [ "$(find $DS -name '*.parquet' | wc -l)" -ge 3 ] || fail parquet-kurang
  if [ ! -x $LIT_DATA/lm/bin/lmplz ] || ldd $LIT_DATA/lm/bin/lmplz 2>/dev/null | grep -q "not found"; then   # 29 Sep: lmplz ada tapi pustaka boost hilang (insiden cC) → bangun ulang
    say "bangun kenlm lmplz (sdist PyPI 0.3.0)"; lit_need gcc g++ make cmake curl; lit_need_pkg libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev   # build deps are checked, not installed
    rm -rf "${LIT_DATA:?}"/lm/src; mkdir -p $LIT_DATA/lm/src $LIT_DATA/lm/bin; curl -sSL -o $LIT_DATA/lm/kenlm.tar.gz https://files.pythonhosted.org/packages/02/6e/f4e159cef39ea4ef2244b4aa32857d447d60a5d0ee269e1b1f8d3723c03e/kenlm-0.3.0.tar.gz || fail kenlm-unduh
    tar xzf $LIT_DATA/lm/kenlm.tar.gz -C $LIT_DATA/lm/src --strip-components=1 || fail kenlm-tar
    mkdir -p $LIT_DATA/lm/src/build && cd $LIT_DATA/lm/src/build && cmake .. -DCMAKE_BUILD_TYPE=Release >$LIT_DATA/lm/cmake.log 2>&1 && make -j"$(nproc)" lmplz build_binary >$LIT_DATA/lm/make.log 2>&1 || { tail -20 $LIT_DATA/lm/make.log; fail build-kenlm; }
    cp bin/lmplz bin/build_binary $LIT_DATA/lm/bin/; cd $JOB
  fi
  $LIT_DATA/lm/bin/lmplz --help >/dev/null 2>&1; [ -x $LIT_DATA/lm/bin/lmplz ] || fail lmplz-tak-ada
  $PY -c "import pyctcdecode, kenlm" 2>/dev/null || { say "pip pyctcdecode 0.5.0 + kenlm 0.3.0 (versi runtime resmi)"; $PY -m pip install -q "pyctcdecode==0.5.0" "kenlm==0.3.0" || fail pip-ctcdecode; }
  if ! [ -f $LIT_DATA/out_ctc7b_final/head_best.safetensors ]; then
    say "LATIH CTC final (semua dev)"; mkdir -p $OUT/final
    $PY $JOB/latih_ctc.py --hf $LIT_DATA/hf_ctc7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --out $LIT_DATA/out_ctc7b_final --outk $OUT/final --dev-fold all/1 --fold-by speaker --oversample 5 --replay-n 2000 --epochs 1 --lr-lora 2e-4 --lr-head 5e-5 --r 32 --alpha 64 --batch-detik 120 --batch-maks 8 --warmup 20 --aug 0.8 --aug-eq 1 --seed 1 --sasaran q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense 2>&1 | tee -a $OUT/final/train_stdout.txt; rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] || fail "final-latih rc=$rc"; grep -q 'CTC-SELESAI' $OUT/final/train_stdout.txt || fail final-latih-marker
  fi
  [ -f $LIT_DATA/out_ctc7b_final/lora_best.safetensors ] && [ -f $LIT_DATA/out_ctc7b_final/head_best.safetensors ] && [ -f $LIT_DATA/out_ctc7b_final/lora.json ] || fail final-tak-utuh
  lit_s3 sync $LIT_DATA/out_ctc7b_final "$OUTS3/final" $REG --only-show-errors --exclude 'state.pt' --exclude '*_last*' || fail s3-final
  say "LM penuh + dekode 337 in-sample (a0,3 b0,5)"
  $PY $JOB/dekode_ctclm.py --hf $LIT_DATA/hf_ctc7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --fold-root $LIT_DATA --final-dir $LIT_DATA/out_ctc7b_final --lm-bin $LIT_DATA/lm/bin --out $OUT/final_lm --alphas 0.3 --betas 0.5 --beam 64 2>&1 | tee $OUT/final_lm.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "final-lm rc=$rc"; grep -q 'CTCLM-SELESAI n=337' $OUT/final_lm.txt || fail final-lm-marker; [ -s $OUT/final_lm/lm_4g.arpa ] || fail final-arpa
  N=$(cat $OUT/final_lm/all/hyp_lm_a0.3_b0.5.tsv | wc -l); [ "$N" = 337 ] || fail "final-hitung=$N"
  selesai "FINAL n=$N $(grep -oE 'CTCLM-SELESAI.*' $OUT/final_lm.txt | cut -c1-200)"
fi

# ---------- PHASE=foldlm (29 Sep, user "jalankan semua tuas"): CTC-7B fold per penutur dgn resep BARU (SELARAS_CTC, REPLAY_WSP) → dekode KenLM grid (ALPHAS×BETAS) ----
if [ "$PHASE" = foldlm ]; then
  CTC_SRC=${CTC_SRC:-20260914T181724}
  [ -f $LIT_DATA/hf_ctc7b/config.json ] || { say "tarik hf_ctc7b dari B2"; lit_s3 sync $S3/hf_ctc7b/ $LIT_DATA/hf_ctc7b/ $REG --only-show-errors || fail s3-hf7b-tarik; }
  [ -f $LIT_DATA/hf_ctc7b/config.json ] && [ -f $LIT_DATA/hf_ctc7b/omniASR_tokenizer_written_v2.model ] || fail hf7b-tak-utuh
  DS=$LIT_DATA/ds/ds_campur
  if ! [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ]; then say "unduh paket_latih J3 (10,8 GB, 3 bagian)"; for p in 0 1 2; do lit_s3 cp $S3L/prep_nhi/paket_latih.tar.part$p $LIT_DATA/paket_latih.tar.part$p $REG --only-show-errors || fail s3-paket$p; done; cat $LIT_DATA/paket_latih.tar.part0 $LIT_DATA/paket_latih.tar.part1 $LIT_DATA/paket_latih.tar.part2 > $LIT_DATA/paket_latih.tar && rm -f $LIT_DATA/paket_latih.tar.part?; mkdir -p $LIT_DATA/ds; tar xf $LIT_DATA/paket_latih.tar -C $LIT_DATA/ds || fail paket-tar; rm -f $LIT_DATA/paket_latih.tar; fi
  [ "$(find $DS -name '*.parquet' | wc -l)" -ge 3 ] || fail parquet-kurang
  if [ ! -x $LIT_DATA/lm/bin/lmplz ] || ldd $LIT_DATA/lm/bin/lmplz 2>/dev/null | grep -q "not found"; then   # 29 Sep: lmplz ada tapi pustaka boost hilang (insiden cC) → bangun ulang
    say "bangun kenlm lmplz (sdist PyPI 0.3.0)"; lit_need gcc g++ make cmake curl; lit_need_pkg libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev   # build deps are checked, not installed
    rm -rf "${LIT_DATA:?}"/lm/src; mkdir -p $LIT_DATA/lm/src $LIT_DATA/lm/bin; curl -sSL -o $LIT_DATA/lm/kenlm.tar.gz https://files.pythonhosted.org/packages/02/6e/f4e159cef39ea4ef2244b4aa32857d447d60a5d0ee269e1b1f8d3723c03e/kenlm-0.3.0.tar.gz || fail kenlm-unduh
    tar xzf $LIT_DATA/lm/kenlm.tar.gz -C $LIT_DATA/lm/src --strip-components=1 || fail kenlm-tar
    mkdir -p $LIT_DATA/lm/src/build && cd $LIT_DATA/lm/src/build && cmake .. -DCMAKE_BUILD_TYPE=Release >$LIT_DATA/lm/cmake.log 2>&1 && make -j"$(nproc)" lmplz build_binary >$LIT_DATA/lm/make.log 2>&1 || { tail -20 $LIT_DATA/lm/make.log; fail build-kenlm; }
    cp bin/lmplz bin/build_binary $LIT_DATA/lm/bin/; cd $JOB
  fi
  $LIT_DATA/lm/bin/lmplz --help >/dev/null 2>&1; [ -x $LIT_DATA/lm/bin/lmplz ] || fail lmplz-tak-ada
  $PY -c "import pyctcdecode, kenlm" 2>/dev/null || { say "pip pyctcdecode 0.5.0 + kenlm 0.3.0 (versi runtime resmi)"; $PY -m pip install -q "pyctcdecode==0.5.0" "kenlm==0.3.0" || fail pip-ctcdecode; }
  X="--selaras ${SELARAS_CTC:-1} --replay-wsp ${REPLAY_WSP:-0}"
  if [ "${TAHAP1:-0}" = 1 ]; then   # 29 Sep tuas D: CTC dua tahap — tahap-1 TANPA dev (SLR92 ${T1_SLR:-20000} + WSP ${T1_WSP:-2400}), lalu fold dimulai dari tahap-1
    if ! [ -f $LIT_DATA/out_ctc7b_st1/head_best.safetensors ]; then
      say "TAHAP-1 CTC (tanpa dev): slr92 ${T1_SLR:-20000} + wsp ${T1_WSP:-2400}"; mkdir -p $OUT/st1
      $PY $JOB/latih_ctc.py --hf $LIT_DATA/hf_ctc7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --out $LIT_DATA/out_ctc7b_st1 --outk $OUT/st1 --dev-fold all/1 --fold-by speaker --oversample 0 --replay-n ${T1_SLR:-20000} --replay-wsp ${T1_WSP:-2400} --selaras ${SELARAS_CTC:-0} --epochs 1 --lr-lora 2e-4 --lr-head 5e-5 --r 32 --alpha 64 --batch-detik 120 --batch-maks 8 --warmup 20 --aug 0.8 --aug-eq 1 --seed 1 --sasaran q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense 2>&1 | tee -a $OUT/st1/train_stdout.txt; rc=${PIPESTATUS[0]}
      [ "$rc" = 0 ] || fail "tahap1 rc=$rc"; grep -q 'CTC-SELESAI' $OUT/st1/train_stdout.txt || fail tahap1-marker
      lit_s3 sync $LIT_DATA/out_ctc7b_st1 "$OUTS3/st1" $REG --only-show-errors --exclude 'state.pt' --exclude '*_last*' || fail s3-st1
    fi
    X="$X --init-dir $LIT_DATA/out_ctc7b_st1"
  fi
  say "SMOKE latih ($X)"
  $PY $JOB/latih_ctc.py --hf $LIT_DATA/hf_ctc7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --out $OUT/smoke --outk $OUT/smoke_out --dev-fold 2/2 --fold-by speaker --oversample 1 --replay-n 4 --maks-latih 6 --eval-maks 2 --epochs 1 --batch-detik 40 --batch-maks 2 --aug 0 --r 8 --alpha 16 --selaras ${SELARAS_CTC:-1} --replay-wsp ${REPLAY_WSP:-0} 2>&1 | tee $OUT/smoke_latih.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "smoke-latih rc=$rc"; grep -q 'CTC-SELESAI' $OUT/smoke_latih.txt || fail smoke-latih-marker
  for K in 1 2; do
    mkdir -p $OUT/foldctc/$K
    if ! [ -f $LIT_DATA/out_ctc7b_fold_$K/head_best.safetensors ] || ! [ -f $LIT_DATA/out_ctc7b_fold_$K/lora.json ]; then
      say "FOLDCTC $K/2 resep baru ($X)"
      $PY $JOB/latih_ctc.py --hf $LIT_DATA/hf_ctc7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --out $LIT_DATA/out_ctc7b_fold_$K --outk $OUT/foldctc/$K --dev-fold $K/2 --fold-by speaker --oversample 5 --replay-n 2000 --epochs 1 --lr-lora 2e-4 --lr-head 5e-5 --r 32 --alpha 64 --batch-detik 120 --batch-maks 8 --warmup 20 --aug 0.8 --aug-eq 1 --seed 1 --sasaran q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense $X 2>&1 | tee -a $OUT/foldctc/$K/train_stdout.txt; rc=${PIPESTATUS[0]}
      [ "$rc" = 0 ] || fail "foldctc-$K rc=$rc"; grep -q 'CTC-SELESAI' $OUT/foldctc/$K/train_stdout.txt || fail foldctc-marker-$K
    fi
    lit_s3 sync $LIT_DATA/out_ctc7b_fold_$K "$OUTS3/foldctc_$K" $REG --only-show-errors --exclude 'state.pt' --exclude '*_last*' || fail s3-foldctc-$K
    rm -rf "${LIT_DATA:?}"/foldctc_$K; ln -s $LIT_DATA/out_ctc7b_fold_$K $LIT_DATA/foldctc_$K
  done
  say "CTCLM fold baru (alphas=${ALPHAS:-0.1,0.2,0.3} betas=${BETAS:-0.0,0.5,1.0})"
  $PY $JOB/dekode_ctclm.py --hf $LIT_DATA/hf_ctc7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --fold-root $LIT_DATA --lm-bin $LIT_DATA/lm/bin --out $OUT/ctclm --alphas ${ALPHAS:-0.1,0.2,0.3} --betas ${BETAS:-0.0,0.5,1.0} --beam ${BEAM:-64} 2>&1 | tee $OUT/ctclm.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "ctclm rc=$rc"; grep -q 'CTCLM-SELESAI n=337' $OUT/ctclm.txt || fail ctclm-marker
  selesai "FOLDLM n=337 $X $(grep -oE 'CTCLM-SELESAI.*' $OUT/ctclm.txt | cut -c1-240)"
fi
