#!/bin/bash
# S2 — TAHAP AKHIR DI DEV ("dev-last", ide user 28 Agu): fine-tune singkat model yang sudah jadi hanya pada manifest dev (TRAINF), lr kecil, KL ke model awal (teacher = model itu sendiri),
# lalu eval di DF. Env: MODEL=<subdir $LIT_DATA/train dgn final/>, TRAINF=<manifest latih, mis. dev_foldA>, DF=<manifest uji, mis. dev_foldB>, EPOCHS2 (8), LR2 (1e-5), KL0 (0,5).
# HIPOTESIS (sebelum jalan): fold B (model foldB_20260827T223558, tahap akhir pada percakapan 2 = 78 klip) diuji di percakapan 5 (294 klip): WER turun 0,5–1,5 poin, terutama kelas varian ejaan/elipsis/filler;
#   DITOLAK bila kata Jawa naik atau WER tidak turun. Marker: S2_DEVAKHIR_DONE/FAIL-<RUNID>. DOKCEK: 30_sft_qwen (--teacher_path kosong → guru = model_path; KL alpha0→0 cosine).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; MODEL="${MODEL:?MODEL wajib}"; TRAINF="${TRAINF:?TRAINF wajib}"; DF="${DF:?DF wajib}"; EPOCHS2="${EPOCHS2:-8}"; LR2="${LR2:-1e-5}"; KL0="${KL0:-0.5}"; FOLD="${FOLD:-s2}"; NAME=s2_devakhir; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 fold=$FOLD runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/S2_DEVAKHIR_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }

# BERSIH-CKPT (28 Agu, volume penuh): hapus checkpoint-* dari run yang sudah punya final/.complete (final dipertahankan); juga out_smoke lama
for d in $LIT_DATA/train/*/; do [ -f "$d/final/.complete" ] && rm -rf "${d:?}"/checkpoint-* ; done 2>/dev/null; rm -rf "${LIT_DATA:?}"/out_smoke/* 2>/dev/null; df -h $LIT_DATA | tail -1
mkdir -p $LIT_DATA/out $LIT_DATA/out_smoke $LIT_DATA/train; rm -rf "${LIT_DATA:?}"/out/*
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<25G"
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &   # 6 Sep aturan user: volume selalu dipantau
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; lit_need gcc g++ make; lit_need_pyh   # system packages are checked, not installed   # K1: venv/pip butuh python3-dev (Python.h utk triton)
if [ ! -f $LIT_DATA/venv_train/.ok ]; then   # 19 Sep (wasit-lipat): volume baru d1 belum punya venv → bangun (blok sama dgn t0_varian0.sh/t1_teks.sh)
  lit_venv $LIT_DATA/venv_train && $LIT_DATA/venv_train/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_train/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $LIT_DATA/venv_train/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" "datasets" "accelerate" "librosa" "soundfile" "numpy" "huggingface_hub" || fail pip
  touch $LIT_DATA/venv_train/.ok
fi;
# 19 Sep (ATURAN USER: flash-attn 2 dari WHEEL PREBUILT, sdpa dihindari) — wheel sama dgn sft_omni_tf5 (torch 2.11 cu128 cp312), --no-deps + einops
FA_WHL="${FA_WHL:-https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl}"
$LIT_DATA/venv_train/bin/python -c "import flash_attn" 2>/dev/null || { $LIT_DATA/venv_train/bin/pip install -q --no-deps "$FA_WHL" && $LIT_DATA/venv_train/bin/pip install -q einops || fail pip-flash-attn; }
$LIT_DATA/venv_train/bin/python -c "import flash_attn, torch; print('flash_attn', flash_attn.__version__, 'torch', torch.__version__)" >> $LOG 2>&1 || fail impor-flash-attn
export PATH=$LIT_DATA/venv_train/bin:$PATH; export HF_HOME=$LIT_DATA/hf; export TOKENIZERS_PARALLELISM=false
M0=$LIT_DATA/train/$MODEL/final
# 19 Sep (wasit-lipat): M0S3 → unduh model awal dari B2 bila belum ada; TRAINF_S3/DF_S3 → manifest dari B2 (skema = dev_all d1: audio $LIT_DATA/wav/dev/…)
if [ ! -f $M0/.complete ] && [ -n "${M0S3:-}" ]; then say "unduh model awal $M0S3"; mkdir -p $M0; lit_s3 sync "$M0S3" $M0 $REG --only-show-errors && [ -f $M0/model.safetensors ] && touch $M0/.complete || fail unduh-model-awal; fi
mkdir -p $LIT_DATA/manifest
[ -n "${TRAINF_S3:-}" ] && { lit_s3 cp "$TRAINF_S3" $LIT_DATA/manifest/$TRAINF.jsonl $REG --only-show-errors || fail unduh-trainf; }
[ -n "${DF_S3:-}" ] && { lit_s3 cp "$DF_S3" $LIT_DATA/manifest/$DF.jsonl $REG --only-show-errors || fail unduh-df; }
for mf in $TRAINF $DF; do python3 -c "import json,os,sys; b=[l for l in open('$LIT_DATA/manifest/$mf.jsonl') if not os.path.exists(json.loads(l)['audio'])]; sys.exit(len(b))" || fail "audio-hilang-$mf"; done
[ -f $M0/.complete ] || fail "model $MODEL tidak ada/utuh"; [ -f $LIT_DATA/manifest/$TRAINF.jsonl ] || fail "manifest $TRAINF tidak ada"; [ -f $LIT_DATA/manifest/$DF.jsonl ] || fail "manifest $DF tidak ada"
say "model=$MODEL latih=$TRAINF ($(grep -c . $LIT_DATA/manifest/$TRAINF.jsonl) baris) uji=$DF epochs=$EPOCHS2 lr=$LR2 kl0=$KL0"; nvidia-smi -L || fail deps-gpu; python -c "import torch, qwen_asr; assert torch.cuda.is_available()" || fail deps-cuda
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); if [ "$MEM" -ge 70000 ]; then BS=8; GA=4; else BS=4; GA=8; fi
say SMOKE; rm -rf "${LIT_DATA:?}"/out_smoke/*; head -16 $LIT_DATA/manifest/$TRAINF.jsonl > $LIT_DATA/out_smoke/train.jsonl
python $JOB/latih/30_sft_qwen.py --model_path $M0 --train_file $LIT_DATA/out_smoke/train.jsonl --output_dir $LIT_DATA/out_smoke/train --max_steps 3 --batch_size 2 --grad_acc 1 --lr $LR2 --kl_alpha0 $KL0 --save_minutes 0.1 --num_workers 2 --log_steps 1 || fail smoke-train
[ -f $LIT_DATA/out_smoke/train/final/.complete ] || fail smoke-final
grep -qE "LOSS TIDAK BERHINGGA|'loss': '?nan|'grad_norm': '?nan" $LOG && fail smoke-loss-nan   # 19 Sep: NaN SUNGGUHAN saja (baris DENYUT "loss nan" di ringkasan akhir = artefak callback logs.get(default nan) → bukan NaN)
python $JOB/latih/eval_dev.py --ckpt $LIT_DATA/out_smoke/train/final --dev_file $LIT_DATA/manifest/$DF.jsonl --tag_dev $JOB/latih/tag_dev.tsv --out $LIT_DATA/out_smoke/eval --limit 6 --langs Indonesian || fail smoke-eval
say "SMOKE lulus"
say FULL; OUTD=$LIT_DATA/train/s2_${MODEL}_$RUNID   # resume otomatis: 30_sft --resume 1 memungut checkpoint terakhir di $OUTD bila VM mati di tengah
python $JOB/latih/30_sft_qwen.py --model_path $M0 --train_file $LIT_DATA/manifest/$TRAINF.jsonl --output_dir $OUTD --epochs $EPOCHS2 --batch_size $BS --grad_acc $GA --lr $LR2 --warmup_ratio 0.1 --kl_alpha0 $KL0 --num_workers 4 --log_steps 5 || fail train
[ -f $OUTD/final/.complete ] || fail final-missing; cp $OUTD/train_info.json $LIT_DATA/out/train_info_s2.json
say EVAL; python $JOB/latih/eval_dev.py --ckpt $OUTD/final --dev_file $LIT_DATA/manifest/$DF.jsonl --tag_dev $JOB/latih/tag_dev.tsv --out $LIT_DATA/out/eval_s2 --langs Indonesian --batch 16 2>&1 | tee -a $LIT_DATA/out/eval_s2.log; [ ${PIPESTATUS[0]} = 0 ] || fail eval
[ -f $LIT_DATA/out/eval_s2/eval.json ] || fail eval-json
lit_s3 sync $OUTD/final "$OUTS3/final" $REG --only-show-errors || fail s3-model
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-sync
W=$(python -c "import json;d=json.load(open('$LIT_DATA/out/eval_s2/eval.json'))['hasil'];print(' '.join(f'{k}={v[\"wer\"]}' for k,v in d.items()))")
echo "n=$(grep -c . $LIT_DATA/manifest/$DF.jsonl) model=$MODEL latih=$TRAINF uji=$DF wer $W runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/S2_DEVAKHIR_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$(grep -c . $LIT_DATA/manifest/$DF.jsonl) $W"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
