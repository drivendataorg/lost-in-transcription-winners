#!/bin/bash
# T1 — ADAPTASI TEKS-SAJA decoder (34_teks_denoise) di atas model varian 0 fold yang sama (disk data sama), lalu eval fold dev. Env: FOLD=A|B, T0RUNID=<runid varian 0 di disk ini>.
# Marker: T1_TEKS_DONE/FAIL-<RUNID>. HIPOTESIS (sebelum jalan): kata Jawa/dialek turun ≥5 poin vs varian 0 fold ini; Indonesia tidak naik >1 poin; WER turun di luar CI.
# DOKCEK (27 Agu 2026): 34_teks_denoise memakai util 30_sft_qwen (mask_labels padding-kiri, TimeSave, KLTrainer); batch homogen teks/audio (per_device_batch=1, item = batch);
#  encoder audio beku (nama parameter memuat 'audio' & 'tower'/'encoder'); teks = 21_teks_korpus (209.820 kalimat), Indonesianisasi ind_map.json.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; FOLD="${FOLD:-B}"; T0RUNID="${T0RUNID:?T0RUNID wajib}"; NAME=t1_teks; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 fold=$FOLD runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/T1_TEKS_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }

# BERSIH-CKPT (28 Agu, volume penuh): hapus checkpoint-* dari run yang sudah punya final/.complete (final dipertahankan); juga out_smoke lama
for d in $LIT_DATA/train/*/; do [ -f "$d/final/.complete" ] && rm -rf "${d:?}"/checkpoint-* ; done 2>/dev/null; rm -rf "${LIT_DATA:?}"/out_smoke/* 2>/dev/null; df -h $LIT_DATA | tail -1
mkdir -p $LIT_DATA/out $LIT_DATA/out_smoke $LIT_DATA/train; rm -rf "${LIT_DATA:?}"/out/*
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<25G"
M0=$LIT_DATA/train/fold${FOLD}_${T0RUNID}/final
# 8 Sep: model awal boleh BUKAN keluaran t0 (mis. soup 2 seed di s1_soup/<RUNID>/final_soup) → M0S3 menimpa konvensi; T0RUNID tetap dipakai sbg nama lokal
[ -n "${M0S3:-}" ] && M0=$LIT_DATA/train/${T0RUNID}/final
if [ ! -f $M0/.complete ]; then   # 7 Sep: volume baru → unduh model t0 dari B2 (t0_varian0/<RUNID>/final_fold<FOLD>)
  SRC="${M0S3:-$S3/t0_varian0/$T0RUNID/final_fold$FOLD}"
  say "unduh model awal $T0RUNID dari B2: $SRC"; mkdir -p $M0; lit_s3 sync "$SRC" $M0 $REG --only-show-errors && [ -f $M0/model.safetensors ] && touch $M0/.complete || fail "unduh-model-t0"
fi
DF=dev_fold$FOLD; TF=train_fold$FOLD; [ "$FOLD" = nodev ] && { DF=dev_all; TF=train_nodev; }; [ "$FOLD" = full ] && { DF=dev_all; TF=train_full; }   # 28 Agu: uji ulang di alat bersih (model tanpa dev, uji dev 372)
if [ "$FOLD" = nodev ] && [ ! -f $LIT_DATA/manifest/train_nodev.jsonl ]; then   # 7 Sep: volume baru (d1) belum punya train_nodev (biasanya dibuat t0) → buat dgn saringan & sanity yang sama dgn t0_varian0.sh
  grep -v '"sumber": "dev"' $LIT_DATA/manifest/train_full.jsonl > $LIT_DATA/manifest/train_nodev.jsonl; NR=$(( $(grep -c . $LIT_DATA/manifest/train_full.jsonl) - $(grep -c . $LIT_DATA/manifest/train_nodev.jsonl) ))
  [ "$NR" -ge 372 ] && [ "$NR" -le 3720 ] && [ $((NR % 372)) = 0 ] && [ "$(grep -c '"sumber": "dev"' $LIT_DATA/manifest/train_nodev.jsonl)" = 0 ] || fail "nodev-filter $NR"; say "train_nodev dibuat: buang $NR baris dev"
fi
[ -f $LIT_DATA/manifest/$TF.jsonl ] || fail "manifest fold $FOLD belum ada"
say "fold=$FOLD model0=$M0 disk sisa ${AVAIL}G"
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &   # 6 Sep aturan user: volume selalu dipantau
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; lit_need gcc g++ make ffmpeg; lit_need_pyh   # system packages are checked, not installed
if [ ! -f $LIT_DATA/venv_train/.ok ]; then   # 7 Sep: volume baru (d1) belum punya venv → bangun (salinan blok t0_varian0.sh)
  lit_venv $LIT_DATA/venv_train && $LIT_DATA/venv_train/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_train/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $LIT_DATA/venv_train/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" "datasets" "accelerate" "librosa" "soundfile" "numpy" "huggingface_hub" || fail pip
  touch $LIT_DATA/venv_train/.ok
fi
export PATH=$LIT_DATA/venv_train/bin:$PATH; export HF_HOME=$LIT_DATA/hf; export TOKENIZERS_PARALLELISM=false
[ -f $LIT_DATA/models/base/.ok ] || { python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-ASR-1.7B', local_dir='$LIT_DATA/models/base')" || fail hf-model; touch $LIT_DATA/models/base/.ok; }   # 7 Sep: base utk KL (t0 biasanya yang mengunduh)
nvidia-smi -L || fail deps-gpu; python -c "import torch, qwen_asr; assert torch.cuda.is_available()" || fail deps-cuda; pip freeze > $LIT_DATA/out/freeze-t1.txt
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); if [ "$MEM" -ge 70000 ]; then BT=32; BA=8; else BT=16; BA=4; fi
# --- SMOKE: 4 langkah + checkpoint + eval 6 klip ---
say SMOKE; rm -rf "${LIT_DATA:?}"/out_smoke/*; TEKSF="${TEKSF:-teks_korpus.jsonl}"; export PETA_KORUPSI="${PETA_KORUPSI:-ind_map.json}"   # 31 Agu T2-jv: TEKSF=teks_korpus_jv.jsonl PETA_KORUPSI=varian_map.json
[ -f $JOB/manifest/$TEKSF ] || fail "korpus teks $TEKSF tidak ada di job.tgz"
head -200 $JOB/manifest/$TEKSF > $LIT_DATA/out_smoke/teks.jsonl; head -64 $LIT_DATA/manifest/$TF.jsonl > $LIT_DATA/out_smoke/audio.jsonl
python $JOB/latih/34_teks_denoise.py --model_path $M0 --base_path $LIT_DATA/models/base --text_file $LIT_DATA/out_smoke/teks.jsonl --audio_file $LIT_DATA/out_smoke/audio.jsonl --output_dir $LIT_DATA/out_smoke/train --n_text 96 --bs_text 8 --bs_audio 2 --grad_acc 1 --max_steps 4 --save_minutes 0.1 --num_workers 2 --log_steps 1 || fail smoke-train
[ -f $LIT_DATA/out_smoke/train/final/.complete ] || fail smoke-final
python $JOB/latih/eval_dev.py --ckpt $LIT_DATA/out_smoke/train/final --dev_file $LIT_DATA/manifest/$DF.jsonl --tag_dev $JOB/latih/tag_dev.tsv --out $LIT_DATA/out_smoke/eval --limit 6 --langs Indonesian || fail smoke-eval
say "SMOKE lulus"
rm -rf "${LIT_DATA:?}"/out_smoke/*   # 1 Sep: smoke menulis belasan GB (ckpt ber-optimizer) — buang sebelum kerja penuh (pelajaran t0: disk 27G→0)
# --- KERJA PENUH (resume otomatis) ---
say "FULL (disk sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G)"; OUTD=$LIT_DATA/train/t1_fold${FOLD}_$RUNID
python $JOB/latih/34_teks_denoise.py --model_path $M0 --base_path $LIT_DATA/models/base --text_file $JOB/manifest/$TEKSF --audio_file $LIT_DATA/manifest/$TF.jsonl --output_dir $OUTD --n_text "${NTEXT:-32000}" --bs_text $BT --bs_audio $BA --grad_acc 4 --lr "${LR:-5e-6}" --epochs 1 --kl_alpha0 0.3 --save_minutes 4.5 --num_workers 6 --log_steps 20 2>&1 | tee -a $LIT_DATA/out/train_t1_fold$FOLD.log; [ ${PIPESTATUS[0]} -eq 0 ] || fail train-rc
[ -f $OUTD/final/.complete ] || fail final-missing; cp $OUTD/train_info.json $LIT_DATA/out/train_info_t1_fold$FOLD.json
say EVAL; python $JOB/latih/eval_dev.py --ckpt $OUTD/final --dev_file $LIT_DATA/manifest/$DF.jsonl --tag_dev $JOB/latih/tag_dev.tsv --out $LIT_DATA/out/eval_fold$FOLD --langs Indonesian,None 2>&1 | tee -a $LIT_DATA/out/eval_t1_fold$FOLD.log; [ ${PIPESTATUS[0]} -eq 0 ] || fail eval-rc
[ -f $LIT_DATA/out/eval_fold$FOLD/eval.json ] || fail eval-json
lit_s3 sync $OUTD/final "$OUTS3/final_fold$FOLD" $REG --only-show-errors || fail s3-model
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-sync
W=$(python -c "import json;d=json.load(open('$LIT_DATA/out/eval_fold$FOLD/eval.json'))['hasil'];print(' '.join(f'{k}={v[\"wer\"]}' for k,v in d.items()))")
echo "n=$(grep -c . $LIT_DATA/manifest/$DF.jsonl) fold=$FOLD wer $W runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/T1_TEKS_DONE-$RUNID" $REG || fail s3-marker
say "DONE fold=$FOLD n=$(grep -c . $LIT_DATA/manifest/$DF.jsonl) $W"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
