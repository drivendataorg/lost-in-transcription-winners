#!/bin/bash
# R3FT-ES (22 Sep 2026) — bahan kolam v7: r3ft-LIPAT (SFT dev di atas r3 per lipatan penutur; resep r2ft = 3 ep, lr 3e-5, KL ke r3) + r3 bersih (tempo, beam-8)
# + r3ft PENUH utk paket. Padanan persis bahan evaluator lipat v5/v6 (foldens_es + nbest_es) tetapi inti r2 → r3.
# HIPOTESIS: r3 menambal klip panjang (dev −0,84, devpanjang −1,9) → kolam v7 < kolam v6 di evaluator lipat & lengan panjang. GERBANG di harness/evaluator_v7.py.
# DOKCEK: sft_qwen.py (FA2) & dekode_es.py = jobs/r3_es (lulus 1510r3b); dekode_nbest.py = jobs/nbest_es (lulus 12 Sep); data dev = B2 es/sft_es.tar (sha fec026a7…,
#   155 wav + train_A/B/full.jsonl + eval_A/B.tsv); r3 = B2 r3_es/20260922T1510r3b/r3_final (atau volume spg-r3). Tempo = ffmpeg atempo (jalur paket).
# Env: RUNID, BASE_B2 (dasar; bawaan r3). Marker R3FT_ES_DONE/FAIL. RESUME/skip-done per keluaran. SMOKE = 2 step latih fold A + dekode beam 2 klip.
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; NAME=r3ft_es; S3=$LIT_STORE/lomba/es; S3L=$LIT_STORE/lomba
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
# 25 Sep: BASE_B2 = checkpoint dasar (bawaan r3 1510r3b = perilaku lama) — mis. r4 (r3+DS-3). Jalur model dasar, keluaran & dir latih PER-RUNID/PER-DASAR
#   (dulu tetap: volume dipakai ulang ⇒ keluaran/model lama bisa terbaca sbg milik run baru). Nama berkas keluaran TETAP (harness membaca hyp_*_base, nbest_*).
BASE_B2="${BASE_B2:-$LIT_STORE/lomba/es/v2/r3_es/20260922T1510r3b/r3_final}"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME/$RUNID; VG=$LIT_DATA/venv_gpu; R3=$LIT_DATA/ckpt_dasar_$(echo "$BASE_B2" | md5sum | cut -c1-10)
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/R3FT_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
lit_s3 ls "$MARK/R3FT_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
mkdir -p $OUT; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname)"; AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AV" -ge 25 ] || fail=disk fail "disk $LIT_DATA ${AV}G<25G"
# 24 Sep (omni_es 2321os GAGAL smoke-latih di 2×RTX PRO): >1 GPU terlihat ⇒ HF Trainer membungkus DataParallel ⇒ LoRA experts peft rusak
#   ("no parameter down_proj"). Latih/dekode hanya di GPU 0 (setara runtime juri 1 GPU).
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0 && echo "[$(date -u +%H:%M:%S)] GPU $NGPU terlihat → CUDA_VISIBLE_DEVICES=0"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
lit_need_pyh; lit_need uv; lit_need ffmpeg gcc g++ make   # release: checks only, installs nothing
[ -f $VG/.ok ] || { rm -rf "${VG:?}"; lit_venv $VG && $VG/bin/pip install -q --upgrade pip && $VG/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VG/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" datasets soundfile librosa sentencepiece safetensors accelerate numpy einops && $VG/bin/pip install -q --no-deps "$FA_WHL" && touch $VG/.ok; } || fail deps-pip
$VG/bin/python -c "import torch, transformers, qwen_asr, flash_attn; assert torch.cuda.is_available(); print('deps', torch.__version__, transformers.__version__, flash_attn.__version__)" >> $LOG 2>&1 || fail deps-impor
say "bahan"
if [ ! -f $R3/model.safetensors ]; then
  mkdir -p $R3 && lit_s3 sync "$BASE_B2/" $R3/ $REG --only-show-errors --exclude "optimizer.pt" --exclude "training_args.bin" --exclude "rng_state*" --exclude "scheduler.pt"
fi
[ "$(stat -c %s $R3/model.safetensors 2>/dev/null || echo 0)" -gt 4000000000 ] && [ -f $R3/chat_template.json ] || fail r3-tak-utuh
# release (repair R10): SFT_SHA = sha256 prefix of sft_es.tar (default: the original archive); a tar rebuilt per the README has its own sha
[ -f $LIT_DATA/sft_es/.ok ] || { lit_s3 cp $S3/sft_es.tar $LIT_DATA/sft_es.tar $REG --only-show-errors && sha256sum $LIT_DATA/sft_es.tar | grep -q "^${SFT_SHA:-fec026a7e0ef2745}" && tar xf $LIT_DATA/sft_es.tar -C $LIT_DATA && rm -f $LIT_DATA/sft_es.tar && touch $LIT_DATA/sft_es/.ok; } || fail data-dev
[ "$(ls $LIT_DATA/sft_es/wav | wc -l)" = 155 ] || fail data-count
for F in A B; do EV=$LIT_DATA/sft_es/wav_$F; mkdir -p $EV; for f in $(cut -f1 $LIT_DATA/sft_es/eval_$F.tsv); do [ -s $EV/$f ] || ln -f $LIT_DATA/sft_es/wav/$f $EV/$f || fail "link $F"; done; done
tempo(){  # $1 folder sumber → $1_t$2 (atempo)
  TD=${1}_t$2; mkdir -p $TD; for f in $(ls $1); do [ -s $TD/$f ] || ffmpeg -nostdin -loglevel error -y -i $1/$f -filter:a "atempo=$2" $TD/$f || fail "atempo $2 $f"; done; echo $TD; }
cd $JOB
if [ ! -f $OUT/smoke.ok ]; then
  say "SMOKE"; rm -rf "${LIT_DATA:?}"/train/smoke
  $VG/bin/python sft_qwen.py --model_path $R3 --teacher_path $R3 --train_file $LIT_DATA/sft_es/train_A.jsonl --output_dir $LIT_DATA/train/smoke --lr 3e-5 --epochs 1 --max_steps 2 --batch_size 2 --grad_acc 1 --p_opus 0 --num_workers 2 --save_minutes 60 > $OUT/smoke_train.txt 2>&1 || { tail -20 $OUT/smoke_train.txt; fail smoke-latih; }
  $VG/bin/python dekode_nbest.py --model $R3 --wav $LIT_DATA/sft_es/wav --out $LIT_DATA/smoke_nb.tsv --beams 8 --nbest 8 --batch 2 --limit 2 >> $LOG 2>&1 || fail smoke-beam
  rm -rf "${LIT_DATA:?}"/train/smoke "${LIT_DATA:?}"/smoke_nb.tsv; touch $OUT/smoke.ok
fi
lengkap(){ [ -s "$1" ] && [ "$(cut -f1 "$1" | sort -u | wc -l)" -ge "$2" ]; }
say "r3 bersih: tempo ×4 + beam-8 (155 klip)"
lengkap $OUT/hyp_r3_none.tsv 155 || $VG/bin/python dekode_es.py --model $R3 --wav $LIT_DATA/sft_es/wav --out $OUT/hyp_r3_none.tsv --lang none >> $LOG 2>&1 || fail dek-r3
for t in 0.90 0.95 1.05 1.10; do TD=$(tempo $LIT_DATA/sft_es/wav $t); lengkap $OUT/hyp_r3_t$t.tsv 155 || $VG/bin/python dekode_es.py --model $R3 --wav $TD --out $OUT/hyp_r3_t$t.tsv --lang none >> $LOG 2>&1 || fail dek-r3-t$t; done
lengkap $OUT/nbest_r3_semua.tsv 155 || $VG/bin/python dekode_nbest.py --model $R3 --wav $LIT_DATA/sft_es/wav --out $OUT/nbest_r3_semua.tsv --beams 8 --nbest 8 --batch 4 >> $LOG 2>&1 || fail nb-r3
for F in A B full; do
  N=155; [ $F != full ] && N=$(grep -c . $LIT_DATA/sft_es/eval_$F.tsv)
  OD=$LIT_DATA/train/${RUNID}_r3ft_$F
  if [ ! -f $OD/final/model.safetensors ]; then
    say "LATIH r3ft $F (3 ep, lr 3e-5, KL→r3)"
    $VG/bin/python sft_qwen.py --model_path $R3 --teacher_path $R3 --train_file $LIT_DATA/sft_es/train_$F.jsonl --output_dir $OD --lr 3e-5 --epochs 3 --batch_size 4 --grad_acc 4 --p_opus 0 --num_workers 4 --save_minutes 20 > $OUT/latih_$F.txt 2>&1 || { tail -20 $OUT/latih_$F.txt; fail latih-$F; }
  fi
  for f in chat_template.json preprocessor_config.json; do [ -f $OD/final/$f ] || cp $R3/$f $OD/final/; done
  if [ $F = full ]; then lit_s3 sync $OD/final "$OUTS3/r3ft_full/" $REG --only-show-errors || fail s3-r3ft-full; say "r3ft penuh → B2"; continue; fi
  EV=$LIT_DATA/sft_es/wav_$F
  lengkap $OUT/hyp_${F}_base.tsv $N || $VG/bin/python dekode_es.py --model $OD/final --wav $EV --out $OUT/hyp_${F}_base.tsv --lang none >> $LOG 2>&1 || fail dek-$F
  for t in 0.90 0.95 1.05; do TD=$(tempo $EV $t); lengkap $OUT/hyp_${F}_$t.tsv $N || $VG/bin/python dekode_es.py --model $OD/final --wav $TD --out $OUT/hyp_${F}_$t.tsv --lang none >> $LOG 2>&1 || fail dek-$F-$t; done
  lengkap $OUT/nbest_$F.tsv $N || $VG/bin/python dekode_nbest.py --model $OD/final --wav $EV --out $OUT/nbest_$F.tsv --beams 8 --nbest 8 --batch 4 >> $LOG 2>&1 || fail nb-$F
  say "fold $F selesai"; rm -rf "${OD:?}"/checkpoint-*
done
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$(ls $OUT/*.tsv | wc -l) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/R3FT_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
