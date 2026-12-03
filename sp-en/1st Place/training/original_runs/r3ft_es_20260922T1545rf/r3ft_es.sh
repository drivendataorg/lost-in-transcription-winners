#!/bin/bash
# R3FT-ES (22 Sep 2026) — bahan kolam v7: r3ft-LIPAT (SFT dev di atas r3 per lipatan penutur; resep r2ft = 3 ep, lr 3e-5, KL ke r3) + r3 bersih (tempo, beam-8)
# + r3ft PENUH utk paket. Padanan persis bahan evaluator lipat v5/v6 (foldens_es + nbest_es) tetapi inti r2 → r3.
# HIPOTESIS: r3 menambal klip panjang (dev −0,84, devpanjang −1,9) → kolam v7 < kolam v6 di evaluator lipat & lengan panjang. GERBANG di harness/evaluator_v7.py.
# DOKCEK: sft_qwen.py (FA2) & dekode_es.py = jobs/r3_es (lulus 1510r3b); dekode_nbest.py = jobs/nbest_es (lulus 12 Sep); data dev = B2 es/sft_es.tar (sha fec026a7…,
#   155 wav + train_A/B/full.jsonl + eval_A/B.tsv); r3 = B2 r3_es/20260922T1510r3b/r3_final (atau volume spg-r3). Tempo = ffmpeg atempo (jalur paket).
# Env: RUNID. Marker R3FT_ES_DONE/FAIL. RESUME/skip-done per keluaran. SMOKE = 2 step latih fold A + dekode beam 2 klip.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=r3ft_es; S3=s3://lomba-arsip-khafid-2026/lomba/es; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME; VG=/data/venv_gpu; R3=/data/ckpt_r3
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/R3FT_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/R3FT_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || mkfs.ext4 -q -F "$DEV" || fail mkfs; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname)"; AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AV" -ge 25 ] || fail=disk fail "disk /data ${AV}G<25G"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y ffmpeg python3-venv python3-dev build-essential >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done; [ $ok = 1 ] || fail deps-apt
[ -f $VG/.ok ] || { rm -rf $VG; python3 -m venv $VG && $VG/bin/pip install -q --upgrade pip && $VG/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VG/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" datasets soundfile librosa sentencepiece safetensors accelerate numpy einops && $VG/bin/pip install -q --no-deps "$FA_WHL" && touch $VG/.ok; } || fail deps-pip
$VG/bin/python -c "import torch, transformers, qwen_asr, flash_attn; assert torch.cuda.is_available(); print('deps', torch.__version__, transformers.__version__, flash_attn.__version__)" >> $LOG 2>&1 || fail deps-impor
say "bahan"
if [ ! -f $R3/model.safetensors ]; then
  if [ -f /data/train/r3/final/model.safetensors ]; then mkdir -p $R3 && cp /data/train/r3/final/* $R3/; else mkdir -p $R3 && aws s3 sync "$S3/v2/r3_es/20260922T1510r3b/r3_final/" $R3/ $REG --only-show-errors; fi
fi
[ "$(stat -c %s $R3/model.safetensors 2>/dev/null || echo 0)" -gt 4000000000 ] && [ -f $R3/chat_template.json ] || fail r3-tak-utuh
[ -f /data/sft_es/.ok ] || { aws s3 cp $S3/sft_es.tar /data/sft_es.tar $REG --only-show-errors && sha256sum /data/sft_es.tar | grep -q "^fec026a7e0ef2745" && tar xf /data/sft_es.tar -C /data && rm -f /data/sft_es.tar && touch /data/sft_es/.ok; } || fail data-dev
[ "$(ls /data/sft_es/wav | wc -l)" = 155 ] || fail data-count
for F in A B; do EV=/data/sft_es/wav_$F; mkdir -p $EV; for f in $(cut -f1 /data/sft_es/eval_$F.tsv); do [ -s $EV/$f ] || ln -f /data/sft_es/wav/$f $EV/$f || fail "link $F"; done; done
tempo(){  # $1 folder sumber → $1_t$2 (atempo)
  TD=${1}_t$2; mkdir -p $TD; for f in $(ls $1); do [ -s $TD/$f ] || ffmpeg -nostdin -loglevel error -y -i $1/$f -filter:a "atempo=$2" $TD/$f || fail "atempo $2 $f"; done; echo $TD; }
cd $JOB
if [ ! -f $OUT/smoke.ok ]; then
  say "SMOKE"; rm -rf /data/train/smoke
  $VG/bin/python sft_qwen.py --model_path $R3 --teacher_path $R3 --train_file /data/sft_es/train_A.jsonl --output_dir /data/train/smoke --lr 3e-5 --epochs 1 --max_steps 2 --batch_size 2 --grad_acc 1 --p_opus 0 --num_workers 2 --save_minutes 60 > $OUT/smoke_train.txt 2>&1 || { tail -20 $OUT/smoke_train.txt; fail smoke-latih; }
  $VG/bin/python dekode_nbest.py --model $R3 --wav /data/sft_es/wav --out /data/smoke_nb.tsv --beams 8 --nbest 8 --batch 2 --limit 2 >> $LOG 2>&1 || fail smoke-beam
  rm -rf /data/train/smoke /data/smoke_nb.tsv; touch $OUT/smoke.ok
fi
lengkap(){ [ -s "$1" ] && [ "$(cut -f1 "$1" | sort -u | wc -l)" -ge "$2" ]; }
say "r3 bersih: tempo ×4 + beam-8 (155 klip)"
lengkap $OUT/hyp_r3_none.tsv 155 || $VG/bin/python dekode_es.py --model $R3 --wav /data/sft_es/wav --out $OUT/hyp_r3_none.tsv --lang none >> $LOG 2>&1 || fail dek-r3
for t in 0.90 0.95 1.05 1.10; do TD=$(tempo /data/sft_es/wav $t); lengkap $OUT/hyp_r3_t$t.tsv 155 || $VG/bin/python dekode_es.py --model $R3 --wav $TD --out $OUT/hyp_r3_t$t.tsv --lang none >> $LOG 2>&1 || fail dek-r3-t$t; done
lengkap $OUT/nbest_r3_semua.tsv 155 || $VG/bin/python dekode_nbest.py --model $R3 --wav /data/sft_es/wav --out $OUT/nbest_r3_semua.tsv --beams 8 --nbest 8 --batch 4 >> $LOG 2>&1 || fail nb-r3
for F in A B full; do
  N=155; [ $F != full ] && N=$(grep -c . /data/sft_es/eval_$F.tsv)
  OD=/data/train/r3ft_$F
  if [ ! -f $OD/final/model.safetensors ]; then
    say "LATIH r3ft $F (3 ep, lr 3e-5, KL→r3)"
    $VG/bin/python sft_qwen.py --model_path $R3 --teacher_path $R3 --train_file /data/sft_es/train_$F.jsonl --output_dir $OD --lr 3e-5 --epochs 3 --batch_size 4 --grad_acc 4 --p_opus 0 --num_workers 4 --save_minutes 20 > $OUT/latih_$F.txt 2>&1 || { tail -20 $OUT/latih_$F.txt; fail latih-$F; }
  fi
  for f in chat_template.json preprocessor_config.json; do [ -f $OD/final/$f ] || cp $R3/$f $OD/final/; done
  if [ $F = full ]; then aws s3 sync $OD/final "$OUTS3/r3ft_full/" $REG --only-show-errors || fail s3-r3ft-full; say "r3ft penuh → B2"; continue; fi
  EV=/data/sft_es/wav_$F
  lengkap $OUT/hyp_${F}_base.tsv $N || $VG/bin/python dekode_es.py --model $OD/final --wav $EV --out $OUT/hyp_${F}_base.tsv --lang none >> $LOG 2>&1 || fail dek-$F
  for t in 0.90 0.95 1.05; do TD=$(tempo $EV $t); lengkap $OUT/hyp_${F}_$t.tsv $N || $VG/bin/python dekode_es.py --model $OD/final --wav $TD --out $OUT/hyp_${F}_$t.tsv --lang none >> $LOG 2>&1 || fail dek-$F-$t; done
  lengkap $OUT/nbest_$F.tsv $N || $VG/bin/python dekode_nbest.py --model $OD/final --wav $EV --out $OUT/nbest_$F.tsv --beams 8 --nbest 8 --batch 4 >> $LOG 2>&1 || fail nb-$F
  say "fold $F selesai"; rm -rf $OD/checkpoint-*
done
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$(ls $OUT/*.tsv | wc -l) runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/R3FT_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
