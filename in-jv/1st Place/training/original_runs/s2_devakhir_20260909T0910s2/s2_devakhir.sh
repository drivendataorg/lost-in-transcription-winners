#!/bin/bash
# S2 — TAHAP AKHIR DI DEV ("dev-last", ide user 28 Agu): fine-tune singkat model yang sudah jadi hanya pada manifest dev (TRAINF), lr kecil, KL ke model awal (teacher = model itu sendiri),
# lalu eval di DF. Env: MODEL=<subdir /data/train dgn final/>, TRAINF=<manifest latih, mis. dev_foldA>, DF=<manifest uji, mis. dev_foldB>, EPOCHS2 (8), LR2 (1e-5), KL0 (0,5).
# HIPOTESIS (sebelum jalan): fold B (model foldB_20260827T223558, tahap akhir pada percakapan 2 = 78 klip) diuji di percakapan 5 (294 klip): WER turun 0,5–1,5 poin, terutama kelas varian ejaan/elipsis/filler;
#   DITOLAK bila kata Jawa naik atau WER tidak turun. Marker: S2_DEVAKHIR_DONE/FAIL-<RUNID>. DOKCEK: 30_sft_qwen (--teacher_path kosong → guru = model_path; KL alpha0→0 cosine).
set -u
RUNID="${RUNID:?RUNID wajib}"; MODEL="${MODEL:?MODEL wajib}"; TRAINF="${TRAINF:?TRAINF wajib}"; DF="${DF:?DF wajib}"; EPOCHS2="${EPOCHS2:-8}"; LR2="${LR2:-1e-5}"; KL0="${KL0:-0.5}"; FOLD="${FOLD:-s2}"; NAME=s2_devakhir; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 fold=$FOLD runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/S2_DEVAKHIR_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
if [ -e /dev/disk/by-id/google-data ]; then DEV=/dev/disk/by-id/google-data; else
  ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done; fi
[ -n "$DEV" ] || fail no-data-disk; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
# BERSIH-CKPT (28 Agu, volume penuh): hapus checkpoint-* dari run yang sudah punya final/.complete (final dipertahankan); juga out_smoke lama
for d in /data/train/*/; do [ -f "$d/final/.complete" ] && rm -rf "$d"/checkpoint-* ; done 2>/dev/null; rm -rf /data/out_smoke/* 2>/dev/null; df -h /data | tail -1
mkdir -p /data/out /data/out_smoke /data/train; rm -rf /data/out/*
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk /data ${AVAIL}G<25G"
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &   # 6 Sep aturan user: volume selalu dipantau
SYNC=$!
say deps; [ -f /data/venv_train/.ok ] || fail "venv_train belum ada (jalankan t0 dulu)"; export PATH=/data/venv_train/bin:$PATH; export HF_HOME=/data/hf; export TOKENIZERS_PARALLELISM=false
M0=/data/train/$MODEL/final; [ -f $M0/.complete ] || fail "model $MODEL tidak ada/utuh"; [ -f /data/manifest/$TRAINF.jsonl ] || fail "manifest $TRAINF tidak ada"; [ -f /data/manifest/$DF.jsonl ] || fail "manifest $DF tidak ada"
say "model=$MODEL latih=$TRAINF ($(grep -c . /data/manifest/$TRAINF.jsonl) baris) uji=$DF epochs=$EPOCHS2 lr=$LR2 kl0=$KL0"; nvidia-smi -L || fail deps-gpu; python -c "import torch, qwen_asr; assert torch.cuda.is_available()" || fail deps-cuda
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); if [ "$MEM" -ge 70000 ]; then BS=8; GA=4; else BS=4; GA=8; fi
say SMOKE; rm -rf /data/out_smoke/*; head -16 /data/manifest/$TRAINF.jsonl > /data/out_smoke/train.jsonl
python /root/job/latih/30_sft_qwen.py --model_path $M0 --train_file /data/out_smoke/train.jsonl --output_dir /data/out_smoke/train --max_steps 3 --batch_size 2 --grad_acc 1 --lr $LR2 --kl_alpha0 $KL0 --save_minutes 0.1 --num_workers 2 --log_steps 1 || fail smoke-train
[ -f /data/out_smoke/train/final/.complete ] || fail smoke-final
python /root/job/latih/eval_dev.py --ckpt /data/out_smoke/train/final --dev_file /data/manifest/$DF.jsonl --tag_dev /root/job/latih/tag_dev.tsv --out /data/out_smoke/eval --limit 6 --langs Indonesian || fail smoke-eval
say "SMOKE lulus"
say FULL; OUTD=/data/train/s2_${MODEL}_$RUNID   # resume otomatis: 30_sft --resume 1 memungut checkpoint terakhir di $OUTD bila VM mati di tengah
python /root/job/latih/30_sft_qwen.py --model_path $M0 --train_file /data/manifest/$TRAINF.jsonl --output_dir $OUTD --epochs $EPOCHS2 --batch_size $BS --grad_acc $GA --lr $LR2 --warmup_ratio 0.1 --kl_alpha0 $KL0 --num_workers 4 --log_steps 5 || fail train
[ -f $OUTD/final/.complete ] || fail final-missing; cp $OUTD/train_info.json /data/out/train_info_s2.json
say EVAL; python /root/job/latih/eval_dev.py --ckpt $OUTD/final --dev_file /data/manifest/$DF.jsonl --tag_dev /root/job/latih/tag_dev.tsv --out /data/out/eval_s2 --langs Indonesian --batch 16 2>&1 | tee -a /data/out/eval_s2.log; [ ${PIPESTATUS[0]} = 0 ] || fail eval
[ -f /data/out/eval_s2/eval.json ] || fail eval-json
aws s3 sync $OUTD/final "$OUTS3/final" $REG --only-show-errors || fail s3-model
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-sync
W=$(python -c "import json;d=json.load(open('/data/out/eval_s2/eval.json'))['hasil'];print(' '.join(f'{k}={v[\"wer\"]}' for k,v in d.items()))")
echo "n=$(grep -c . /data/manifest/$DF.jsonl) model=$MODEL latih=$TRAINF uji=$DF wer $W runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/S2_DEVAKHIR_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$(grep -c . /data/manifest/$DF.jsonl) $W"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
