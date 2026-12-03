#!/bin/bash
# W1-SKOR (28 Sep 2026; pra-registrasi RENCANA-V2 23:4x "W1 sebagai hakim akustik sampel Omni") — forced-scoring CTC W1 atas 17 kandidat Omni per unit
# (kemas/137_w1_skor.py) utk dump inti2_B omni_i2_2 & omni_i2_5 (372 klip, 408 unit). Blok disk/marker/dev/venv = w1_unit.sh (LM & unigram tak dipakai).
# Aset: W1 final lomba/v2/w1_w2vbert/20260910T1940w1/final (2,42 GB). Masukan dump: lomba/v2/w1_skor/masukan/<nama>.jsonl (diunggah peluncur jalan_w1_skor.sh).
# Env: RUNID [DUMPS=omni_i2_2,omni_i2_5]. Marker W1_SKOR_DONE/FAIL-<RUNID> (DONE bawa n= jumlah unit). Checkpoint per batch di 137 (parts+fsync; resume = skip batch).
# DOKCEK (28 Sep): 137_w1_skor.py (Wav2Vec2BertForCTC logits → log_softmax → F.ctc_loss reduction=none per kandidat; lib_segmen = pemotong paket;
#   lib_teks.normalize_text = salinan score.py); venv = w1_unit.sh (torch 2.11 cu128, transformers 4.57.6).
RUNID="${RUNID:?RUNID wajib}"; NAME=w1_skor; S3=s3://lomba-arsip-khafid-2026/lomba/v2; S3N=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out/w1_skor_$RUNID; DUMPS="${DUMPS:-omni_i2_2,omni_i2_5}"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/W1_SKOR_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; [ -d /data/out ] && aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""
for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV (volume baru)"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT /data/out /data/models /data/dump
aws s3 ls "$MARK/W1_SKOR_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 20 ] || fail=disk fail "disk ${AVAIL}G<20G (W1 2,4 GB + venv 8 + dev 0,1 + dump 0,1)"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -o DPkg::Lock::Timeout=600 -qq update >/dev/null 2>&1; apt-get -o DPkg::Lock::Timeout=600 -qq install -y ffmpeg python3-venv python3-dev build-essential >/dev/null 2>&1 || fail apt
nvidia-smi -L || fail deps-gpu
if [ ! -f /data/venv_w1/.ok ]; then
  rm -rf /data/venv_w1
  python3 -m venv /data/venv_w1 && /data/venv_w1/bin/pip install -q --upgrade pip && \
  /data/venv_w1/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  /data/venv_w1/bin/pip install -q "transformers==4.57.6" "accelerate>=0.26.0" "librosa" "soundfile" "numpy" || fail pip
  touch /data/venv_w1/.ok
fi
export PATH=/data/venv_w1/bin:$PATH; export HF_HOME=/data/hf; export PYTHONUNBUFFERED=1
python -c "import torch, transformers; from transformers import Wav2Vec2BertForCTC; assert torch.cuda.is_available(); print('deps ok', torch.__version__, transformers.__version__)" || fail deps-cuda
if [ ! -f /data/models/w1/.ok ]; then aws s3 sync "$S3/w1_w2vbert/20260910T1940w1/final" /data/models/w1 $REG --only-show-errors || fail s3-w1; [ -f /data/models/w1/config.json ] || fail w1-config; touch /data/models/w1/.ok; fi
if [ ! -d /data/dev/indonesian_dev/clips ]; then
  aws s3 cp "$S3N/devset.tar.gz" /data/devset.tar.gz $REG --only-show-errors || fail s3-devset
  mkdir -p /data/dev && tar -xzf /data/devset.tar.gz -C /data/dev || fail untar-devset
fi
[ "$(ls /data/dev/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
for nm in ${DUMPS//,/ }; do
  [ -f /data/dump/$nm.jsonl ] || aws s3 cp "$S3/w1_skor/masukan/$nm.jsonl" /data/dump/$nm.jsonl $REG --only-show-errors || fail "s3-dump-$nm"
  [ "$(grep -c . /data/dump/$nm.jsonl)" = 372 ] || fail "dump-$nm-bukan-372"
done
DL=$(for nm in ${DUMPS//,/ }; do printf "/data/dump/%s.jsonl," $nm; done); DL=${DL%,}
J=/root/job/kemas
say "SMOKE 3 klip"; python $J/137_w1_skor.py --clips /data/dev/indonesian_dev/clips --ids $J/ids_dev_all.txt --ckpt /data/models/w1 --dumps $DL --out $OUT/smoke --lib $J --limit 3 > $OUT/smoke.log 2>&1 || { tail -5 $OUT/smoke.log; fail smoke; }
for nm in ${DUMPS//,/ }; do [ "$(grep -c . $OUT/smoke/skor_$nm.jsonl)" = 3 ] || fail "smoke-$nm"; done
# isi smoke DIBUKA: 17 skor per unit, log-peluang ≤ 0, ada yang berhingga (bukan sekadar berkas ada)
python $J/137_cek_skor.py $OUT/smoke $DUMPS >> $LOG 2>&1 || fail smoke-isi
say "FULL 372 klip"; python $J/137_w1_skor.py --clips /data/dev/indonesian_dev/clips --ids $J/ids_dev_all.txt --ckpt /data/models/w1 --dumps $DL --out $OUT --lib $J >> $LOG 2>&1 || fail full
NTOT=0; RINGKAS=""
for nm in ${DUMPS//,/ }; do f=$OUT/skor_$nm.jsonl; [ "$(grep -c . $f)" = 372 ] || fail "baris-$nm"; NU=$(python -c "import json;print(sum(json.loads(l)['n_unit'] for l in open('$f')))"); RINGKAS="$RINGKAS $nm=$NU"; NTOT=$((NTOT+NU)); done
python $J/137_cek_skor.py $OUT $DUMPS >> $LOG 2>&1 || fail full-isi
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
# sha volume = sha salinan B2 (aturan user 6 Sep) → volume boleh dihapus peluncur (--hapus-volume)
for f in $OUT/skor_*.jsonl; do L=$(sha256sum $f | cut -d' ' -f1); R=$(aws s3 cp "$OUTS3/out/w1_skor_$RUNID/$(basename $f)" - $REG | sha256sum | cut -d' ' -f1); [ "$L" = "$R" ] || fail "sha-$(basename $f)"; done
echo "DONE n=$NTOT klip=372 sha=ok unit$RINGKAS runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/W1_SKOR_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NTOT unit$RINGKAS"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
