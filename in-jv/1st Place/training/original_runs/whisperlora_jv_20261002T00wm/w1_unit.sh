#!/bin/bash
# W1-UNIT (28 Sep 2026; user "kandidat utama bisakah dikembangkan? anggota baru beda keluarga") — dump W1 w2v-BERT CTC + KenLM jv PER UNIT ≤28 dtk
# (136_w1_unit.py) pada 372 klip dev utk evaluator 128 (anggota 'oa'-style). Blok disk/marker/dev = qwen_tag.sh; venv = w1_w2vbert.sh (pyctcdecode 0.5.0 + kenlm 0.3.0
# = versi runtime resmi). Aset: W1 final lomba/v2/w1_w2vbert/20260910T1940w1/final (2,42 GB) + LM lomba/v2/w2_skor/20260911T0900w2/out/jv_5g.bin.
# Env: RUNID [CFG=greedy,a0.3_b-1.0,a0.5_b-1.0]. Marker W1_UNIT_DONE/FAIL-<RUNID> (DONE bawa n= jumlah unit per konfigurasi).
# DOKCEK (28 Sep): 60_ctc_w2vbert.py (transformers 4.57 Wav2Vec2BertForCTC/Wav2Vec2BertProcessor, processor(audio, sampling_rate=16000) → input_features;
#   pyctcdecode.build_ctcdecoder(labels, kenlm_model_path, alpha, beta), decode(beam_width=64)); w2_skor/out/sapuan.json: terbaik b64_a0.3_be-1.0 WER 0,2392 (greedy 0,2816);
#   lib_segmen.segmen(y, 16000, maks=28) = pemotong unit paket (123_qwen_tag.py); venv = w1_w2vbert.sh (pyctcdecode 0.5.0 + kenlm 0.3.0 = versi runtime resmi).
RUNID="${RUNID:?RUNID wajib}"; NAME=w1_unit; S3=s3://lomba-arsip-khafid-2026/lomba/v2; S3N=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out/w1_unit_$RUNID; CFG="${CFG:-greedy,a0.3_b-1.0,a0.5_b-1.0}"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/W1_UNIT_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; [ -d /data/out ] && aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""
for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV (volume baru)"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT /data/out /data/models
aws s3 ls "$MARK/W1_UNIT_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 20 ] || fail=disk fail "disk ${AVAIL}G<20G (W1 2,4 GB + venv 8 + dev 0,1)"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -o DPkg::Lock::Timeout=600 -qq update >/dev/null 2>&1; apt-get -o DPkg::Lock::Timeout=600 -qq install -y ffmpeg python3-venv python3-dev build-essential >/dev/null 2>&1 || fail apt
nvidia-smi -L || fail deps-gpu
if [ ! -f /data/venv_w1/.ok ]; then
  rm -rf /data/venv_w1
  python3 -m venv /data/venv_w1 && /data/venv_w1/bin/pip install -q --upgrade pip && \
  /data/venv_w1/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  /data/venv_w1/bin/pip install -q "transformers==4.57.6" "accelerate>=0.26.0" "librosa" "soundfile" "numpy" "pyctcdecode==0.5.0" "kenlm==0.3.0" || fail pip
  touch /data/venv_w1/.ok
fi
export PATH=/data/venv_w1/bin:$PATH; export HF_HOME=/data/hf; export PYTHONUNBUFFERED=1
python -c "import torch, transformers, pyctcdecode, kenlm; from transformers import Wav2Vec2BertForCTC; assert torch.cuda.is_available(); print('deps ok', torch.__version__, transformers.__version__)" || fail deps-cuda
if [ ! -f /data/models/w1/.ok ]; then aws s3 sync "$S3/w1_w2vbert/20260910T1940w1/final" /data/models/w1 $REG --only-show-errors || fail s3-w1; [ -f /data/models/w1/config.json ] || fail w1-config; touch /data/models/w1/.ok; fi
[ -f /data/models/jv_5g.bin ] || aws s3 cp "$S3/w2_skor/20260911T0900w2/out/jv_5g.bin" /data/models/jv_5g.bin $REG --only-show-errors || fail s3-lm
# unigram = main.py paket (LIT_UNIGRAM, semua baris) & sapuan w2_skor 0,2392 (77.336 kata); run 17w1u tanpa unigram = tak setia paket (28 Sep 17:4x)
[ -f /data/models/unigrams.txt ] || aws s3 cp "$S3/w2_skor/20260911T0900w2/out/unigrams.txt" /data/models/unigrams.txt $REG --only-show-errors || fail s3-unigram
NUNI=$(grep -c . /data/models/unigrams.txt); [ "$NUNI" -ge 70000 ] || fail "unigram-${NUNI}"
if [ ! -d /data/dev/indonesian_dev/clips ]; then
  aws s3 cp "$S3N/devset.tar.gz" /data/devset.tar.gz $REG --only-show-errors || fail s3-devset
  mkdir -p /data/dev && tar -xzf /data/devset.tar.gz -C /data/dev || fail untar-devset
fi
[ "$(ls /data/dev/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
J=/root/job/kemas
say "SMOKE 3 klip"; python $J/136_w1_unit.py --clips /data/dev/indonesian_dev/clips --ids $J/ids_dev_all.txt --ckpt /data/models/w1 --lm /data/models/jv_5g.bin --unigram /data/models/unigrams.txt --out $OUT/smoke --lib $J --cfg "$CFG" --limit 3 > $OUT/smoke.log 2>&1 || { tail -5 $OUT/smoke.log >> $LOG; fail smoke; }; grep -v -E "^\s*$" $OUT/smoke.log | tail -8 >> $LOG
for c in ${CFG//,/ }; do [ "$(grep -c . $OUT/smoke/w1_$c.jsonl)" = 3 ] || fail "smoke-$c"; done
grep -q -E "^unigram [1-9][0-9]{4,}" $OUT/smoke.log || fail smoke-unigram-tak-termuat
say "FULL 372 klip"; python $J/136_w1_unit.py --clips /data/dev/indonesian_dev/clips --ids $J/ids_dev_all.txt --ckpt /data/models/w1 --lm /data/models/jv_5g.bin --unigram /data/models/unigrams.txt --out $OUT --lib $J --cfg "$CFG" 2>&1 | grep -v -E "^\s*$" | tail -8 >> $LOG || fail full
RINGKAS=""; NTOT=0; for c in ${CFG//,/ }; do f=$OUT/w1_$c.jsonl; [ "$(grep -c . $f)" = 372 ] || fail "baris-$c"; NU=$(python -c "import json;print(sum(len(json.loads(l)['u']) for l in open('$f')))"); RINGKAS="$RINGKAS $c=$NU"; NTOT=$((NTOT+NU)); done
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
# sha volume = sha salinan B2 (aturan user 6 Sep) → volume boleh dihapus peluncur (--hapus-volume)
for f in $OUT/w1_*.jsonl; do L=$(sha256sum $f | cut -d' ' -f1); R=$(aws s3 cp "$OUTS3/out/w1_unit_$RUNID/$(basename $f)" - $REG | sha256sum | cut -d' ' -f1); [ "$L" = "$R" ] || fail "sha-$(basename $f)"; done
echo "DONE n=$NTOT klip=372 unigram=$NUNI sha=ok unit$RINGKAS runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/W1_UNIT_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NTOT unit$RINGKAS"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
