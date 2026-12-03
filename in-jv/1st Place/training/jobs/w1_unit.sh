#!/bin/bash
# W1-UNIT (28 Sep 2026; user "kandidat utama bisakah dikembangkan? anggota baru beda keluarga") — dump W1 w2v-BERT CTC + KenLM jv PER UNIT ≤28 dtk
# (136_w1_unit.py) pada 372 klip dev utk evaluator 128 (anggota 'oa'-style). Blok disk/marker/dev = qwen_tag.sh; venv = w1_w2vbert.sh (pyctcdecode 0.5.0 + kenlm 0.3.0
# = versi runtime resmi). Aset: W1 final lomba/v2/w1_w2vbert/20260910T1940w1/final (2,42 GB) + LM lomba/v2/w2_skor/20260911T0900w2/out/jv_5g.bin.
# Env: RUNID [CFG=greedy,a0.3_b-1.0,a0.5_b-1.0]. Marker W1_UNIT_DONE/FAIL-<RUNID> (DONE bawa n= jumlah unit per konfigurasi).
# DOKCEK (28 Sep): 60_ctc_w2vbert.py (transformers 4.57 Wav2Vec2BertForCTC/Wav2Vec2BertProcessor, processor(audio, sampling_rate=16000) → input_features;
#   pyctcdecode.build_ctcdecoder(labels, kenlm_model_path, alpha, beta), decode(beam_width=64)); w2_skor/out/sapuan.json: terbaik b64_a0.3_be-1.0 WER 0,2392 (greedy 0,2816);
#   lib_segmen.segmen(y, 16000, maks=28) = pemotong unit paket (123_qwen_tag.py); venv = w1_w2vbert.sh (pyctcdecode 0.5.0 + kenlm 0.3.0 = versi runtime resmi).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
RUNID="${RUNID:?RUNID wajib}"; NAME=w1_unit; S3=$LIT_STORE/lomba/v2; S3N=$LIT_STORE/lomba
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out/w1_unit_$RUNID; CFG="${CFG:-greedy,a0.3_b-1.0,a0.5_b-1.0}"
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/W1_UNIT_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $LIT_DATA/out ] && lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; exit 1; }
mkdir -p $OUT $LIT_DATA/out $LIT_DATA/models
lit_s3 ls "$MARK/W1_UNIT_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 20 ] || fail=disk fail "disk ${AVAIL}G<20G (W1 2,4 GB + venv 8 + dev 0,1)"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; lit_need ffmpeg gcc g++ make; lit_need_pyh   # system packages are checked, not installed
nvidia-smi -L || fail deps-gpu
if [ ! -f $LIT_DATA/venv_w1/.ok ]; then
  rm -rf "${LIT_DATA:?}"/venv_w1
  lit_venv $LIT_DATA/venv_w1 && $LIT_DATA/venv_w1/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_w1/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $LIT_DATA/venv_w1/bin/pip install -q "transformers==4.57.6" "accelerate>=0.26.0" "librosa" "soundfile" "numpy" "pyctcdecode==0.5.0" "kenlm==0.3.0" || fail pip
  touch $LIT_DATA/venv_w1/.ok
fi
export PATH=$LIT_DATA/venv_w1/bin:$PATH; export HF_HOME=$LIT_DATA/hf; export PYTHONUNBUFFERED=1
python -c "import torch, transformers, pyctcdecode, kenlm; from transformers import Wav2Vec2BertForCTC; assert torch.cuda.is_available(); print('deps ok', torch.__version__, transformers.__version__)" || fail deps-cuda
if [ ! -f $LIT_DATA/models/w1/.ok ]; then lit_s3 sync "$S3/w1_w2vbert/20260910T1940w1/final" $LIT_DATA/models/w1 $REG --only-show-errors || fail s3-w1; [ -f $LIT_DATA/models/w1/config.json ] || fail w1-config; touch $LIT_DATA/models/w1/.ok; fi
[ -f $LIT_DATA/models/jv_5g.bin ] || lit_s3 cp "$S3/w2_skor/20260911T0900w2/out/jv_5g.bin" $LIT_DATA/models/jv_5g.bin $REG --only-show-errors || fail s3-lm
# unigram = main.py paket (LIT_UNIGRAM, semua baris) & sapuan w2_skor 0,2392 (77.336 kata); run 17w1u tanpa unigram = tak setia paket (28 Sep 17:4x)
[ -f $LIT_DATA/models/unigrams.txt ] || lit_s3 cp "$S3/w2_skor/20260911T0900w2/out/unigrams.txt" $LIT_DATA/models/unigrams.txt $REG --only-show-errors || fail s3-unigram
NUNI=$(grep -c . $LIT_DATA/models/unigrams.txt); [ "$NUNI" -ge 70000 ] || fail "unigram-${NUNI}"
if [ ! -d $LIT_DATA/dev/indonesian_dev/clips ]; then
  lit_s3 cp "$S3N/devset.tar.gz" $LIT_DATA/devset.tar.gz $REG --only-show-errors || fail s3-devset
  mkdir -p $LIT_DATA/dev && tar -xzf $LIT_DATA/devset.tar.gz -C $LIT_DATA/dev || fail untar-devset
fi
[ "$(ls $LIT_DATA/dev/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
J=$JOB/kemas
say "SMOKE 3 klip"; python $J/136_w1_unit.py --clips $LIT_DATA/dev/indonesian_dev/clips --ids $J/ids_dev_all.txt --ckpt $LIT_DATA/models/w1 --lm $LIT_DATA/models/jv_5g.bin --unigram $LIT_DATA/models/unigrams.txt --out $OUT/smoke --lib $J --cfg "$CFG" --limit 3 > $OUT/smoke.log 2>&1 || { tail -5 $OUT/smoke.log >> $LOG; fail smoke; }; grep -v -E "^\s*$" $OUT/smoke.log | tail -8 >> $LOG
for c in ${CFG//,/ }; do [ "$(grep -c . $OUT/smoke/w1_$c.jsonl)" = 3 ] || fail "smoke-$c"; done
grep -q -E "^unigram [1-9][0-9]{4,}" $OUT/smoke.log || fail smoke-unigram-tak-termuat
say "FULL 372 klip"; python $J/136_w1_unit.py --clips $LIT_DATA/dev/indonesian_dev/clips --ids $J/ids_dev_all.txt --ckpt $LIT_DATA/models/w1 --lm $LIT_DATA/models/jv_5g.bin --unigram $LIT_DATA/models/unigrams.txt --out $OUT --lib $J --cfg "$CFG" 2>&1 | grep -v -E "^\s*$" | tail -8 >> $LOG || fail full
RINGKAS=""; NTOT=0; for c in ${CFG//,/ }; do f=$OUT/w1_$c.jsonl; [ "$(grep -c . $f)" = 372 ] || fail "baris-$c"; NU=$(python -c "import json;print(sum(len(json.loads(l)['u']) for l in open('$f')))"); RINGKAS="$RINGKAS $c=$NU"; NTOT=$((NTOT+NU)); done
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
# sha volume = sha salinan B2 (aturan user 6 Sep)
for f in $OUT/w1_*.jsonl; do L=$(sha256sum $f | cut -d' ' -f1); R=$(lit_s3 cp "$OUTS3/out/w1_unit_$RUNID/$(basename $f)" - $REG | sha256sum | cut -d' ' -f1); [ "$L" = "$R" ] || fail "sha-$(basename $f)"; done
echo "DONE n=$NTOT klip=372 unigram=$NUNI sha=ok unit$RINGKAS runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/W1_UNIT_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NTOT unit$RINGKAS"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
