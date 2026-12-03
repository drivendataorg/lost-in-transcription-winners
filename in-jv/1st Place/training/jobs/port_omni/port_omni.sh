#!/bin/bash
# PORT omniASR_LLM_7B_v2 → OmniHF (box CPU x86_64, 128 GB RAM): ckpt fp32 dari cache S3, referensi (keys/info/ref_omni/antara_*.pt/clips) dari job omni_ref,
# jalankan port_omni.py (mapping+permute+fidelitas), hasil bf16 safetensors → S3 lomba/nah/hf_omni7b/. Resume/skip-done: unduhan dilewati bila ada. Marker PORT_OMNI_DONE/FAIL. DENYUT = log per klip.
# DOKCEK: omni_hf.py/port_omni.py (spesifikasi dari sumber fairseq2 0.6 + omnilingual 0.2.0: RoPE interleaved, RMSNorm 1e-5, GLU, sintaks LID); transformers 4.57.6 = runtime resmi.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; REF_RUN="${REF_RUN:-20260902T1330}"; NAME=port_omni; S3=$LIT_STORE/lomba/nah; REG=""
# work folders under LIT_DATA (the job no longer writes into the repo): OUT = outputs, PW = reference data + venv + checkpoint cache
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; PW=$LIT_DATA/port_omni; OUT=$PW/out_$RUNID; mkdir -p $OUT
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/PORT_OMNI_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; exit 1; }
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 80 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<80G"
say deps; lit_need_pyh   # system packages are checked, not installed (libsndfile comes with the soundfile wheel)
DEV=cpu; nvidia-smi -L >/dev/null 2>&1 && DEV=cuda; say "device=$DEV"; IDX=cpu; [ "$DEV" = cuda ] && IDX=cu128
VP=$PW/venv   # was a venv in the home folder of root
lit_venv $VP && $VP/bin/pip install -q --upgrade pip && $VP/bin/pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/$IDX && $VP/bin/pip install -q "transformers==4.57.6" safetensors sentencepiece soundfile numpy || fail pip
$VP/bin/python -c "import torch, transformers; print('deps ok', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())" || fail deps-impor; [ "$DEV" = cpu ] || $VP/bin/python -c "import torch; assert torch.cuda.is_available()" || fail cuda-tak-terlihat
say "bahan: ckpt (cache S3) + referensi"; mkdir -p $PW/cache; lit_s3 sync $S3/cache/fairseq2 $PW/cache/fairseq2 $REG --only-show-errors --exclude "*" --include "*omniASR_tokenizer*" --include "*omniASR-LLM-7B-v2.pt" || fail s3-cache   # cache was in the home folder of root
CK=$(find $PW/cache/fairseq2 -name 'omniASR-LLM-7B-v2.pt' | head -1); [ -n "$CK" ] || fail ckpt-tak-ada; ls -l $CK | tee -a $OUT/bahan.txt
mkdir -p $PW/ref; [ ! -d $S3/omni_ref/$REF_RUN/out ] || lit_s3 sync $S3/omni_ref/$REF_RUN/out/ $PW/ref/ $REG --only-show-errors || fail s3-ref; [ ! -d $S3/omni_ref/klip ] || lit_s3 sync $S3/omni_ref/klip/ $PW/ref/clips/ $REG --only-show-errors || fail s3-ref-klip   # release: the omni_ref outputs in the store are optional
[ -f $PW/ref/info.json ] || [ ! -f $JOB/ref_$REF_RUN/info.json ] || cp $JOB/ref_$REF_RUN/info.json $PW/ref/   # release: info.json of the reference run used is in this repository (ref_20260902T1330/)
[ -f $PW/ref/info.json ] || fail ref-info-tak-ada   # info.json (model configuration) is required; the rest only feeds the fidelity check
if [ -f $PW/ref/ref_omni.tsv ]; then [ "$(ls $PW/ref/clips 2>/dev/null | wc -l)" = 6 ] || fail ref-tak-utuh; else say "reference outputs not found: fidelity check skipped (only info.json is required)"; fi
say "SMOKE port (1 klip, tanpa simpan)"; cd $JOB; timeout 3000 $VP/bin/python port_omni.py --ckpt $CK --ref $PW/ref --out $OUT/smoke --device $DEV --dtype float32 --spm omniASR_tokenizer_written_v2.model --limit 1 --no-save 2>&1 | tee $OUT/smoke.log; grep -q "PORT-SMOKE" $OUT/smoke.log || fail smoke-port
say "FULL PORT (DENYUT per klip di log)"; timeout 7000 $VP/bin/python port_omni.py --ckpt $CK --ref $PW/ref --out $OUT/hf_omni7b --device $DEV --dtype float32 --spm omniASR_tokenizer_written_v2.model 2>&1 | tee $OUT/port.log; rc=${PIPESTATUS[0]}
grep -qE 'PORT-OK|PORT-PARTIAL' $OUT/port.log || fail "port rc=$rc"
n=$(grep -c 'OK  ' $OUT/port.log); say "fidelitas transkrip identik: $n/6"
cp $JOB/omniASR_tokenizer_written_v2.model $OUT/hf_omni7b/ || fail spm-ke-port   # omni7b_jv reads the tokenizer from the port folder (README, step 4)
say "unggah hf_omni7b ke S3"; lit_s3 sync $OUT/hf_omni7b $S3/hf_omni7b/ $REG --only-show-errors || fail s3-hf; du -sh $OUT/hf_omni7b | tee -a $OUT/bahan.txt
rm -rf "${OUT:?}"/hf_omni7b   # jangan ikut sync out/ (sudah di S3)
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=6 identik=$n $(grep -oE 'PORT-(OK|PARTIAL[^ ]*)' $OUT/port.log | tail -1) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/PORT_OMNI_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=6 $(cat $LIT_DATA/tmp/done.txt)"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
