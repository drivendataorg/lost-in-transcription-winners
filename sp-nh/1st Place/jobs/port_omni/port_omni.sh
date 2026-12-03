#!/bin/bash
# PORT omniASR_LLM_7B_v2 → OmniHF (box CPU x86_64, 128 GB RAM): ckpt fp32 dari cache S3, referensi (keys/info/ref_omni/antara_*.pt/clips) dari job omni_ref,
# jalankan port_omni.py (mapping+permute+fidelitas), hasil bf16 safetensors → S3 lomba/nah/hf_omni7b/. Resume/skip-done: unduhan dilewati bila ada. Marker PORT_OMNI_DONE/FAIL. DENYUT = log per klip.
# DOKCEK: omni_hf.py/port_omni.py (spesifikasi dari sumber fairseq2 0.6 + omnilingual 0.2.0: RoPE interleaved, RMSNorm 1e-5, GLU, sintaks LID); transformers 4.57.6 = runtime resmi.
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop background loops when the job ends (the cloud VM used to power off)
RUNID="${RUNID:?RUNID wajib}"; REF_RUN="${REF_RUN:-20260902T1330}"; NAME=port_omni; S3=$LIT_STORE/lomba/nah; REG=""   # bucket = local folder $LIT_STORE (lit_s3)
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; W=$LIT_DATA/port_omni; OUT=$W/out; REF=$W/ref; VENV=$LIT_DATA/venv_port; mkdir -p $OUT   # outputs and references outside the repo (were $JOB/out, $REF)
exec > >(tee -a "$LOG") 2>&1   # job log (the cloud launcher used to capture it)
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/fail_$RUNID.txt "$MARK/PORT_OMNI_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; exit 1; }
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 80 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<80G"
say deps; lit_need python3
DEV=cpu; nvidia-smi -L >/dev/null 2>&1 && DEV=cuda; say "device=$DEV"; IDX=cpu; [ "$DEV" = cuda ] && IDX=cu128
lit_venv $VENV && $VENV/bin/pip install -q --upgrade pip && $VENV/bin/pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/$IDX && $VENV/bin/pip install -q "transformers==4.57.6" safetensors sentencepiece soundfile numpy || fail pip
$VENV/bin/python -c "import torch, transformers; print('deps ok', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())" || fail deps-impor; [ "$DEV" = cpu ] || $VENV/bin/python -c "import torch; assert torch.cuda.is_available()" || fail cuda-tak-terlihat
say "bahan: ckpt (cache S3) + referensi"; mkdir -p $LIT_DATA/cache; lit_s3 sync $S3/cache/fairseq2 $LIT_DATA/cache/fairseq2 $REG --only-show-errors --exclude "*" --include "*omniASR_tokenizer*" --include "*omniASR-LLM-7B-v2.pt" || fail s3-cache
CK=$(find $LIT_DATA/cache/fairseq2 -name 'omniASR-LLM-7B-v2.pt' | head -1); [ -n "$CK" ] || fail ckpt-tak-ada; ls -l $CK | tee -a $OUT/bahan.txt
mkdir -p $REF; [ ! -d $S3/omni_ref/$REF_RUN/out ] || lit_s3 sync $S3/omni_ref/$REF_RUN/out/ $REF/ $REG --only-show-errors || fail s3-ref; [ ! -d $S3/omni_ref/klip ] || lit_s3 sync $S3/omni_ref/klip/ $REF/clips/ $REG --only-show-errors || fail s3-ref-klip   # release: the omni_ref outputs in the store are optional
[ -f $REF/info.json ] || [ ! -f $JOB/ref_$REF_RUN/info.json ] || cp $JOB/ref_$REF_RUN/info.json $REF/   # release: info.json of the reference run used is in this repository (ref_20260902T1330/)
[ -f $REF/info.json ] || fail ref-info-tak-ada   # info.json (model configuration) is required; the rest only feeds the fidelity check
if [ -f $REF/ref_omni.tsv ]; then [ "$(ls $REF/clips 2>/dev/null | wc -l)" = 6 ] || fail ref-tak-utuh; else say "reference outputs not found: fidelity check skipped (only info.json is required)"; fi
say "SMOKE port (1 klip, tanpa simpan)"; cd $JOB; timeout 3000 $VENV/bin/python port_omni.py --ckpt $CK --ref $REF --out $OUT/smoke --device $DEV --dtype float32 --spm omniASR_tokenizer_written_v2.model --limit 1 --no-save 2>&1 | tee $OUT/smoke.log; grep -q "PORT-SMOKE" $OUT/smoke.log || fail smoke-port
say "FULL PORT (DENYUT per klip di log)"; timeout 7000 $VENV/bin/python port_omni.py --ckpt $CK --ref $REF --out $OUT/hf_omni7b --device $DEV --dtype float32 --spm omniASR_tokenizer_written_v2.model 2>&1 | tee $OUT/port.log; rc=${PIPESTATUS[0]}
grep -qE 'PORT-OK|PORT-PARTIAL' $OUT/port.log || fail "port rc=$rc"
n=$(grep -c 'OK  ' $OUT/port.log); say "fidelitas transkrip identik: $n/6"
say "unggah hf_omni7b ke S3"; lit_s3 sync $OUT/hf_omni7b $S3/hf_omni7b/ $REG --only-show-errors || fail s3-hf; du -sh $OUT/hf_omni7b | tee -a $OUT/bahan.txt
rm -rf "${OUT:?}"/hf_omni7b   # jangan ikut sync out/ (sudah di S3)
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=6 identik=$n $(grep -oE 'PORT-(OK|PARTIAL[^ ]*)' $OUT/port.log | tail -1) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/PORT_OMNI_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=6 $(cat $LIT_DATA/tmp/done_$RUNID.txt)"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
