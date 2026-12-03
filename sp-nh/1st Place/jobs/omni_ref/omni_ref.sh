#!/bin/bash
# REFERENSI PORT OMNI (box CPU x86_64): pipeline asli fairseq2 CPU fp32 pada 6 klip dev + dump kunci/config/tensor antara → S3 lomba/nah/omni_ref/<RUNID>/out. Marker OMNI_REF_DONE/FAIL.
# DOKCEK: resep port_nhi/remote.sh run-6 (torch 2.8.0 cpu + omnilingual 0.2.0 --ignore-requires-python + fairseq2==0.6 pt2.8.0/cpu + libsndfile1 + python3-dev utk kenlm; ckpt 7B dari cache S3 lomba/nah/cache/fairseq2). Resume: skip-done via REF-DONE.
# Release: optional. port_omni.sh needs only info.json, and the copy from the run used (REF_RUN=20260902T1330) is in jobs/port_omni/ref_20260902T1330/.
#   Run this job only to regenerate the reference outputs. It reads the 6 dev clips of ref_klip.tsv (16 kHz wav) from $LIT_STORE/lomba/nah/omni_ref/klip/.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends (the cloud VM used to power off)
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=omni_ref; S3=$LIT_STORE/lomba/nah; REG=""   # bucket = local folder $LIT_STORE (lit_s3)
# work folder under LIT_DATA (the job no longer writes into the repo or /root): omni_ref.py reads ref_klip.tsv and clips/ and writes out/ in its working folder
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; W=$LIT_DATA/omni_ref/$RUNID; OUT=$W/out; VENV=$LIT_DATA/venv_omni_ref; mkdir -p $OUT $LIT_DATA/logs $LIT_DATA/tmp
exec > >(tee -a "$LOG") 2>&1   # job log (the cloud launcher used to capture it)
export FAIRSEQ2_CACHE_DIR=$LIT_DATA/cache/fairseq2 XDG_CACHE_HOME=$LIT_DATA/cache   # checkpoint cache under LIT_DATA (was /root/.cache)
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/fail_$RUNID.txt "$MARK/OMNI_REF_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; exit 1; }
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 60 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<60G"
say deps; lit_need python3; lit_need_pkg python3-venv python3-dev build-essential cmake zlib1g-dev libbz2-dev liblzma-dev libsndfile1 ffmpeg   # checked, not installed
python3 -m venv $VENV && $VENV/bin/pip install -q --upgrade pip && $VENV/bin/pip install -q torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu || fail pip-torch
$VENV/bin/pip install -q --ignore-requires-python "omnilingual-asr==0.2.0" "fairseq2==0.6" soundfile numpy --extra-index-url https://fair.pkg.atmeta.com/fairseq2/whl/pt2.8.0/cpu/ --extra-index-url https://download.pytorch.org/whl/cpu > $OUT/pip.txt 2>&1 || { tail -5 $OUT/pip.txt; fail pip-omni; }
$VENV/bin/python -c "import torch, fairseq2, omnilingual_asr; print('deps ok', torch.__version__, fairseq2.__version__)" || fail deps-impor
say "cache ckpt dari S3"; mkdir -p $FAIRSEQ2_CACHE_DIR; lit_s3 sync $S3/cache/fairseq2 $FAIRSEQ2_CACHE_DIR $REG --only-show-errors --exclude "*" --include "*omniASR_tokenizer*" --include "*omniASR-LLM-7B-v2.pt" || fail s3-cache; find $FAIRSEQ2_CACHE_DIR -name '*.pt' -size +1G -exec ls -l {} \; | tee -a $OUT/cache.txt
say "klip referensi"; mkdir -p $W/clips; lit_s3 sync $S3/omni_ref/klip/ $W/clips/ $REG --only-show-errors || fail s3-klip; cp $JOB/omni_ref.py $JOB/ref_klip.tsv $W/
say SMOKE; cd $W; head -1 ref_klip.tsv > ref_klip_1.tsv; cp ref_klip.tsv ref_klip_full.tsv; cp ref_klip_1.tsv ref_klip.tsv; rm -rf out/REF-DONE; timeout 3000 $VENV/bin/python -I omni_ref.py || fail smoke-ref
say FULL; cp ref_klip_full.tsv ref_klip.tsv; rm -rf out/REF-DONE out/antara_*.pt; timeout 6000 $VENV/bin/python -I omni_ref.py || fail full-ref
[ -f out/REF-DONE ] && [ "$(grep -c . out/ref_omni.tsv)" = 6 ] || fail "ref-count $(grep -c . out/ref_omni.tsv)"
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=6 kunci=$(grep -c . out/keys.txt) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/OMNI_REF_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=6 $(cat $LIT_DATA/tmp/done_$RUNID.txt)"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
