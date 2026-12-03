#!/bin/bash
# 29 Sep v29 (izin user "Bangun paket"): job final CTC-7B (semua dev) + KenLM penuh → B2 v2/k_ctc7b/<RUNID>/final + out/final_lm (lm_4g.arpa).
# This release runs the job here (was: a cloud VM via infra/nah_luncur.py, volume deleted afterwards).
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
J=$JOB; S3=$LIT_STORE/lomba/nah; M=$S3/v2/markers; R0=$LIT_DATA/rantai; mkdir -p $R0; LOG=$LIT_DATA/logs/rantai_v25.log
B2=""   # bucket = local folder $LIT_STORE (lit_s3)
lit_need flock; exec 9>"$R0/.lock_rantai_ctcfin"; flock -n 9 || { echo "rantai_ctclm sudah hidup"; exit 1; }
log(){ echo "$(date +%H:%M:%S) [v29 CTCFIN] $*" | tee -a $LOG; }
R=$(date -u +%Y%m%dT%H%M%S)ctcfin; echo $R > $R0/.runid_ctcfin; log "LUNCUR RUNID $R"
env RUNID=$R PHASE=final bash $J/k_ctc7b.sh > $LIT_DATA/logs/luncur_ctcfin_$R.log 2>&1
if lit_s3 ls "$M/K_CTC7B_DONE-$R" $B2 >/dev/null 2>&1; then log "DONE: $(lit_s3 cp $M/K_CTC7B_DONE-$R - $B2 2>/dev/null | cut -c1-300)"
  O=$R0/out_ctcfin_$R; mkdir -p $O; lit_s3 cp $S3/v2/k_ctc7b/$R/out/final_lm/ringkasan.json $O/ $B2 --only-show-errors; log "ringkasan in-sample: $(cat $O/ringkasan.json 2>/dev/null | tr -d '\n ')"
else log "GAGAL: $(lit_s3 cp $M/K_CTC7B_FAIL-$R - $B2 2>/dev/null | cut -c1-200)"; fi
log "SELESAI"
