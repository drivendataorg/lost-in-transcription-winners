#!/bin/bash
# 5 Sep 12:40: finalenc (SEMUA dev + replay; env tuas: AUG dst; SEED) → pack $VER dari $VB (main.py $SRC_PACK) → krun (via rantai_ver.sh MULAI=pack)
# This release runs the finalenc step here (was: a cloud VM via infra/nah_luncur.py). rantai_ver.sh is not part of this repository.
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
J=$JOB; S3=$LIT_STORE/lomba/nah; M=$S3/v2/markers; R0=$LIT_DATA/rantai; mkdir -p $R0
B2=""   # bucket = local folder $LIT_STORE (lit_s3)
VER=${VER:?}; VB=${VB:?}; EKSTRA=${EKSTRA:-AUG=0.8}
ENVF="PHASE=finalenc LORA_R=32 LORA_ALPHA=64 LR_LORA=2e-4 LR_DEC=1e-5 EPOCHS_ENC=1 LORA_SASARAN=q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense ELIPSIS=0 VER_JAGA=$VB $EKSTRA"
log(){ echo "$(date +%H:%M:%S) [$VER] $*"; }
runid=$(date -u +%Y%m%dT%H%M%S); echo "$runid" > $R0/.runid_finalenc$VER; log "LANGKAH finalenc$VER RUNID $runid env='$ENVF'"
env RUNID=$runid $ENVF bash $J/k_ft_omni.sh > $LIT_DATA/logs/luncur_finalenc${VER}_$runid.log 2>&1
if lit_s3 ls "$M/K_FT_OMNI_DONE-$runid" $B2 >/dev/null 2>&1; then log "LANGKAH finalenc$VER DONE: $(lit_s3 cp $M/K_FT_OMNI_DONE-$runid - $B2 2>/dev/null | cut -c1-300)"; else log "RANTAI-GAGAL finalenc$VER $runid: $(lit_s3 cp $M/K_FT_OMNI_FAIL-$runid - $B2 2>/dev/null | cut -c1-200)"; exit 1; fi
MULAI=pack VER=$VER VB=$VB SRC_PACK=${SRC_PACK:-src_v4} RUTE_NHW=${RUTE_NHW:-dec} exec bash $J/rantai_ver.sh
