#!/bin/bash
# 30 Sep: model FINAL resep lengan (ARMF, SEED, RC=REPLAY_CORPUS) → B2 finalenc_<arm>. prep (CPU) → finalenc (GPU, SEMUA dev). Turunan rantai_k1fin.sh.
# Pakai: ARMF=<lengan> SEED=<benih> RC=<REPLAY_CORPUS> bash rantai_fin.sh   (this release runs each step here, one after the other, instead of launching a cloud VM per step)
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
J=$JOB; S3=$LIT_STORE/lomba/nah; M=$S3/v2/markers; R0=$LIT_DATA/rantai; mkdir -p $R0
B2=""   # bucket = local folder $LIT_STORE (lit_s3)
ARM=${ARMF:?ARMF wajib}; arm=$(echo $ARM | tr A-Z a-z); LOG=$LIT_DATA/logs/rantai_v25.log
lit_need flock; exec 9>"$R0/.lock_rantai_fin_$arm"; flock -n 9 || { echo "rantai fin $arm sudah hidup"; exit 1; }
LORA="LORA_R=32 LORA_ALPHA=64 LR_LORA=2e-4 LR_DEC=1e-5 EPOCHS_ENC=1 LORA_SASARAN=q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense ELIPSIS=0 VER_JAGA=v8"
RESEP="AUG=0.8 AUG_EQ=1 SELARAS=1"   # lengan E menimpa SELARAS=0 (env terakhir menang)
log(){ echo "$(date +%H:%M:%S) [v25 $ARM] $*" | tee -a $LOG; }
# luncur <label> <env>: run k_ft_omni.sh here with RUNID + env (was: a cloud VM per step via infra/nah_luncur.py), then read its DONE/FAIL marker
luncur(){ local label=$1 env=$2; local runid=$(date -u +%Y%m%dT%H%M%S)$arm; echo $runid > $R0/.runid_v25_${arm}_$label
  log "LANGKAH $label RUNID $runid env='$env'"
  env RUNID=$runid $env bash $J/k_ft_omni.sh > $LIT_DATA/logs/luncur_v25_${arm}_${label}_$runid.log 2>&1
  if lit_s3 ls "$M/K_FT_OMNI_DONE-$runid" $B2 >/dev/null 2>&1; then log "LANGKAH $label DONE: $(lit_s3 cp $M/K_FT_OMNI_DONE-$runid - $B2 2>/dev/null | cut -c1-300)"
  else log "RANTAI-GAGAL $label runid $runid: $(lit_s3 cp $M/K_FT_OMNI_FAIL-$runid - $B2 2>/dev/null | cut -c1-200)"; exit 1; fi; }
[ -n "${LEWATI_PREP:-}" ] || luncur prep "PHASE=prep VER_JAGA=v8"
luncur final "PHASE=finalenc SUF=_$arm SEED_RUN=${SEED:?SEED wajib} $LORA $RESEP REPLAY_CORPUS=${RC:?RC wajib}"
R=$(cat $R0/.runid_v25_${arm}_final); log "FINAL $ARM di B2: $S3/v2/k_ft_omni/$R/finalenc_$arm/"
log "SELESAI"
