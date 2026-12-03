#!/bin/bash
# 1 Okt (sesi jv; v35 pra-daftar): model FINAL resep AA (slr92 2.000 + tetelancingo 2.000 + Zacatlán 2.000 + Hidalgo 3.000, ACAK, BUANG_EJ=1) benih 1 → B2 finalenc_aa.
# SPEKULATIF: dilatih paralel dgn vonis AAB (benih 2); hanya dikemas bila uji_amith.py VONIS-v35 LANJUT-PAKET. prep (CPU) → finalenc (GPU).
# Pakai: bash rantai_aafin.sh   (this release runs each step here, one after the other, instead of launching a cloud VM per step)
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
J=$JOB; S3=$LIT_STORE/lomba/nah; M=$S3/v2/markers; R0=$LIT_DATA/rantai; mkdir -p $R0
B2=""   # bucket = local folder $LIT_STORE (lit_s3)
ARM=AAFIN; arm=aafin; LOG=$LIT_DATA/logs/rantai_v25.log
lit_need flock; exec 9>"$R0/.lock_rantai_aafin"; flock -n 9 || { echo "rantai_aafin sudah hidup"; exit 1; }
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
luncur final "PHASE=finalenc SUF=_aa SEED_RUN=1 $LORA $RESEP REPLAY_CORPUS=slr92:2000,tetelancingo:2000,zaca:2000,hidalgo:3000 REPLAY_ACAK=1 BUANG_EJ=1"
R=$(cat $R0/.runid_v25_${arm}_final); log "FINAL AA di B2: $S3/v2/k_ft_omni/$R/finalenc_aa/"
log "SELESAI"
