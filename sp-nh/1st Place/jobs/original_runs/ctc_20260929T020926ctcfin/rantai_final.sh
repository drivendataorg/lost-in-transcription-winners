#!/bin/bash
# 5 Sep 12:40: finalenc (SEMUA dev + replay; env tuas: AUG dst; SEED) di $VOL → pack $VER dari $VB (main.py $SRC_PACK) di $VOL → krun di nah-kemas (via rantai_ver.sh MULAI=pack)
set -u; T=/home/ubuntu/track-nahuatl; J=$T/jobs/ft_omni; PY=$T/venv/bin/python; S3=s3://lomba-arsip-khafid-2026/lomba/nah; M=$S3/v2/markers
B2="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
VER=${VER:?}; VB=${VB:?}; VOL=${VOL:-nah-ft3}; EKSTRA=${EKSTRA:-AUG=0.8}; GPU="${GPU_TYPES:-1RTXPRO6000.30V,1A100.22V}"
ENVF="PHASE=finalenc LORA_R=32 LORA_ALPHA=64 LR_LORA=2e-4 LR_DEC=1e-5 EPOCHS_ENC=1 LORA_SASARAN=q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense ELIPSIS=0 VER_JAGA=$VB $EKSTRA"
log(){ echo "$(date +%H:%M:%S) [$VER] $*"; }; touch $T/infra/.monitor_armed
runid=$(date -u +%Y%m%dT%H%M%S); echo "$runid" > $J/.runid_finalenc$VER; log "LANGKAH finalenc$VER RUNID $runid vol=$VOL env='$ENVF'"
$PY $T/infra/nah_luncur.py --job $J/k_ft_omni.sh --runid $runid --type $GPU --loc FIN-02 --ondemand --vol-name $VOL --vol-gb 200 --os-gb 60 --max-hours 3 --env "$ENVF" > $J/luncur_finalenc${VER}_$runid.log 2>&1
if aws s3 ls "$M/K_FT_OMNI_DONE-$runid" $B2 >/dev/null 2>&1; then log "LANGKAH finalenc$VER DONE: $(aws s3 cp $M/K_FT_OMNI_DONE-$runid - $B2 2>/dev/null | cut -c1-300)"; else log "RANTAI-GAGAL finalenc$VER $runid: $(aws s3 cp $M/K_FT_OMNI_FAIL-$runid - $B2 2>/dev/null | cut -c1-200)"; exit 1; fi
MULAI=pack VER=$VER VB=$VB SRC_PACK=${SRC_PACK:-src_v4} RUTE_NHW=${RUTE_NHW:-dec} VOL_PACK=$VOL exec $J/rantai_ver.sh
