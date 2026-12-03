#!/bin/bash
# 1 Okt (sesi jv; v35 pra-daftar): model FINAL resep AA (slr92 2.000 + tetelancingo 2.000 + Zacatlán 2.000 + Hidalgo 3.000, ACAK, BUANG_EJ=1) benih 1 → B2 finalenc_aa.
# SPEKULATIF: dilatih paralel dgn vonis AAB (benih 2); hanya dikemas bila uji_amith.py VONIS-v35 LANJUT-PAKET. finalenc (GPU) → hapus volume.
# Pakai: ARM=K0|K1|L1|L2 bash rantai_v25.sh   (VOL default nah-v25-<arm>). Semua langkah --ssh-boot (slot startup-script milik sesi lain).
set -u; T=/home/ubuntu/track-nahuatl; J=$T/jobs/ft_omni; PY=$T/venv/bin/python; S3=s3://lomba-arsip-khafid-2026/lomba/nah; M=$S3/v2/markers
B2="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
ARM=AAFIN; arm=aafin; VOL=${VOL:-nah-v35-aafin}; LOC=${LOC:-FIN-02}; LOG=$J/rantai_v25.log
exec 9>"$T/infra/.lock_rantai_aafin"; flock -n 9 || { echo "rantai_aafin sudah hidup"; exit 1; }
GPU="${GPU_TYPES:-1RTXPRO6000.30V,1A100.22V}"; [ "${GPU_MODE:-auto}" = murah ] && GPU="${GPU_TYPES:-1L40S.20V,1RTX6000ADA.10V}"; CPU="CPU.8V.32G,CPU.4V.16G"   # 28 Sep: CPU.16V.64G FIN-02 2× MATI-BISU (boot terkirim, job.out tak pernah muncul) → dikeluarkan
LORA="LORA_R=32 LORA_ALPHA=64 LR_LORA=2e-4 LR_DEC=1e-5 EPOCHS_ENC=1 LORA_SASARAN=q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense ELIPSIS=0 VER_JAGA=v8"
RESEP="AUG=0.8 AUG_EQ=1 SELARAS=1"   # lengan E menimpa SELARAS=0 (env terakhir menang)
log(){ echo "$(date +%H:%M:%S) [v25 $ARM] $*" | tee -a $LOG; }
# 28 Sep (user "pakai gpu murah sesuai pekerjaan"): GPU_MODE=auto (default) → spot RTX PRO/A100 bila tersedia di $LOC, selain itu on-demand;
#   GPU_MODE=murah → spot 48 GB (L40S/6000ADA; uji muat VRAM); prep CPU tetap on-demand (murah & pendek).
kontrak(){ local tipe=$1; [ "${GPU_MODE:-auto}" = murah ] && { echo spot; return; }; [ "${GPU_MODE:-auto}" = ondemand ] && { echo ondemand; return; }
  $PY -c "
import sys; sys.path.insert(0, '$T/infra'); from nah_luncur import api
av = {x['location_code']: x['availabilities'] for x in api('GET', '/instance-availability?isSpot=true').json()}
print('spot' if any(t in av.get('$LOC', []) for t in '$tipe'.split(',')) else 'ondemand')" 2>/dev/null || echo ondemand; }
luncur(){ local label=$1 env=$2 tipe=$3 jam=$4; touch $T/infra/.monitor_armed; local runid=$(date -u +%Y%m%dT%H%M%S)$arm; echo $runid > $J/.runid_v25_${arm}_$label
  log "LANGKAH $label RUNID $runid tipe=$tipe env='$env'"
  local k=ondemand; case "$tipe" in CPU*) ;; *) k=$(kontrak "$tipe");; esac; log "kontrak $k"
  $PY $T/infra/nah_luncur.py --job $J/k_ft_omni.sh --runid $runid --type "$tipe" --loc "$LOC" $([ $k = ondemand ] && echo --ondemand) --ssh-boot --vol-name $VOL --vol-gb 200 --os-gb 60 --env "$env" --max-hours $jam > $J/luncur_v25_${arm}_${label}_$runid.log 2>&1
  if aws s3 ls "$M/K_FT_OMNI_DONE-$runid" $B2 >/dev/null 2>&1; then log "LANGKAH $label DONE: $(aws s3 cp $M/K_FT_OMNI_DONE-$runid - $B2 2>/dev/null | cut -c1-300)"
  else log "RANTAI-GAGAL $label runid $runid: $(aws s3 cp $M/K_FT_OMNI_FAIL-$runid - $B2 2>/dev/null | cut -c1-200)"; exit 1; fi; }
[ -n "${LEWATI_PREP:-}" ] || luncur prep "PHASE=prep VER_JAGA=v8" "$CPU" 2
luncur final "PHASE=finalenc SUF=_aa SEED_RUN=1 $LORA $RESEP REPLAY_CORPUS=slr92:2000,tetelancingo:2000,zaca:2000,hidalgo:3000 REPLAY_ACAK=1 BUANG_EJ=1" "$GPU" 3
R=$(cat $J/.runid_v25_${arm}_final); log "FINAL AA di B2: $S3/v2/k_ft_omni/$R/finalenc_aa/"
for i in $(seq 1 20); do id=$($PY -c "
import sys; sys.path.insert(0, '$T/infra'); from nah_luncur import api
v=[x for x in api('GET','/volumes').json() if x.get('name')=='$VOL' and x.get('status')=='detached']; print(v[0]['id'] if v else '')" 2>/dev/null)
  [ -n "$id" ] && { $PY $T/infra/verda_hapus_nah.py volume $id >> $J/probe_v29_hapus.log 2>&1; log "volume $VOL $id dihapus"; break; }; sleep 15; done
log "SELESAI"
