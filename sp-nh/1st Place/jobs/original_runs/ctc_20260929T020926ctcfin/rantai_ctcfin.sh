#!/bin/bash
# 29 Sep v29 (izin user "Bangun paket"): job final CTC-7B (semua dev) + KenLM penuh → B2 v2/k_ctc7b/<RUNID>/final + out/final_lm (lm_4g.arpa) → hapus volume.
set -u; T=/home/ubuntu/track-nahuatl; J=$T/jobs/ft_omni; PY=$T/venv/bin/python; S3=s3://lomba-arsip-khafid-2026/lomba/nah; M=$S3/v2/markers; LOG=$J/rantai_v25.log
B2="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"; VOL=nah-v29-ctcfin; LOC=${LOC:-FIN-03}; GPU="${GPU_TYPES:-1L40S.20V,1RTX6000ADA.10V,1RTXPRO6000.30V}"
exec 9>"$T/infra/.lock_rantai_ctcfin"; flock -n 9 || { echo "rantai_ctclm sudah hidup"; exit 1; }
log(){ echo "$(date +%H:%M:%S) [v29 CTCFIN] $*" | tee -a $LOG; }
touch $T/infra/.monitor_armed; R=$(date -u +%Y%m%dT%H%M%S)ctcfin; echo $R > $J/.runid_ctcfin; log "LUNCUR RUNID $R tipe=$GPU (spot bila ada)"
$PY $T/infra/nah_luncur.py --job $J/k_ctc7b.sh --runid $R --type "$GPU" --loc "$LOC" --ssh-boot --vol-name $VOL --vol-gb 150 --os-gb 60 --env "PHASE=final" --max-hours 3 > $J/luncur_ctcfin_$R.log 2>&1
if aws s3 ls "$M/K_CTC7B_DONE-$R" $B2 >/dev/null 2>&1; then log "DONE: $(aws s3 cp $M/K_CTC7B_DONE-$R - $B2 2>/dev/null | cut -c1-300)"
  O=$J/out_ctcfin_$R; mkdir -p $O; aws s3 cp $S3/v2/k_ctc7b/$R/out/final_lm/ringkasan.json $O/ $B2 --only-show-errors; log "ringkasan in-sample: $(cat $O/ringkasan.json 2>/dev/null | tr -d '\n ')"
else log "GAGAL: $(aws s3 cp $M/K_CTC7B_FAIL-$R - $B2 2>/dev/null | cut -c1-200)"; fi
for i in $(seq 1 20); do id=$($PY -c "
import sys; sys.path.insert(0, '$T/infra'); from nah_luncur import api
v=[x for x in api('GET','/volumes').json() if x.get('name')=='$VOL' and x.get('status')=='detached']; print(v[0]['id'] if v else '')" 2>/dev/null)
  [ -n "$id" ] && { $PY $T/infra/verda_hapus_nah.py volume $id >> $J/probe_v29_hapus.log 2>&1; log "volume $VOL $id dihapus"; break; }; sleep 15; done
log "SELESAI"
