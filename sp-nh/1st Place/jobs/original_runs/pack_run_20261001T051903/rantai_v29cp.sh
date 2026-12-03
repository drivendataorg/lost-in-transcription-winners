#!/bin/bash
# 29 Sep v29c = HEADSHOT H2 (pra-daftar 15:10): zip v29b dgn anggota 1 (v18 s2) diganti K1 final (replay Omnilingual; benih 2) → {v18 s1, K1, C2} + CTC-LM. Izin kirim: slot terakhir = headshot (user 13:55); pilihan final sesudah skor v29 & C2FB. v29 = zip v18 (3 benih, omni7b, lid) + src_v13 (runtime v12 + anggota CTC-7B+KenLM pemilih w 1,5) + models/ctc/ (CTC_RUNID final) + models/dekode.json v12 (rover_pivot 0)
#   → kprep (image resmi) → krun replika 1.235 klip → audit + gerbang (dev paket ≤ 0,111738; wall ≤ 3.000 s) → cekzip fase-1 (sha + pra_unggah di instance).
#   TIDAK mengunggah apa pun (unggah = infra/luncur_unggah_v17b.sh dgn IZIN_TOKEN dari user).
# Env: CTC_RUNID (default .runid_ctcfin; marker K_CTC7B_DONE wajib). Opsi: VER (v29) KVOL (nah-kemas29) LOC (FIN-03) MULAI (kprep|krun|cekzip)
set -u; T=/home/ubuntu/track-nahuatl; J=$T/jobs/ft_omni; K=$T/jobs/kemas_v2; PY=$T/venv/bin/python
S3=s3://lomba-arsip-khafid-2026/lomba/nah; M=$S3/v2/markers; B2="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
VER=${VER:-v29c}; SRC_MAIN=${SRC_MAIN:-src_v17}; VER_BASE=${VER_BASE:-v29b}; LOC=${LOC:-FIN-03}; KVOL=${KVOL:-nah-kemas29c}; K1=${K1:?K1 = dir s3 finalenc_k1}
CTC_RUNID=${CTC_RUNID:-$(cat $J/.runid_ctcfin 2>/dev/null)}
GPU_LATIH="${GPU_LATIH:-1RTXPRO6000.30V,1A100.22V}"; GPU_KRUN="${GPU_KRUN:-1RTXPRO6000.30V,1A100.22V}"; CPU="CPU.8V.32G,CPU.4V.16G"
exec 9>"$T/infra/.lock_rantai_${VER}p"; flock -n 9 || { echo "rantai_${VER}p sudah hidup"; exit 1; }
log(){ echo "$(date +%H:%M:%S) [$VER] $*" >> $K/rantai_ens17.log; echo "$(date +%H:%M:%S) [$VER] $*"; }
kontrak(){ local tipe=$1; [ "${GPU_MODE:-auto}" = ondemand ] && { echo ondemand; return; }; $PY -c "   # 1 Okt: GPU_MODE=ondemand utk krun (tak bisa checkpoint)
  
import sys; sys.path.insert(0, '$T/infra'); from nah_luncur import api
av = {x['location_code']: x['availabilities'] for x in api('GET', '/instance-availability?isSpot=true').json()}
print('spot' if any(t in av.get('$LOC', []) for t in '$tipe'.split(',')) else 'ondemand')" 2>/dev/null || echo ondemand; }
luncur(){ local label=$1 job=$2 env=$3 tipe=$4 mk=$5 vol=$6 gb=$7 jam=$8
  touch $T/infra/.monitor_armed; local runid=$(date -u +%Y%m%dT%H%M%S); echo "$runid" > $K/.runid_$label
  local k=ondemand; case "$tipe" in CPU*) ;; *) k=$(kontrak "$tipe");; esac
  log "LANGKAH $label RUNID $runid tipe=$tipe kontrak=$k vol=$vol env='$env'"
  $PY $T/infra/nah_luncur.py --job $job --runid $runid --type "$tipe" --loc "$LOC" $([ $k = ondemand ] && echo --ondemand) --ssh-boot --vol-name "$vol" --vol-gb $gb --os-gb 60 --max-hours $jam --env "$env" > $K/luncur_${label}_$runid.log 2>&1
  if aws s3 ls "$M/${mk}_DONE-$runid" $B2 >/dev/null 2>&1; then log "LANGKAH $label DONE: $(aws s3 cp $M/${mk}_DONE-$runid - $B2 2>/dev/null | cut -c1-300)"
  else log "RANTAI-GAGAL langkah $label runid $runid: $(aws s3 cp $M/${mk}_FAIL-$runid - $B2 2>/dev/null | cut -c1-300)"; exit 1; fi; }
aws s3 ls "$M/K_CTC7B_DONE-$CTC_RUNID" $B2 >/dev/null 2>&1 || { log "RANTAI-GAGAL CTC final $CTC_RUNID belum DONE"; exit 1; }
for f in LICENSE main.py inference_impl.py ctc_lm.py dekode.json; do [ -f $K/$SRC_MAIN/$f ] || { log "RANTAI-GAGAL $K/$SRC_MAIN/$f tak ada"; exit 1; }; done
diff -rq $J/$SRC_MAIN $K/$SRC_MAIN >/dev/null || { log "RANTAI-GAGAL salinan $K/$SRC_MAIN beda dgn $J/$SRC_MAIN"; exit 1; }
grep -q '"rover_pivot": 0' $K/$SRC_MAIN/dekode.json || { log "RANTAI-GAGAL dekode.json tanpa rover_pivot 0"; exit 1; }
MULAI=${MULAI:-kprep}
[[ "$MULAI" =~ ^(kprep)$ ]] && luncur kprep$VER $K/k_kemas_v2.sh "PHASE=prep VER=$VER VER_BASE=$VER_BASE SRC_MAIN=$SRC_MAIN GANTI_ANGGOTA=${GANTI:-1=$K1} IMG_RESMI=1" "$CPU" K_KEMAS_V2 "$KVOL" 200 3
case "$GPU_KRUN" in *.CC*) log "RANTAI-GAGAL GPU_KRUN memuat .CC (image .cc tanpa docker)"; exit 1;; esac
[[ "$MULAI" =~ ^(kprep|krun)$ ]] && luncur krun$VER $K/k_kemas_v2.sh "PHASE=run VER=$VER IMG_RESMI=1 FULL_N=1235 SAPU_VOLUME=1" "$GPU_KRUN" K_KEMAS_V2 "$KVOL" 200 6
R=$(cat $K/.runid_krun$VER 2>/dev/null); O=$K/out_run${VER}_$R; mkdir -p $O
aws s3 sync $S3/v2/k_kemas_v2/$R/out/ $O/ $B2 --only-show-errors
log "WAKTU: $(cat $O/waktu.txt 2>/dev/null | tr '\n' ' ')"; log "SKOR: $(cat $O/skor.txt 2>/dev/null | tr '\n' ' ')"
$PY $K/audit_keluaran.py $O 2>&1 | grep -E "GAGAL|WARN|AUDIT|WER dev" | while read -r l; do log "AUDIT $VER: $l"; done
WD=$(grep -oE 'WER: [0-9.]+' $O/skor.txt | tail -1 | cut -d' ' -f2); WALL=$(grep -oE 'wall=[0-9]+' $O/waktu.txt 2>/dev/null | tail -1 | tr -dc 0-9)
log "GERBANG dev paket: $WD vs v18 0.111738 → $(python3 -c "print('LOLOS' if float('${WD:-9}') <= 0.111738 else 'DITOLAK')") | GERBANG replika: wall=${WALL:-?} s vs 3000 → $(python3 -c "print('LOLOS' if int('${WALL:-99999}') <= 3000 else 'DITOLAK')")"
log "CEK-LOG: baris=$(grep -c . $O/run_full.txt 2>/dev/null) | status literal=$(grep -cE 'inference (starting|running|complete|failed)' $O/run_full.txt 2>/dev/null)"
# --- cekzip fase-1 (sha256 + pra_unggah SRC=src_v13 di instance CPU; TIDAK unggah) ---
$PY $K/audit_keluaran.py $O 2>&1 | grep -q "AUDIT LULUS" || { log "RANTAI-GAGAL audit VPS tidak LULUS → cekzip tidak dijalankan"; exit 1; }
grep -oE "LANGKAH kprep$VER DONE: .*" $K/rantai_ens17.log | tail -1 > $K/log_uji_$VER.txt; grep -q zip_sha $K/log_uji_$VER.txt || { log "RANTAI-GAGAL baris kprep (zip_sha) tak ada"; exit 1; }
aws s3 cp $K/log_uji_$VER.txt $S3/v2/unggah/log_uji_$VER.txt $B2 --only-show-errors || { log "RANTAI-GAGAL unggah log_uji"; exit 1; }
$PY $T/infra/tunggu_vol_bebas.py --vol $KVOL --maks-menit 40 >> $K/rantai_ens17.log 2>&1 || { log "RANTAI-GAGAL volume kemas tak bebas"; exit 1; }
luncur cekzip$VER $K/cek_zip_v17.sh "VER=$VER KRUN=$R AUDIT_VPS=1 SRC_PAKET=$SRC_MAIN" "$CPU" K_CEKZIP "$KVOL" 150 2
log "RANTAI-SELESAI $VER (paket siap; unggah HANYA dgn IZIN_TOKEN user)"
