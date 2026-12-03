#!/bin/bash
# 29 Sep v29c = HEADSHOT H2 (pra-daftar 15:10): zip v29b dgn anggota 1 (v18 s2) diganti K1 final (replay Omnilingual; benih 2) → {v18 s1, K1, C2} + CTC-LM. Izin kirim: slot terakhir = headshot (user 13:55); pilihan final sesudah skor v29 & C2FB. v29 = zip v18 (3 benih, omni7b, lid) + src_v13 (runtime v12 + anggota CTC-7B+KenLM pemilih w 1,5) + models/ctc/ (CTC_RUNID final) + models/dekode.json v12 (rover_pivot 0)
#   → kprep (image resmi) → krun replika 1.235 klip → audit + gerbang (dev paket ≤ 0,111738; wall ≤ 3.000 s) → cekzip fase-1 (sha + pra_unggah).
#   TIDAK mengunggah apa pun.
# Env: CTC_RUNID (default .runid_ctcfin; marker K_CTC7B_DONE wajib). Opsi: VER (v29) MULAI (kprep|krun|cekzip)
# Release: the package is built from the stage outputs, without a previous archive (was VER_BASE=v29b with member 1 replaced).
#   Needs the finalenc output folders of the three members: M0 (member 0, lora_0/dec_0), K1 (member 1 "AA", lora_1/dec_1), C2 (member 2, lora_2/dec_2),
#   e.g. M0=$LIT_STORE/lomba/nah/v2/k_ft_omni/<RUNID>/finalenc_s1; optional LID_S3 (default lomba/nah/volume_arsip/out_lid).
# This release runs each step here, one after the other (was: a cloud VM per step via infra/nah_luncur.py on a shared packaging volume).
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
K=$JOB; J=$(cd "$JOB/../ft_omni" && pwd); KD=$LIT_DATA/rantai; mkdir -p $KD   # K/J = code folders; KD = run records (logs, RUNIDs, outputs) outside the repo
S3=$LIT_STORE/lomba/nah; M=$S3/v2/markers; B2=""   # B2="": bucket = local folder $LIT_STORE (lit_s3)
VER=${VER:-v29c}; SRC_MAIN=${SRC_MAIN:-src_v17}; M0=${M0:?M0 = finalenc dir of member 0}; K1=${K1:?K1 = dir s3 finalenc_k1}; C2=${C2:?C2 = finalenc dir of member 2}
CTC_RUNID=${CTC_RUNID:-$(cat $KD/.runid_ctcfin 2>/dev/null)}
lit_need flock python3; exec 9>"$KD/.lock_rantai_${VER}p"; flock -n 9 || { echo "rantai_${VER}p sudah hidup"; exit 1; }
log(){ echo "$(date +%H:%M:%S) [$VER] $*" >> $KD/rantai_ens17.log; echo "$(date +%H:%M:%S) [$VER] $*"; }
# luncur <label> <job> <env> <marker>: run the job here with RUNID + env, then read its DONE/FAIL marker
luncur(){ local label=$1 job=$2 env=$3 mk=$4
  local runid=$(date -u +%Y%m%dT%H%M%S); echo "$runid" > $KD/.runid_$label
  log "LANGKAH $label RUNID $runid env='$env'"
  env RUNID=$runid $env bash $job > $LIT_DATA/logs/luncur_${label}_$runid.log 2>&1
  if lit_s3 ls "$M/${mk}_DONE-$runid" $B2 >/dev/null 2>&1; then log "LANGKAH $label DONE: $(lit_s3 cp $M/${mk}_DONE-$runid - $B2 2>/dev/null | cut -c1-300)"
  else log "RANTAI-GAGAL langkah $label runid $runid: $(lit_s3 cp $M/${mk}_FAIL-$runid - $B2 2>/dev/null | cut -c1-300)"; exit 1; fi; }
lit_s3 ls "$M/K_CTC7B_DONE-$CTC_RUNID" $B2 >/dev/null 2>&1 || { log "RANTAI-GAGAL CTC final $CTC_RUNID belum DONE"; exit 1; }
for f in main.py inference_impl.py ctc_lm.py dekode.json; do [ -f $K/$SRC_MAIN/$f ] || { log "RANTAI-GAGAL $K/$SRC_MAIN/$f tak ada"; exit 1; }; done
diff -rq $J/$SRC_MAIN $K/$SRC_MAIN >/dev/null || { log "RANTAI-GAGAL salinan $K/$SRC_MAIN beda dgn $J/$SRC_MAIN"; exit 1; }
grep -q '"rover_pivot": 0' $K/$SRC_MAIN/dekode.json || { log "RANTAI-GAGAL dekode.json tanpa rover_pivot 0"; exit 1; }
MULAI=${MULAI:-kprep}
[[ "$MULAI" =~ ^(kprep)$ ]] && luncur kprep$VER $K/k_kemas_v2.sh "PHASE=prep VER=$VER SRC_MAIN=$SRC_MAIN ANGGOTA=0=$M0,1=$K1,2=$C2 CTC_RUNID=$CTC_RUNID ${LID_S3:+LID_S3=$LID_S3} IMG_RESMI=1" K_KEMAS_V2
[[ "$MULAI" =~ ^(kprep|krun)$ ]] && luncur krun$VER $K/k_kemas_v2.sh "PHASE=run VER=$VER IMG_RESMI=1 FULL_N=1235 SAPU_VOLUME=1" K_KEMAS_V2
R=$(cat $KD/.runid_krun$VER 2>/dev/null); O=$KD/out_run${VER}_$R; mkdir -p $O
lit_s3 sync $S3/v2/k_kemas_v2/$R/out/ $O/ $B2 --only-show-errors
log "WAKTU: $(cat $O/waktu.txt 2>/dev/null | tr '\n' ' ')"; log "SKOR: $(cat $O/skor.txt 2>/dev/null | tr '\n' ' ')"
python3 $K/audit_keluaran.py $O 2>&1 | grep -E "GAGAL|WARN|AUDIT|WER dev" | while read -r l; do log "AUDIT $VER: $l"; done
WD=$(grep -oE 'WER: [0-9.]+' $O/skor.txt | tail -1 | cut -d' ' -f2); WALL=$(grep -oE 'wall=[0-9]+' $O/waktu.txt 2>/dev/null | tail -1 | tr -dc 0-9)
log "GERBANG dev paket: $WD vs v18 0.111738 → $(python3 -c "print('LOLOS' if float('${WD:-9}') <= 0.111738 else 'DITOLAK')") | GERBANG replika: wall=${WALL:-?} s vs 3000 → $(python3 -c "print('LOLOS' if int('${WALL:-99999}') <= 3000 else 'DITOLAK')")"
log "CEK-LOG: baris=$(grep -c . $O/run_full.txt 2>/dev/null) | status literal=$(grep -cE 'inference (starting|running|complete|failed)' $O/run_full.txt 2>/dev/null)"
# --- cekzip fase-1 (sha256 + pra_unggah SRC=src_v13; TIDAK unggah) ---
# audit_keluaran.py, serve/pra_unggah.sh and unggah/<SRC>.tgz are not in this repository: without them, stop here (the package is built and tested above)
[ -f $K/audit_keluaran.py ] || { log "audit_keluaran.py not in this repository: audit and pre-upload check (cekzip) skipped; package built and tested (krun $R)"; log "RANTAI-SELESAI $VER (no audit/cekzip)"; exit 0; }
python3 $K/audit_keluaran.py $O 2>&1 | grep -q "AUDIT LULUS" || { log "RANTAI-GAGAL audit tidak LULUS → cekzip tidak dijalankan"; exit 1; }
grep -oE "LANGKAH kprep$VER DONE: .*" $KD/rantai_ens17.log | tail -1 > $KD/log_uji_$VER.txt; grep -q zip_sha $KD/log_uji_$VER.txt || { log "RANTAI-GAGAL baris kprep (zip_sha) tak ada"; exit 1; }
lit_s3 cp $KD/log_uji_$VER.txt $S3/v2/unggah/log_uji_$VER.txt $B2 --only-show-errors || { log "RANTAI-GAGAL unggah log_uji"; exit 1; }
luncur cekzip$VER $K/cek_zip_v17.sh "VER=$VER KRUN=$R AUDIT_VPS=1 SRC_PAKET=$SRC_MAIN" K_CEKZIP
log "RANTAI-SELESAI $VER (paket siap; tidak diunggah)"
