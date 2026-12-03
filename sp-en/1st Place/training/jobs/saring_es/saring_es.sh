#!/bin/bash
# SARING-ES (24 Sep 2026) — KELUARKAN SUARA ANAK dari 4 dataset sintetis voice conversion (perintah user: "KELUARKAN ANAK2 DARI DATASET SINTESIS").
# HIPOTESIS/ISI: dataset VC #9–#12 memakai 63 penutur Bangor sbg suara tujuan; 3 di antaranya anak (zeledon3_FEL 11 th · zeledon9_CHA 12 th ·
#   zeledon9_GIL 9 th, dari @ID CHAT). Klip ber-vc_ref salah satu dari 3 itu DIBUANG (beserta wav); klip lain byte-identik. Bangor tidak disentuh.
#   Tar lama TETAP di B2; hasil = tar RUNID baru (pemetaan di bawah). Tata letak synaudio ⇒ omni_es SYN_TAR tanpa perubahan.
# DOKCEK: tata letak tar = <RUNID>/train_synaudio_qc.jsonl + <RUNID>/wav/*.wav, jalur ABSOLUT $LIT_DATA/synaudio/<RUNID>/… (omni_es: SR = nama tar tanpa
#   awalan synaudio_siap_); kolom vc_ref ditulis vc_konversi.py & dibawa kesulitan_es (dict(r, …)). Unduh besar via lib_job.sh (CLAUDE.md §10).
# GERBANG: tiap baris punya vc_ref · suara anak tersisa 0 · jumlah wav = baris manifest · tar >100 MB. Tanpa GPU.
# Env: RUNID (wajib). Marker SARING_ES_DONE/FAIL-<RUNID>. RESUME/skip-done per pasangan (.ok) & per wav. SMOKE: --kering (hitung saja) pasangan pertama.
set -u -o pipefail
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; NAME=saring_es; S3=$LIT_STORE/lomba/es
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME/$RUNID
ANAK="zeledon3_FEL,zeledon9_CHA,zeledon9_GIL"
# release (repair R9): PASANGAN = "<kesulitan RUNID>:<output RUNID> ..." pairs; default = the pairs of the original runs (0915k4 -> 1130sb is DS-3)
PASANGAN="${PASANGAN:-20260924T0845vc:20260924T1130sa 20260924T0915k4:20260924T1130sb 20260924T0950vd:20260924T1130sc 20260924T1005k5:20260924T1130sd}"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/SARING_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
lit_s3 ls "$MARK/SARING_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
mkdir -p $OUT; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 60; done ) & SYNC=$!
( while sleep 300; do say "DENYUT $(ls $OUT/*.txt 2>/dev/null | wc -l) berkas-log · $LIT_DATA sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G"; done ) & HB=$!
say "BOOT runid=$RUNID host=$(hostname) inti=$(nproc)"
AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AV" -ge 12 ] || fail=disk fail "disk $LIT_DATA ${AV}G<12G"
lit_need python3 curl   # release: checks only, installs nothing
python3 -c "import json, shutil, collections" || fail deps-python
cd $JOB; source ./lib_job.sh || fail lib-job
N_SMOKE=0; RINGKAS=""
for P in $PASANGAN; do
  S=${P%%:*}; D=${P##*:}
  if [ -f $LIT_DATA/synaudio/$D/.ok ] && lit_s3 ls "$S3/synaudio_siap_$D.tar" $REG >/dev/null 2>&1; then say "skip-done $S → $D"; RINGKAS="$RINGKAS $D:$(grep -c . $LIT_DATA/synaudio/$D/train_synaudio_qc.jsonl)"; continue; fi
  say "UNDUH $S"
  if [ ! -f $LIT_DATA/synaudio/$S/.ok ]; then
    SZ=$(lit_s3 ls "$S3/synaudio_siap_$S.tar" $REG | awk '{print $3}'); [ -n "$SZ" ] || fail "tar-sumber-tak-ada $S"
    lj_unduh_besar "$S3/synaudio_siap_$S.tar" $LIT_DATA/src.tar "$SZ" "$REG" || fail "unduh $S"
    mkdir -p $LIT_DATA/synaudio && tar -xf $LIT_DATA/src.tar -C $LIT_DATA/synaudio && rm -f $LIT_DATA/src.tar && touch $LIT_DATA/synaudio/$S/.ok || fail "ekstrak $S"
  fi
  SM=$LIT_DATA/synaudio/$S/train_synaudio_qc.jsonl; [ -s $SM ] || fail "manifest-sumber $S"
  if [ $N_SMOKE = 0 ]; then say "SMOKE (hitung saja) $S"; python3 saring.py $SM $LIT_DATA/synaudio/$S $LIT_DATA/synaudio/$D $ANAK --kering > $OUT/smoke.txt 2>&1 || { cat $OUT/smoke.txt; fail smoke; }; cat $OUT/smoke.txt | tee -a $LOG; N_SMOKE=1; fi
  say "SARING $S → $D"
  python3 saring.py $SM $LIT_DATA/synaudio/$S $LIT_DATA/synaudio/$D $ANAK > $OUT/saring_$D.txt 2>&1 || { tail -5 $OUT/saring_$D.txt; fail "saring $S"; }
  grep -v DENYUT $OUT/saring_$D.txt | tee -a $LOG
  NM=$(grep -c . $LIT_DATA/synaudio/$D/train_synaudio_qc.jsonl); NW=$(ls $LIT_DATA/synaudio/$D/wav | wc -l); [ "$NM" = "$NW" ] || fail "wav≠manifest $D ($NW vs $NM)"
  ( cd $LIT_DATA/synaudio && tar -cf $LIT_DATA/dst.tar $D/train_synaudio_qc.jsonl $D/wav ) || fail "tar $D"
  TSZ=$(stat -c %s $LIT_DATA/dst.tar); [ "$TSZ" -gt 100000000 ] || fail "tar-kecil $D $TSZ"
  lit_s3 cp $LIT_DATA/dst.tar "$S3/synaudio_siap_$D.tar" $REG --only-show-errors || fail "s3-tar $D"; rm -f $LIT_DATA/dst.tar
  touch $LIT_DATA/synaudio/$D/.ok; rm -rf "${LIT_DATA:?}"/synaudio/$S; RINGKAS="$RINGKAS $D:$NM"
  say "OK $S → $D n=$NM tar=$TSZ"
done
kill $SYNC $HB 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=4 anak=$ANAK hasil=$RINGKAS runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/SARING_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE$RINGKAS"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
