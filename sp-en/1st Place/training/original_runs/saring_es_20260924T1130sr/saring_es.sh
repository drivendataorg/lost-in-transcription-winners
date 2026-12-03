#!/bin/bash
# SARING-ES (24 Sep 2026) — KELUARKAN SUARA ANAK dari 4 dataset sintetis voice conversion (perintah user: "KELUARKAN ANAK2 DARI DATASET SINTESIS").
# HIPOTESIS/ISI: dataset VC #9–#12 memakai 63 penutur Bangor sbg suara tujuan; 3 di antaranya anak (zeledon3_FEL 11 th · zeledon9_CHA 12 th ·
#   zeledon9_GIL 9 th, dari @ID CHAT). Klip ber-vc_ref salah satu dari 3 itu DIBUANG (beserta wav); klip lain byte-identik. Bangor tidak disentuh.
#   Tar lama TETAP di B2; hasil = tar RUNID baru (pemetaan di bawah). Tata letak synaudio ⇒ omni_es SYN_TAR tanpa perubahan.
# DOKCEK: tata letak tar = <RUNID>/train_synaudio_qc.jsonl + <RUNID>/wav/*.wav, jalur ABSOLUT /data/synaudio/<RUNID>/… (omni_es: SR = nama tar tanpa
#   awalan synaudio_siap_); kolom vc_ref ditulis vc_konversi.py & dibawa kesulitan_es (dict(r, …)). Unduh besar via lib_job.sh (CLAUDE.md §10).
# GERBANG: tiap baris punya vc_ref · suara anak tersisa 0 · jumlah wav = baris manifest · tar >100 MB. Tanpa GPU.
# Env: RUNID (wajib). Marker SARING_ES_DONE/FAIL-<RUNID>. RESUME/skip-done per pasangan (.ok) & per wav. SMOKE: --kering (hitung saja) pasangan pertama.
set -u -o pipefail
RUNID="${RUNID:?RUNID wajib}"; NAME=saring_es; S3=s3://lomba-arsip-khafid-2026/lomba/es
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME/$RUNID
ANAK="zeledon3_FEL,zeledon9_CHA,zeledon9_GIL"
PASANGAN="20260924T0845vc:20260924T1130sa 20260924T0915k4:20260924T1130sb 20260924T0950vd:20260924T1130sc 20260924T1005k5:20260924T1130sd"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/SARING_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive
command -v aws >/dev/null || fail awscli
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/SARING_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || mkfs.ext4 -q -F "$DEV" || fail mkfs; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 60; done ) & SYNC=$!
( while sleep 300; do say "DENYUT $(ls $OUT/*.txt 2>/dev/null | wc -l) berkas-log · /data sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G"; done ) & HB=$!
say "BOOT runid=$RUNID host=$(hostname) inti=$(nproc)"
AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AV" -ge 12 ] || fail=disk fail "disk /data ${AV}G<12G"
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y python3 curl >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done; [ $ok = 1 ] || fail deps-apt
python3 -c "import json, shutil, collections" || fail deps-python
cd $JOB; source ./lib_job.sh || fail lib-job
N_SMOKE=0; RINGKAS=""
for P in $PASANGAN; do
  S=${P%%:*}; D=${P##*:}
  if [ -f /data/synaudio/$D/.ok ] && aws s3 ls "$S3/synaudio_siap_$D.tar" $REG >/dev/null 2>&1; then say "skip-done $S → $D"; RINGKAS="$RINGKAS $D:$(grep -c . /data/synaudio/$D/train_synaudio_qc.jsonl)"; continue; fi
  say "UNDUH $S"
  if [ ! -f /data/synaudio/$S/.ok ]; then
    SZ=$(aws s3 ls "$S3/synaudio_siap_$S.tar" $REG | awk '{print $3}'); [ -n "$SZ" ] || fail "tar-sumber-tak-ada $S"
    lj_unduh_besar "$S3/synaudio_siap_$S.tar" /data/src.tar "$SZ" "$REG" || fail "unduh $S"
    mkdir -p /data/synaudio && tar -xf /data/src.tar -C /data/synaudio && rm -f /data/src.tar && touch /data/synaudio/$S/.ok || fail "ekstrak $S"
  fi
  SM=/data/synaudio/$S/train_synaudio_qc.jsonl; [ -s $SM ] || fail "manifest-sumber $S"
  if [ $N_SMOKE = 0 ]; then say "SMOKE (hitung saja) $S"; python3 saring.py $SM /data/synaudio/$S /data/synaudio/$D $ANAK --kering > $OUT/smoke.txt 2>&1 || { cat $OUT/smoke.txt; fail smoke; }; cat $OUT/smoke.txt | tee -a $LOG; N_SMOKE=1; fi
  say "SARING $S → $D"
  python3 saring.py $SM /data/synaudio/$S /data/synaudio/$D $ANAK > $OUT/saring_$D.txt 2>&1 || { tail -5 $OUT/saring_$D.txt; fail "saring $S"; }
  grep -v DENYUT $OUT/saring_$D.txt | tee -a $LOG
  NM=$(grep -c . /data/synaudio/$D/train_synaudio_qc.jsonl); NW=$(ls /data/synaudio/$D/wav | wc -l); [ "$NM" = "$NW" ] || fail "wav≠manifest $D ($NW vs $NM)"
  ( cd /data/synaudio && tar -cf /data/dst.tar $D/train_synaudio_qc.jsonl $D/wav ) || fail "tar $D"
  TSZ=$(stat -c %s /data/dst.tar); [ "$TSZ" -gt 100000000 ] || fail "tar-kecil $D $TSZ"
  aws s3 cp /data/dst.tar "$S3/synaudio_siap_$D.tar" $REG --only-show-errors || fail "s3-tar $D"; rm -f /data/dst.tar
  touch /data/synaudio/$D/.ok; rm -rf /data/synaudio/$S; RINGKAS="$RINGKAS $D:$NM"
  say "OK $S → $D n=$NM tar=$TSZ"
done
kill $SYNC $HB 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=4 anak=$ANAK hasil=$RINGKAS runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/SARING_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE$RINGKAS"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
