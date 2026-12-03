#!/bin/bash
# VC-ES (24 Sep 2026) — KONVERSI SUARA sintetis TTS → penutur ASLI Bangor Miami (kNN-VC), lalu QC putar-balik r3; tarball = SUMBER baru utk kesulitan_es.
# Perintah user: "mungkin ada tool di github atau internet untuk merubah dataset sintesis menjadi seperti asli".
# HIPOTESIS: kesenjangan sintetis↔devset yg tersisa = SUARA TTS (terlalu jernih/rapi), bukan akustik ruang: kalibrasi 0805k2 — gema saja median 2,6–3,2,
#   latar 20–30 dB 3,5 (penuh 4,17), latar 12–20 dB merusak label (sisip 8,9 %). Suara manusia asli (napas, warna, mikrofon rumah) seharusnya
#   menaikkan median WER Omni ke arah devset 7,9 TANPA sisipan, dan memberi sinyal latih yang lebih mirip tes.
# GERBANG PRA-DAFTAR:
#   (1) label utuh: QC r3 (qc_audio.py, SAMA dgn synaudio) — klip WER >50 dibuang; >20 % dibuang ⇒ batch DITOLAK (kNN-VC merusak isi).
#   (2) sesudah job ini: kesulitan_es SUMBER=<RUNID ini> GRID_NAMA=v2 (aturan & gugur-sisip sama). Median penuh 7,9 ± 2,0 ⇒ latih omni_es SYN_TAR
#       (gerbang sama dgn 0725o3); MELESET ⇒ dicatat, tidak dilatih.
# DOKCEK: kNN-VC README (torch.hub.load('bshall/knn-vc','knn_vc',prematched=True,trust_repo=True,pretrained=True); get_matching_set(list wav 16 k);
#   get_features(path); match(query, matching_set, topk=4) → wav 16 k; rujukan ±5 mnt/penutur cukup). torch 2.8 + torchaudio 2.8 (cu128, Blackwell ok;
#   torchaudio ≥2.9 memindahkan load ke torchcodec ⇒ dihindari). Bangor audio = B2 lomba/miami/miami.tar.gz (pola omni_es); sumber = synaudio_siap_<SUMBER>.tar.
#   QC = dekode_es.py + qc_audio.py + r3 (salinan synaudio_es, venv qwen-asr 0.0.6 / tf 4.57.6).
# LISENSI: kNN-VC MIT (WavLM MIT, HiFiGAN prematched rilis penulis); Bangor Miami publik (sudah dipakai sejak awal).
# Env: RUNID (wajib), SUMBER (20260924T0515a2), TOPK (4). Marker VC_ES_DONE/FAIL-<RUNID>. RESUME: rujukan/matching set/wav skip-done. SMOKE: 8 klip dulu.
set -u -o pipefail
RUNID="${RUNID:?RUNID wajib}"; NAME=vc_es; S3=s3://lomba-arsip-khafid-2026/lomba/es; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME/$RUNID
SUMBER="${SUMBER:-20260924T0515a2}"; TOPK="${TOPK:-4}"; VV=/data/venv_vc; VG=/data/venv_qwen; R3=/data/models/r3_final; SA=/data/synaudio/$RUNID
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/VC_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive TORCH_HOME=/data/cache/torch
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/VC_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || mkfs.ext4 -q -F "$DEV" || fail mkfs; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
resize2fs "$DEV" >/dev/null 2>&1
mkdir -p $OUT $SA; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) sumber=$SUMBER topk=$TOPK"
AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AV" -ge 30 ] || fail=disk fail "disk /data ${AV}G<30G"
nvidia-smi conf-compute -srs 1 2>/dev/null || true   # obat casmi26 utk GPU .CC; tak berefek di GPU biasa
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y ffmpeg python3-venv python3-dev build-essential >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done; [ $ok = 1 ] || fail deps-apt
say deps
[ -f $VV/.ok ] || { rm -rf $VV; python3 -m venv $VV && $VV/bin/pip install -q --upgrade pip && $VV/bin/pip install -q "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VV/bin/pip install -q soundfile numpy && touch $VV/.ok; } || fail deps-vc
$VV/bin/python -c "import torch, torchaudio, soundfile; assert torch.cuda.is_available(); print('deps vc ok', torch.__version__, torchaudio.__version__)" >> $LOG 2>&1 || fail deps-impor-vc
[ -f $VG/.ok ] || { rm -rf $VG; python3 -m venv $VG && $VG/bin/pip install -q --upgrade pip && $VG/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VG/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" soundfile librosa sentencepiece safetensors accelerate numpy einops && touch $VG/.ok; } || fail deps-qwen
$VG/bin/python -c "import torch, qwen_asr; assert torch.cuda.is_available(); print('deps qc ok')" >> $LOG 2>&1 || fail deps-impor-qc
cd $JOB; source ./lib_job.sh || fail lib-job
[ -f $R3/.ok ] || { mkdir -p $R3 && aws s3 sync "$S3/v2/r3_es/20260922T1510r3b/r3_final/" $R3/ $REG --only-show-errors --exclude "optimizer.pt" --exclude "training_args.bin" && [ -f $R3/model.safetensors ] && touch $R3/.ok; } || fail unduh-r3
[ -f /data/miami/.ok ] || { MSZ=$(aws s3 ls "$S3L/miami/miami.tar.gz" $REG | awk '{print $3}'); [ -n "$MSZ" ] || fail ukuran-miami; mkdir -p /data/miami && lj_unduh_besar "$S3L/miami/miami.tar.gz" /data/miami.tar.gz "$MSZ" "$REG" && tar -xzf /data/miami.tar.gz -C /data/miami && rm -f /data/miami.tar.gz && touch /data/miami/.ok; } || fail unduh-miami
if [ ! -f /data/synaudio/$SUMBER/.ok ]; then
  SZ=$(aws s3 ls "$S3/synaudio_siap_$SUMBER.tar" $REG | awk '{print $3}'); [ -n "$SZ" ] || fail syn-tar
  lj_unduh_besar "$S3/synaudio_siap_$SUMBER.tar" /data/syn.tar "$SZ" "$REG" || fail unduh-syn; mkdir -p /data/synaudio && tar -xf /data/syn.tar -C /data/synaudio && rm -f /data/syn.tar && touch /data/synaudio/$SUMBER/.ok || fail syn-ekstrak
fi
SM=/data/synaudio/$SUMBER/train_synaudio_qc.jsonl; [ "$(grep -c . $SM)" -ge 1000 ] || fail syn-manifest
if [ ! -f $OUT/smoke.ok ]; then
  say "SMOKE 8 klip"; rm -rf /data/vc_smoke
  $VV/bin/python vc_konversi.py --ujaran ujaran.tsv --audio /data/miami --manifest $SM --out /data/vc_smoke --batas 8 --topk $TOPK > $OUT/smoke.txt 2>&1 || { tail -20 $OUT/smoke.txt; fail smoke-vc; }
  NS=$(ls /data/vc_smoke/wav/*.wav 2>/dev/null | wc -l); [ "$NS" = 8 ] || fail "smoke-wav-kurang n=$NS"
  grep -E "kolam|SELESAI" $OUT/smoke.txt | tee -a $LOG; cp -r /data/vc_smoke/ref $SA/ 2>/dev/null; rm -rf /data/vc_smoke; touch $OUT/smoke.ok
fi
say "KONVERSI penuh ($(grep -c . $SM) klip)"
( while sleep 300; do say "DENYUT-VC $(grep -oE 'DENYUT [0-9]+/[0-9]+[^\n]*' $OUT/vc.txt 2>/dev/null | tail -1)"; done ) & DT=$!
$VV/bin/python vc_konversi.py --ujaran ujaran.tsv --audio /data/miami --manifest $SM --out $SA --topk $TOPK > $OUT/vc.txt 2>&1 || { kill $DT; tail -20 $OUT/vc.txt; fail konversi; }
kill $DT 2>/dev/null; grep -E "kolam|klip|bingkai|SELESAI" $OUT/vc.txt | tee -a $LOG
TS=$SA/train_synaudio.jsonl; NJ=$(grep -c . $TS); [ "$NJ" -ge 1000 ] || fail "klip-kurang n=$NJ"
say "QC putar-balik r3 atas $NJ klip VC"
mkdir -p $SA/qcwav; for f in $SA/wav/*.wav; do ln -sf "$f" "$SA/qcwav/$(basename $f)"; done
$VG/bin/python dekode_es.py --model $R3 --wav $SA/qcwav --out $OUT/hyp_qc.tsv --batch 16 > $OUT/qc_dek.txt 2>&1 || { tail -20 $OUT/qc_dek.txt; fail qc-dekode; }
$VG/bin/python qc_audio.py $TS $OUT/hyp_qc.tsv $SA/train_synaudio_qc.jsonl > $OUT/qc.txt 2>&1; RQ=$?; cat $OUT/qc.txt | tee -a $LOG
[ "$RQ" = 0 ] || fail "qc-ditolak rc=$RQ"
NQ=$(grep -c . $SA/train_synaudio_qc.jsonl); [ "$NQ" -ge 1000 ] || fail "hasil-kurang n=$NQ"
say "kemas ke B2 (tata letak synaudio ⇒ kesulitan_es SUMBER=$RUNID)"
( cd /data/synaudio && tar -cf /data/vc.tar $RUNID/train_synaudio_qc.jsonl $RUNID/wav ) || fail tar
aws s3 cp /data/vc.tar "$S3/synaudio_siap_$RUNID.tar" $REG --only-show-errors || fail s3-tar; SZ=$(stat -c %s /data/vc.tar); rm -f /data/vc.tar
cp $SA/train_synaudio_qc.jsonl $OUT/; kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$NQ tar=$SZ $(grep 'QC klip' $OUT/qc.txt | cut -c1-160) runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/VC_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NQ"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
