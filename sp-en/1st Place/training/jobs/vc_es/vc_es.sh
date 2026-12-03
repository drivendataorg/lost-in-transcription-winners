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
# Env: RUNID (wajib), SUMBER (20260924T0515a2), TOPK (4), UMUR_MIN (18: suara anak tak dipakai; umur tak tercatat tetap dipakai). Marker VC_ES_DONE/FAIL-<RUNID>. RESUME: rujukan/matching set/wav skip-done. SMOKE: 8 klip dulu.
set -u -o pipefail
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; NAME=vc_es; S3=$LIT_STORE/lomba/es; S3L=$LIT_STORE/lomba
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME/$RUNID
SUMBER="${SUMBER:-20260924T0515a2}"; TOPK="${TOPK:-4}"; UMUR_MIN="${UMUR_MIN:-18}"; VV=$LIT_DATA/venv_vc; VG=$LIT_DATA/venv_qwen; R3=$LIT_DATA/models/r3_final; SA=$LIT_DATA/synaudio/$RUNID
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/VC_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
export TORCH_HOME=$LIT_DATA/cache/torch
lit_s3 ls "$MARK/VC_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
mkdir -p $OUT $SA; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) sumber=$SUMBER topk=$TOPK umur_min=$UMUR_MIN"
AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AV" -ge 30 ] || fail=disk fail "disk $LIT_DATA ${AV}G<30G"
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
lit_need_pyh; lit_need uv; lit_need ffmpeg gcc g++ make   # release: checks only, installs nothing
say deps
[ -f $VV/.ok ] || { rm -rf "${VV:?}"; lit_venv $VV && $VV/bin/pip install -q --upgrade pip && $VV/bin/pip install -q "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VV/bin/pip install -q soundfile numpy && touch $VV/.ok; } || fail deps-vc
$VV/bin/python -c "import torch, torchaudio, soundfile; assert torch.cuda.is_available(); print('deps vc ok', torch.__version__, torchaudio.__version__)" >> $LOG 2>&1 || fail deps-impor-vc
[ -f $VG/.ok ] || { rm -rf "${VG:?}"; lit_venv $VG && $VG/bin/pip install -q --upgrade pip && $VG/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VG/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" soundfile librosa sentencepiece safetensors accelerate numpy einops && touch $VG/.ok; } || fail deps-qwen
$VG/bin/python -c "import torch, qwen_asr; assert torch.cuda.is_available(); print('deps qc ok')" >> $LOG 2>&1 || fail deps-impor-qc
cd $JOB; source ./lib_job.sh || fail lib-job
# release (repair R7): R3_RUN = RUNID of your r3_es run (default: the original run)
[ -f $R3/.ok ] || { mkdir -p $R3 && lit_s3 sync "$S3/v2/r3_es/${R3_RUN:-20260922T1510r3b}/r3_final/" $R3/ $REG --only-show-errors --exclude "optimizer.pt" --exclude "training_args.bin" && [ -f $R3/model.safetensors ] && touch $R3/.ok; } || fail unduh-r3
[ -f $LIT_DATA/miami/.ok ] || { MSZ=$(lit_s3 ls "$S3L/miami/miami.tar.gz" $REG | awk '{print $3}'); [ -n "$MSZ" ] || fail ukuran-miami; mkdir -p $LIT_DATA/miami && lj_unduh_besar "$S3L/miami/miami.tar.gz" $LIT_DATA/miami.tar.gz "$MSZ" "$REG" && tar -xzf $LIT_DATA/miami.tar.gz -C $LIT_DATA/miami && rm -f $LIT_DATA/miami.tar.gz && touch $LIT_DATA/miami/.ok; } || fail unduh-miami
if [ ! -f $LIT_DATA/synaudio/$SUMBER/.ok ]; then
  SZ=$(lit_s3 ls "$S3/synaudio_siap_$SUMBER.tar" $REG | awk '{print $3}'); [ -n "$SZ" ] || fail syn-tar
  lj_unduh_besar "$S3/synaudio_siap_$SUMBER.tar" $LIT_DATA/syn.tar "$SZ" "$REG" || fail unduh-syn; mkdir -p $LIT_DATA/synaudio && tar -xf $LIT_DATA/syn.tar -C $LIT_DATA/synaudio && rm -f $LIT_DATA/syn.tar && touch $LIT_DATA/synaudio/$SUMBER/.ok || fail syn-ekstrak
fi
SM=$LIT_DATA/synaudio/$SUMBER/train_synaudio_qc.jsonl; [ "$(grep -c . $SM)" -ge 1000 ] || fail syn-manifest
if [ ! -f $OUT/smoke.ok ]; then
  say "SMOKE 8 klip"; rm -rf "${LIT_DATA:?}"/vc_smoke
  $VV/bin/python vc_konversi.py --ujaran ujaran.tsv --audio $LIT_DATA/miami --manifest $SM --out $LIT_DATA/vc_smoke --batas 8 --topk $TOPK --umur_min $UMUR_MIN > $OUT/smoke.txt 2>&1 || { tail -20 $OUT/smoke.txt; fail smoke-vc; }
  NS=$(ls $LIT_DATA/vc_smoke/wav/*.wav 2>/dev/null | wc -l); [ "$NS" = 8 ] || fail "smoke-wav-kurang n=$NS"
  grep -E "kolam|SELESAI" $OUT/smoke.txt | tee -a $LOG; cp -r $LIT_DATA/vc_smoke/ref $SA/ 2>/dev/null; rm -rf "${LIT_DATA:?}"/vc_smoke; touch $OUT/smoke.ok
fi
say "KONVERSI penuh ($(grep -c . $SM) klip)"
( while sleep 300; do say "DENYUT-VC $(grep -oE 'DENYUT [0-9]+/[0-9]+[^\n]*' $OUT/vc.txt 2>/dev/null | tail -1)"; done ) & DT=$!
$VV/bin/python vc_konversi.py --ujaran ujaran.tsv --audio $LIT_DATA/miami --manifest $SM --out $SA --topk $TOPK --umur_min $UMUR_MIN > $OUT/vc.txt 2>&1 || { kill $DT; tail -20 $OUT/vc.txt; fail konversi; }
kill $DT 2>/dev/null; grep -E "kolam|klip|bingkai|SELESAI" $OUT/vc.txt | tee -a $LOG
TS=$SA/train_synaudio.jsonl; NJ=$(grep -c . $TS); [ "$NJ" -ge 1000 ] || fail "klip-kurang n=$NJ"
say "QC putar-balik r3 atas $NJ klip VC"
mkdir -p $SA/qcwav; for f in $SA/wav/*.wav; do ln -sf "$f" "$SA/qcwav/$(basename $f)"; done
$VG/bin/python dekode_es.py --model $R3 --wav $SA/qcwav --out $OUT/hyp_qc.tsv --batch 16 > $OUT/qc_dek.txt 2>&1 || { tail -20 $OUT/qc_dek.txt; fail qc-dekode; }
$VG/bin/python qc_audio.py $TS $OUT/hyp_qc.tsv $SA/train_synaudio_qc.jsonl > $OUT/qc.txt 2>&1; RQ=$?; cat $OUT/qc.txt | tee -a $LOG
[ "$RQ" = 0 ] || fail "qc-ditolak rc=$RQ"
NQ=$(grep -c . $SA/train_synaudio_qc.jsonl); [ "$NQ" -ge 1000 ] || fail "hasil-kurang n=$NQ"
say "kemas ke B2 (tata letak synaudio ⇒ kesulitan_es SUMBER=$RUNID)"
( cd $LIT_DATA/synaudio && tar -cf $LIT_DATA/vc.tar $RUNID/train_synaudio_qc.jsonl $RUNID/wav ) || fail tar
lit_s3 cp $LIT_DATA/vc.tar "$S3/synaudio_siap_$RUNID.tar" $REG --only-show-errors || fail s3-tar; SZ=$(stat -c %s $LIT_DATA/vc.tar); rm -f $LIT_DATA/vc.tar
cp $SA/train_synaudio_qc.jsonl $OUT/; kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$NQ tar=$SZ $(grep 'QC klip' $OUT/qc.txt | cut -c1-160) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/VC_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NQ"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
