#!/bin/bash
# SYNAUDIO-ES (24 Sep 2026) — suarakan TEKS SINTETIS BERPROFIL DEVSET (pemenang adu LLM teksg_es, lolos 7/7) jadi klip SATU-PENUTUR + QC putar-balik.
# Perintah user: "pakai teks yg dibuat dengan llm lokal" + "otopsi penuh, karena kita akan membuat sintesis dari similar devset" + "lanjut otonom".
# HIPOTESIS: ketidakcocokan latih↔uji terbesar kita = profil bahasa (devset 45,5 % Spanyol / 82 % klip campur vs Bangor 7,6 % / 17,8 %). Klip
#   sintetis berprofil devset menambalnya; jv: sintetis percakapan −0,53…−0,60 di papan jv. Job INI hanya memproduksi + QC; nilai tuasnya diputuskan
#   di job LATIH berikutnya (gerbang bersih dev155).
# KONFIGURASI TTS dari ANGKA PROBE (ttsprobe_es 1357tp & 1438tp2): jalur klon 13,40 vs VoiceDesign 18,76 · instruksi cs 14,95 vs polos 18,09 ·
#   language="English" 15,27 vs Auto 16,90 · inferensi batch. Satu klip = satu giliran satu penutur (otopsi: 1 klip dev = 1 nota suara).
# GERBANG PRA-DAFTAR (qc_audio.py, tertulis di bangun_audio.py 23 Sep): klip WER > 50 dibuang; > 20 % dibuang ⇒ batch DITOLAK.
#   Teknis: klip lolos QC ≥ 1.000 DAN ≥ 3,0 jam.
# DOKCEK: README Qwen3-TTS (generate_voice_design / create_voice_clone_prompt / generate_voice_clone batch) — lihat bangun_audio.py;
#   QC dekode = jobs/r3_es/dekode_es.py (qwen-asr 0.0.6 transcribe, device_map cuda) memakai r3 (B2 r3_es/20260922T1510r3b/r3_final).
# LISENSI: Qwen3-TTS Apache-2.0; teks = keluaran LLM Apache-2.0 kita sendiri. Korpus ini WAJIB diterbitkan ke MDC bila dipakai kiriman pemenang.
# Env: RUNID (wajib), TEKS_S3 ($S3/teks_syn_gemma.jsonl), BATCH (8), MAKS_JAM (0). Marker SYNAUDIO_ES_DONE/FAIL-<RUNID>.
# RESUME: venv/model ber-.ok, wav per giliran (bangun_audio skip-done), hyp QC per baris. SMOKE: 16 giliran dulu.
set -u -o pipefail
RUNID="${RUNID:?RUNID wajib}"; NAME=synaudio_es; S3=s3://lomba-arsip-khafid-2026/lomba/es
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME/$RUNID
VT=/data/venv_tts; MT=/data/models/qwen3_tts_vd; MB=/data/models/qwen3_tts_base; VG=/data/venv_qwen; R3=/data/models/r3_final
SA=/data/synaudio/$RUNID; TEKS_S3="${TEKS_S3:-$S3/teks_syn_gemma.jsonl}"; BATCH="${BATCH:-8}"; MAKS_JAM="${MAKS_JAM:-0}"
# 24 Sep: PROMPTS_S3 (prompts.jsonl teksg v2.x) → aksen persona TTS per percakapan dari asal di prompt (dialek devset = Meksiko). Kosong = persona lama.
PROMPTS_S3="${PROMPTS_S3:-}"; ARG_PR=""
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/SYNAUDIO_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive HF_HUB_ENABLE_HF_TRANSFER=1 PYTORCH_ALLOC_CONF=expandable_segments:True
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/SYNAUDIO_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || mkfs.ext4 -q -F "$DEV" || fail mkfs; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
resize2fs "$DEV" >/dev/null 2>&1
mkdir -p $OUT $SA; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) teks=$TEKS_S3 batch=$BATCH maks_jam=$MAKS_JAM"
AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); PERLU=50; [ "$AV" -ge $PERLU ] || fail=disk fail "disk /data ${AV}G<${PERLU}G"
nvidia-smi conf-compute -srs 1 2>/dev/null || true   # obat casmi26 utk GPU .CC; tak berefek di GPU biasa
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y ffmpeg python3-venv python3-dev build-essential >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done; [ $ok = 1 ] || fail deps-apt
[ -f $VT/.ok ] || { rm -rf $VT; python3 -m venv $VT && $VT/bin/pip install -q --upgrade pip && $VT/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VT/bin/pip install -q qwen-tts soundfile librosa "huggingface_hub[hf_transfer]" && $VT/bin/pip install -q --no-deps "$FA_WHL" && $VT/bin/pip install -q einops && touch $VT/.ok; } || fail deps-tts
$VT/bin/python -c "import torch, flash_attn, numpy, soundfile; from qwen_tts import Qwen3TTSModel; assert torch.cuda.is_available(); print('deps tts ok', torch.__version__)" >> $LOG 2>&1 || fail deps-impor-tts
[ -f $VG/.ok ] || { rm -rf $VG; python3 -m venv $VG && $VG/bin/pip install -q --upgrade pip && $VG/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VG/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" soundfile librosa sentencepiece safetensors accelerate numpy einops && touch $VG/.ok; } || fail deps-qwen
$VG/bin/python -c "import torch, qwen_asr; assert torch.cuda.is_available(); print('deps qc ok')" >> $LOG 2>&1 || fail deps-impor-qc
cd $JOB
say "model TTS (VoiceDesign + Base) + r3 utk QC"
[ -f $MT/.ok ] || { $VT/bin/python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign', local_dir='$MT')" >> $LOG 2>&1 && touch $MT/.ok; } || fail unduh-tts-vd
[ -f $MB/.ok ] || { $VT/bin/python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-TTS-12Hz-1.7B-Base', local_dir='$MB')" >> $LOG 2>&1 && touch $MB/.ok; } || fail unduh-tts-base
[ -f $R3/.ok ] || { mkdir -p $R3 && aws s3 sync "$S3/v2/r3_es/20260922T1510r3b/r3_final/" $R3/ $REG --only-show-errors --exclude "optimizer.pt" --exclude "training_args.bin" && [ -f $R3/model.safetensors ] && touch $R3/.ok; } || fail unduh-r3
aws s3 cp "$TEKS_S3" $SA/teks.jsonl $REG --only-show-errors || fail unduh-teks
if [ -n "$PROMPTS_S3" ]; then aws s3 cp "$PROMPTS_S3" $SA/prompts.jsonl $REG --only-show-errors || fail unduh-prompts; ARG_PR="--prompts $SA/prompts.jsonl"; fi
NT=$(grep -c . $SA/teks.jsonl); [ "$NT" -ge 500 ] || fail "teks-kurang n=$NT"
say "teks: $NT giliran"
if [ ! -f $OUT/smoke.ok ]; then
  say "SMOKE 16 giliran"; rm -rf /data/synaudio_smoke; head -16 $SA/teks.jsonl > /data/teks_smoke.jsonl
  $VT/bin/python bangun_audio.py --model_vd $MT --model_base $MB --teks /data/teks_smoke.jsonl --out /data/synaudio_smoke --batch $BATCH $ARG_PR > $OUT/smoke.txt 2>&1 || { tail -20 $OUT/smoke.txt; fail smoke-sintesis; }
  NS=$(grep -c . /data/synaudio_smoke/train_synaudio.jsonl 2>/dev/null || echo 0); [ "$NS" -ge 12 ] || fail "smoke-klip-kurang n=$NS"
  grep -E "SELESAI|dtk/giliran" $OUT/smoke.txt | tail -2 | tee -a $LOG; rm -rf /data/synaudio_smoke; touch $OUT/smoke.ok
fi
say "PRODUKSI suara ($NT giliran)"
( while sleep 300; do say "DENYUT-TTS $(grep -oE 'DENYUT [0-9]+/[0-9]+[^·]*· [0-9.]+ dtk/giliran' $OUT/sintesis.txt 2>/dev/null | tail -1)"; done ) & DT=$!
$VT/bin/python bangun_audio.py --model_vd $MT --model_base $MB --teks $SA/teks.jsonl --out $SA --batch $BATCH --maks_jam $MAKS_JAM $ARG_PR > $OUT/sintesis.txt 2>&1 || { kill $DT; tail -20 $OUT/sintesis.txt; fail sintesis; }
kill $DT 2>/dev/null; grep -E "SELESAI|persona" $OUT/sintesis.txt | tail -3 | tee -a $LOG
TS=$SA/train_synaudio.jsonl; NJ=$(grep -c . $TS); [ "$NJ" -ge 500 ] || fail "klip-kurang n=$NJ"
say "QC putar-balik: dekode $NJ klip dgn r3"
mkdir -p $SA/qcwav; for f in $SA/wav/*_16k.wav; do ln -sf "$f" "$SA/qcwav/$(basename $f)"; done
$VG/bin/python dekode_es.py --model $R3 --wav $SA/qcwav --out $OUT/hyp_qc.tsv --batch 16 > $OUT/qc_dek.txt 2>&1 || { tail -20 $OUT/qc_dek.txt; fail qc-dekode; }
$VG/bin/python qc_audio.py $TS $OUT/hyp_qc.tsv $SA/train_synaudio_qc.jsonl > $OUT/qc.txt 2>&1; RQ=$?; cat $OUT/qc.txt | tee -a $LOG
[ "$RQ" = 0 ] || fail "qc-ditolak rc=$RQ"
NQ=$(grep -c . $SA/train_synaudio_qc.jsonl)
JAM=$($VT/bin/python -c "import json; print(round(sum(json.loads(l)['duration'] for l in open('$SA/train_synaudio_qc.jsonl'))/3600, 2))") || fail hitung-jam
$VT/bin/python -c "import sys; sys.exit(0 if int('$NQ') >= 1000 and float('$JAM') >= 3.0 else 1)" || fail "hasil-kurang n=$NQ jam=$JAM"
say "lolos QC: $NQ klip · $JAM jam"
say "kemas ke B2"
( cd /data/synaudio && tar -cf /data/synaudio_siap.tar $RUNID/train_synaudio_qc.jsonl $(cd /data/synaudio && ls $RUNID/wav/*_16k.wav) ) || fail tar
aws s3 cp /data/synaudio_siap.tar "$S3/synaudio_siap_$RUNID.tar" $REG --only-show-errors || fail s3-tar
SZ=$(stat -c %s /data/synaudio_siap.tar); cp $SA/train_synaudio_qc.jsonl $OUT/
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$NQ jam=$JAM tar=$SZ $(grep 'QC klip' $OUT/qc.txt | cut -c1-160) runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/SYNAUDIO_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NQ jam=$JAM"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
