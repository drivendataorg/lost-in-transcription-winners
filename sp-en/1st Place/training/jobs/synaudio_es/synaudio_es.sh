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
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; NAME=synaudio_es; S3=$LIT_STORE/lomba/es
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME/$RUNID
VT=$LIT_DATA/venv_tts; MT=$LIT_DATA/models/qwen3_tts_vd; MB=$LIT_DATA/models/qwen3_tts_base; VG=$LIT_DATA/venv_qwen; R3=$LIT_DATA/models/r3_final
SA=$LIT_DATA/synaudio/$RUNID; TEKS_S3="${TEKS_S3:-$S3/teks_syn_gemma.jsonl}"; BATCH="${BATCH:-8}"; MAKS_JAM="${MAKS_JAM:-0}"
# 24 Sep: PROMPTS_S3 (prompts.jsonl teksg v2.x) → aksen persona TTS per percakapan dari asal di prompt (dialek devset = Meksiko). Kosong = persona lama.
PROMPTS_S3="${PROMPTS_S3:-}"; ARG_PR=""
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/SYNAUDIO_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTORCH_ALLOC_CONF=expandable_segments:True
lit_s3 ls "$MARK/SYNAUDIO_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
mkdir -p $OUT $SA; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) teks=$TEKS_S3 batch=$BATCH maks_jam=$MAKS_JAM"
AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); PERLU=50; [ "$AV" -ge $PERLU ] || fail=disk fail "disk $LIT_DATA ${AV}G<${PERLU}G"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
lit_need_pyh; lit_need uv; lit_need ffmpeg gcc g++ make   # release: checks only, installs nothing
[ -f $VT/.ok ] || { rm -rf "${VT:?}"; lit_venv $VT && $VT/bin/pip install -q --upgrade pip && $VT/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VT/bin/pip install -q qwen-tts soundfile librosa "huggingface_hub[hf_transfer]" && $VT/bin/pip install -q --no-deps "$FA_WHL" && $VT/bin/pip install -q einops && touch $VT/.ok; } || fail deps-tts
$VT/bin/python -c "import torch, flash_attn, numpy, soundfile; from qwen_tts import Qwen3TTSModel; assert torch.cuda.is_available(); print('deps tts ok', torch.__version__)" >> $LOG 2>&1 || fail deps-impor-tts
[ -f $VG/.ok ] || { rm -rf "${VG:?}"; lit_venv $VG && $VG/bin/pip install -q --upgrade pip && $VG/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VG/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" soundfile librosa sentencepiece safetensors accelerate numpy einops && touch $VG/.ok; } || fail deps-qwen
$VG/bin/python -c "import torch, qwen_asr; assert torch.cuda.is_available(); print('deps qc ok')" >> $LOG 2>&1 || fail deps-impor-qc
cd $JOB
say "model TTS (VoiceDesign + Base) + r3 utk QC"
[ -f $MT/.ok ] || { $VT/bin/python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign', local_dir='$MT')" >> $LOG 2>&1 && touch $MT/.ok; } || fail unduh-tts-vd
[ -f $MB/.ok ] || { $VT/bin/python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-TTS-12Hz-1.7B-Base', local_dir='$MB')" >> $LOG 2>&1 && touch $MB/.ok; } || fail unduh-tts-base
# release (repair R7): R3_RUN = RUNID of your r3_es run (default: the original run)
[ -f $R3/.ok ] || { mkdir -p $R3 && lit_s3 sync "$S3/v2/r3_es/${R3_RUN:-20260922T1510r3b}/r3_final/" $R3/ $REG --only-show-errors --exclude "optimizer.pt" --exclude "training_args.bin" && [ -f $R3/model.safetensors ] && touch $R3/.ok; } || fail unduh-r3
lit_s3 cp "$TEKS_S3" $SA/teks.jsonl $REG --only-show-errors || fail unduh-teks
if [ -n "$PROMPTS_S3" ]; then lit_s3 cp "$PROMPTS_S3" $SA/prompts.jsonl $REG --only-show-errors || fail unduh-prompts; ARG_PR="--prompts $SA/prompts.jsonl"; fi
NT=$(grep -c . $SA/teks.jsonl); [ "$NT" -ge 500 ] || fail "teks-kurang n=$NT"
say "teks: $NT giliran"
if [ ! -f $OUT/smoke.ok ]; then
  say "SMOKE 16 giliran"; rm -rf "${LIT_DATA:?}"/synaudio_smoke; head -16 $SA/teks.jsonl > $LIT_DATA/teks_smoke.jsonl
  $VT/bin/python bangun_audio.py --model_vd $MT --model_base $MB --teks $LIT_DATA/teks_smoke.jsonl --out $LIT_DATA/synaudio_smoke --batch $BATCH $ARG_PR > $OUT/smoke.txt 2>&1 || { tail -20 $OUT/smoke.txt; fail smoke-sintesis; }
  NS=$(grep -c . $LIT_DATA/synaudio_smoke/train_synaudio.jsonl 2>/dev/null || echo 0); [ "$NS" -ge 12 ] || fail "smoke-klip-kurang n=$NS"
  grep -E "SELESAI|dtk/giliran" $OUT/smoke.txt | tail -2 | tee -a $LOG; rm -rf "${LIT_DATA:?}"/synaudio_smoke; touch $OUT/smoke.ok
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
( cd $LIT_DATA/synaudio && tar -cf $LIT_DATA/synaudio_siap.tar $RUNID/train_synaudio_qc.jsonl $(cd $LIT_DATA/synaudio && ls $RUNID/wav/*_16k.wav) ) || fail tar
lit_s3 cp $LIT_DATA/synaudio_siap.tar "$S3/synaudio_siap_$RUNID.tar" $REG --only-show-errors || fail s3-tar
SZ=$(stat -c %s $LIT_DATA/synaudio_siap.tar); cp $SA/train_synaudio_qc.jsonl $OUT/
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$NQ jam=$JAM tar=$SZ $(grep 'QC klip' $OUT/qc.txt | cut -c1-160) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/SYNAUDIO_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NQ jam=$JAM"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
