#!/bin/bash
# FASE 1.0 — hypothesis netral + embedding kata di dev set. Resumable lewat volume $LIT_DATA.
# RUNID dari env. Marker S3: F1_BASE_DEV_DONE-<RUNID> / F1_BASE_DEV_FAIL-<RUNID>.
# DOKCEK (dicek per-huruf 27 Agu 2026):
#  - Qwen/Qwen3-ASR-1.7B (HF, Apache-2.0). qwen-asr==0.0.6: Qwen3ASRModel.from_pretrained(path, max_inference_batch_size=32,
#    dtype=torch.bfloat16, device_map="cuda"); m.transcribe(audio=[wav paths], language=None|"Indonesian") → objek .text  (sama dgn main.py v1 yang lulus di runtime resmi).
#  - torchaudio.pipelines.MMS_FA (bobot CC-BY-4.0): bundle.get_model(with_star=False), get_tokenizer(), get_aligner(); emission=model(wav)[0];
#    token_spans=aligner(emission[0], tokenizer(words)); kamus huruf a-z + "'" (lowercase, tanpa diakritik); frame 20 ms.
#  - microsoft/wavlm-base-plus (MIT): WavLMModel + Wav2Vec2FeatureExtractor 16 kHz; output_hidden_states; frame 20 ms.
#  - Dev set: $LIT_STORE/lomba/devset.tar.gz sha256 prefix effcb1b34991e3ba (inventaris v2 0.2).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=f1_base_dev; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
# idempoten lintas boot: marker DONE/FAIL utk RUNID ini sudah ada → tidak ada yang dikerjakan
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/F1_BASE_DEV_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
export PATH=$LIT_DATA/venv/bin:$PATH
# --- volume data (resume lintas instance) ---
mkdir -p $LIT_DATA/out $LIT_DATA/out_smoke
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<25G"
say "volume $LIT_DATA, sisa ${AVAIL}G"
# --- denyut keluar mesin: log + out/ tiap 2 menit ---
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
# --- deps (skip bila sudah ada di volume) ---
if [ ! -f $LIT_DATA/venv/.ok ]; then
  say deps; lit_need ffmpeg   # system packages are checked, not installed
  lit_venv $LIT_DATA/venv && pip install -q --upgrade pip && \
  pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" soundfile librosa numpy accelerate || fail pip
  python - <<'PY' || fail deps-cuda
import torch, torchaudio, transformers, qwen_asr; assert torch.cuda.is_available(); print('deps ok', torch.__version__, torchaudio.__version__, transformers.__version__)
PY
  touch $LIT_DATA/venv/.ok
fi
pip freeze > $LIT_DATA/out/freeze-f1.txt
# --- dev set ---
if [ ! -d $LIT_DATA/devset/indonesian_dev/clips ]; then
  lit_s3 cp $LIT_STORE/lomba/devset.tar.gz $LIT_DATA/devset.tar.gz $REG --only-show-errors || fail s3-devset
  echo "$(sha256sum $LIT_DATA/devset.tar.gz | cut -c1-16)" | grep -q effcb1b34991e3ba || fail devset-sha
  mkdir -p $LIT_DATA/devset && tar xzf $LIT_DATA/devset.tar.gz -C $LIT_DATA/devset || fail untar
fi
[ "$(ls $LIT_DATA/devset/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
# --- SMOKE: 3 klip, semua tahap ---
say SMOKE; rm -rf "${LIT_DATA:?}"/out_smoke/*; python $JOB/f1_base_dev.py --dev $LIT_DATA/devset/indonesian_dev --out $LIT_DATA/out_smoke --limit 3 || fail smoke-rc
[ "$(grep -c . $LIT_DATA/out_smoke/hyp_base_none.tsv)" = 3 ] && [ "$(ls $LIT_DATA/out_smoke/emb | wc -l)" = 3 ] || fail smoke-count
# --- KERJA PENUH (resume: melewati klip yang sudah ada di out/) ---
say FULL; python $JOB/f1_base_dev.py --dev $LIT_DATA/devset/indonesian_dev --out $LIT_DATA/out || fail full-rc
N=$(grep -c . $LIT_DATA/out/hyp_base_none.tsv); NI=$(grep -c . $LIT_DATA/out/hyp_base_id.tsv); NE=$(ls $LIT_DATA/out/emb | wc -l)
[ "$N" = 372 ] && [ "$NI" = 372 ] && [ "$NE" = 372 ] || fail "final-count n=$N ni=$NI emb=$NE"
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=$N n_id=$NI emb=$NE runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/F1_BASE_DEV_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N emb=$NE"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
