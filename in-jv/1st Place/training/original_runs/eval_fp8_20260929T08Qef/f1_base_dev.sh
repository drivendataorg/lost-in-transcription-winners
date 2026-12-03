#!/bin/bash
# FASE 1.0 — hypothesis netral + embedding kata di dev set. Jalan di Verda SPOT (root), resumable lewat volume /data.
# Dipasang & dipantau oleh v2/infra/verda_luncur.py (RUNID dari env). Marker S3: F1_BASE_DEV_DONE-<RUNID> / F1_BASE_DEV_FAIL-<RUNID>.
# DOKCEK (dicek per-huruf 27 Agu 2026):
#  - Qwen/Qwen3-ASR-1.7B (HF, Apache-2.0). qwen-asr==0.0.6: Qwen3ASRModel.from_pretrained(path, max_inference_batch_size=32,
#    dtype=torch.bfloat16, device_map="cuda"); m.transcribe(audio=[wav paths], language=None|"Indonesian") → objek .text  (sama dgn main.py v1 yang lulus di runtime resmi).
#  - torchaudio.pipelines.MMS_FA (bobot CC-BY-4.0): bundle.get_model(with_star=False), get_tokenizer(), get_aligner(); emission=model(wav)[0];
#    token_spans=aligner(emission[0], tokenizer(words)); kamus huruf a-z + "'" (lowercase, tanpa diakritik); frame 20 ms.
#  - microsoft/wavlm-base-plus (MIT): WavLMModel + Wav2Vec2FeatureExtractor 16 kHz; output_hidden_states; frame 20 ms.
#  - Dev set: s3://lomba-arsip-khafid-2026/lomba/devset.tar.gz sha256 prefix effcb1b34991e3ba (inventaris v2 0.2).
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=f1_base_dev; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
# idempoten lintas boot: marker DONE/FAIL utk RUNID ini sudah ada → tidak ada yang dikerjakan
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/F1_BASE_DEV_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export PATH=/data/venv/bin:$PATH
command -v aws >/dev/null || { apt-get -qq update && apt-get -qq install -y awscli >/dev/null 2>&1; }; command -v aws >/dev/null || { echo "FAIL alasan=awscli"; poweroff; exit 1; }
# --- volume data: pasang (resume lintas instance) ---
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""
for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-volume
blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p /data/out /data/out_smoke
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk /data ${AVAIL}G<25G"
say "volume $DEV di /data, sisa ${AVAIL}G"
# --- denyut keluar mesin: log + out/ tiap 2 menit ---
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
# --- deps (skip bila sudah ada di volume) ---
if [ ! -f /data/venv/.ok ]; then
  say deps; apt-get -qq update && apt-get -qq install -y ffmpeg python3-venv >/dev/null 2>&1 || fail apt
  python3 -m venv /data/venv && pip install -q --upgrade pip && \
  pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" soundfile librosa numpy accelerate || fail pip
  python - <<'PY' || fail deps-cuda
import torch, torchaudio, transformers, qwen_asr; assert torch.cuda.is_available(); print('deps ok', torch.__version__, torchaudio.__version__, transformers.__version__)
PY
  touch /data/venv/.ok
fi
pip freeze > /data/out/freeze-f1.txt
# --- dev set ---
if [ ! -d /data/devset/indonesian_dev/clips ]; then
  aws s3 cp s3://lomba-arsip-khafid-2026/lomba/devset.tar.gz /data/devset.tar.gz $REG --only-show-errors || fail s3-devset
  echo "$(sha256sum /data/devset.tar.gz | cut -c1-16)" | grep -q effcb1b34991e3ba || fail devset-sha
  mkdir -p /data/devset && tar xzf /data/devset.tar.gz -C /data/devset || fail untar
fi
[ "$(ls /data/devset/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
# --- SMOKE: 3 klip, semua tahap ---
say SMOKE; rm -rf /data/out_smoke/*; python /root/job/f1_base_dev.py --dev /data/devset/indonesian_dev --out /data/out_smoke --limit 3 || fail smoke-rc
[ "$(grep -c . /data/out_smoke/hyp_base_none.tsv)" = 3 ] && [ "$(ls /data/out_smoke/emb | wc -l)" = 3 ] || fail smoke-count
# --- KERJA PENUH (resume: melewati klip yang sudah ada di out/) ---
say FULL; python /root/job/f1_base_dev.py --dev /data/devset/indonesian_dev --out /data/out || fail full-rc
N=$(grep -c . /data/out/hyp_base_none.tsv); NI=$(grep -c . /data/out/hyp_base_id.tsv); NE=$(ls /data/out/emb | wc -l)
[ "$N" = 372 ] && [ "$NI" = 372 ] && [ "$NE" = 372 ] || fail "final-count n=$N ni=$NI emb=$NE"
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=$N n_id=$NI emb=$NE runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/F1_BASE_DEV_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N emb=$NE"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
