#!/bin/bash
# OMNI-ES — probe ZERO-SHOT Qwen3-Omni-30B-A3B-Instruct (vLLM 0.23.0 = runtime juri) utk es-en, di DUA set:
#   (1) Miami val 1.215 klip (8 sesi lintas-keluarga, penutur & percakapan BEDA dari data latih r2) — proksi generalisasi;
#   (2) devset MDC 155 klip — pembanding dgn kolam yang sudah ada. Dua varian prompt: 'resmi' & 'eses' (campur kode, tanpa terjemahan).
# HIPOTESIS (15 Sep, sebelum terbang): Omni ZS terbaik di Miami ≤0,25 WER resmi (Qwen3-ASR-1.7B ZS 0,2751; r2 SFT 0,2288) — bila ya, Omni layak LoRA.
# GERBANG TUTUP: Omni ZS Miami >0,25 ATAU di devset tidak mengungguli ZSes 1.7B (0,1658 +pasca) → jalur Omni es-en DITUTUP, tak ada belanja lanjutan.
# Penilaian (skor resmi + penjaga loop) dilakukan di VPS dari hyp jsonl; job ini hanya mendekode. Anggaran probe ≤$2 (saldo bersama $10,3).
# DOKCEK: struktur & jebakan = lomba-transkripsi/v2/jobs/uji_omni_vllm.sh (LULUS jv 13 Sep): venv vllm==0.23.0 lalu transformers==4.57.6;
#   skip_mm_profiling (bug cu_seqlens 0.23.0); MAX_JOBS kecil + FLASHINFER_NVCC_THREADS=1 + swap 48G (JIT FlashInfer OOM host 30 cicc);
#   volume baru mentah → mkfs; systemd-oomd dimatikan; pagar restart-loop ≤3; cache JIT di /data. CLAUDE.md §7b-7d.
# Env: RUNID (wajib), MID, MAXSEQ (16), CHUNK (64), VARIAN (resmi,eses). Marker OMNI_ES_VLLM_DONE (n=) / FAIL (alasan=). RESUME per id di jsonl.
set -u
RUNID="${RUNID:?RUNID wajib}"; MID="${MID:-Qwen/Qwen3-Omni-30B-A3B-Instruct}"; MAXSEQ="${MAXSEQ:-16}"; CHUNK="${CHUNK:-64}"; VARIAN="${VARIAN:-resmi,eses}"
NAME=omni_es_vllm; S3=s3://lomba-arsip-khafid-2026/lomba/es/v2; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME; mkdir -p $OUT
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/OMNI_ES_VLLM_FAIL-$RUNID" $REG; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive
command -v aws >/dev/null || fail awscli
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk
blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV (volume baru, blkid kosong)"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT; AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk /data ${AVAIL}G<25G"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) ip=$(curl -s -m 5 ifconfig.me) | /data $DEV sisa ${AVAIL}G | boot=$(uptime -s)"
RC=$(( $(cat $OUT/restart_count.$RUNID 2>/dev/null || echo 0) + 1 )); echo $RC > $OUT/restart_count.$RUNID
journalctl -k --no-pager -b -1 -n 300 2>/dev/null | grep -iE "oom|killed process|xid|nvrm|panic" | tail -5 | sed 's/^/  [k-prev] /' | cut -c1-200
[ "$RC" -le 3 ] || fail "restart-loop mulai ke-$RC"
systemctl disable --now systemd-oomd >/dev/null 2>&1 && say "systemd-oomd dimatikan"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
say deps
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y ffmpeg python3-venv python3-dev build-essential >/dev/null 2>&1 && { ok=1; break; }; say "apt gagal, coba $i"; sleep 20; done; [ "$ok" = 1 ] || fail apt-5x
VV=/data/venv_vllm
cek_venv(){ $VV/bin/python -c "import torch, torchvision, transformers, vllm, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; assert vllm.__version__.startswith('0.23'), vllm.__version__; print('deps ok torch', torch.__version__, 'vllm', vllm.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"; }
if ! cek_venv; then
  say "venv_vllm dipasang (vllm==0.23.0 menarik torch pasangannya)"; rm -rf $VV; python3 -m venv $VV && $VV/bin/pip install -q --upgrade pip && \
  $VV/bin/pip install -q "vllm==0.23.0" && $VV/bin/pip install -q "transformers==4.57.6" soundfile librosa huggingface_hub || fail pip
  cek_venv || fail deps-versi
fi
export PATH=$VV/bin:$PATH HF_HOME=/data/hf
export MAX_JOBS="${MAX_JOBS:-6}" FLASHINFER_NVCC_THREADS=1 VLLM_CACHE_ROOT=/data/cache/vllm FLASHINFER_WORKSPACE_BASE=/data/cache/flashinfer TORCHINDUCTOR_CACHE_DIR=/data/cache/inductor TRITON_CACHE_DIR=/data/cache/triton
mkdir -p /data/cache; if [ ! -f /data/swap48 ]; then fallocate -l 48G /data/swap48 && chmod 600 /data/swap48 && mkswap -q /data/swap48 || fail swap; fi
swapon /data/swap48 2>/dev/null; say "swap $(free -g | awk '/Swap/{print $2}')G MAX_JOBS=$MAX_JOBS nproc=$(nproc) ram=$(free -g | awk '/Mem/{print $2}')G"
say data
[ -f /data/sft_es/.ok ] || { aws s3 cp $S3L/es/sft_es.tar /data/sft_es.tar $REG --only-show-errors || fail s3-data; sha256sum /data/sft_es.tar | grep -q "^fec026a7e0ef2745" || fail data-sha; tar xf /data/sft_es.tar -C /data || fail untar; rm -f /data/sft_es.tar; touch /data/sft_es/.ok; }
[ "$(ls /data/sft_es/wav | wc -l)" = 155 ] || fail data-count
if [ ! -f /data/es/.ok ]; then
  aws s3 cp $S3L/es/omni/omni_es_data.tar /data/omni_es_data.tar $REG --only-show-errors || fail s3-miami
  sha256sum /data/omni_es_data.tar | grep -q "^087977de734c8b0a" || fail miami-sha
  mkdir -p /data/es && tar xf /data/omni_es_data.tar -C /data/es --strip-components=1 || fail untar-miami; rm -f /data/omni_es_data.tar
  [ "$(ls /data/es/miami | wc -l)" = 1215 ] || fail miami-count
  python - <<'PY' || fail wav-utuh
import soundfile as sf, glob, random
fs = sorted(glob.glob('/data/es/miami/*.wav')); random.seed(0)
for f in random.sample(fs, 30): i = sf.info(f); assert i.samplerate == 16000 and i.frames > 1600, (f, i.samplerate, i.frames)
print('ada != utuh: 30 sampel wav miami OK')
PY
  touch /data/es/.ok
fi
M=/data/models/omni30
if [ ! -f $M/.complete ]; then
  AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 80 ] || fail=disk fail "disk /data ${AVAIL}G<80G utk model 30B"
  say "unduh $MID → $M"; mkdir -p $M
  python - <<PY || fail unduh-model
from huggingface_hub import snapshot_download
print('unduh selesai', snapshot_download("$MID", local_dir="$M", max_workers=16))
PY
  [ -f $M/config.json ] || fail model-config; touch $M/.complete
fi
say "model: $(du -sh $M | cut -f1) | /data sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G"
say SMOKE; rm -rf $OUT/smoke; mkdir -p $OUT/smoke
python $JOB/omni_es_vllm.py --model $M --manifest /data/es/manifest_dev.jsonl --outdir $OUT/smoke --varian resmi --limit 3 --chunk 3 --max_num_seqs "$MAXSEQ" >> $LOG 2>&1 || fail smoke-rc
python - <<PY >> $LOG 2>&1 || fail smoke-isi
import json; d=[json.loads(l) for l in open('$OUT/smoke/hyp_dev_resmi.jsonl')]; assert len(d)==3, d
assert sum(1 for x in d if x['hyp'].strip())>=2, d; print('smoke OK', [x['hyp'][:80] for x in d])
PY
say "FULL varian=$VARIAN maxseq=$MAXSEQ chunk=$CHUNK"
python $JOB/omni_es_vllm.py --model $M --manifest /data/es/manifest_miami.jsonl,/data/es/manifest_dev.jsonl --outdir $OUT --varian "$VARIAN" --chunk "$CHUNK" --max_num_seqs "$MAXSEQ" >> $LOG 2>&1 || fail full-rc
NH=0; for f in $OUT/hyp_*.jsonl; do n=$(grep -c . $f); say "$(basename $f) $n baris"; NH=$((NH+1)); done
[ "$NH" -ge 4 ] || fail "hyp hanya $NH berkas"
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$NH berkas varian=$VARIAN model=$MID runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/OMNI_ES_VLLM_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NH berkas hyp"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
