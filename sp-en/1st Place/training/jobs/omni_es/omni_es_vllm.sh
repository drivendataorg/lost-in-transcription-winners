#!/bin/bash
# OMNI-ES — probe ZERO-SHOT Qwen3-Omni-30B-A3B-Instruct (vLLM 0.23.0 = runtime juri) utk es-en, di DUA set:
#   (1) Miami val 1.215 klip (8 sesi lintas-keluarga, penutur & percakapan BEDA dari data latih r2) — proksi generalisasi;
#   (2) devset MDC 155 klip — pembanding dgn kolam yang sudah ada. Dua varian prompt: 'resmi' & 'eses' (campur kode, tanpa terjemahan).
# HIPOTESIS (15 Sep, sebelum terbang): Omni ZS terbaik di Miami ≤0,25 WER resmi (Qwen3-ASR-1.7B ZS 0,2751; r2 SFT 0,2288) — bila ya, Omni layak LoRA.
# GERBANG TUTUP: Omni ZS Miami >0,25 ATAU di devset tidak mengungguli ZSes 1.7B (0,1658 +pasca) → jalur Omni es-en DITUTUP, tak ada belanja lanjutan.
# Penilaian (skor resmi + penjaga loop) dilakukan di VPS dari hyp jsonl; job ini hanya mendekode. Anggaran probe ≤$2 (saldo bersama $10,3).
# DOKCEK: struktur & jebakan = lomba-transkripsi/v2/jobs/uji_omni_vllm.sh (LULUS jv 13 Sep): venv vllm==0.23.0 lalu transformers==4.57.6;
#   skip_mm_profiling (bug cu_seqlens 0.23.0); MAX_JOBS kecil + FLASHINFER_NVCC_THREADS=1 (JIT FlashInfer OOM host 30 cicc; the original VM also added
#   a 48G swap file, removed in this release); cache JIT di $LIT_DATA. CLAUDE.md §7b-7d.
# Env: RUNID (wajib), MID, MAXSEQ (16), CHUNK (64), VARIAN (resmi,eses). Marker OMNI_ES_VLLM_DONE (n=) / FAIL (alasan=). RESUME per id di jsonl.
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; MID="${MID:-Qwen/Qwen3-Omni-30B-A3B-Instruct}"; MAXSEQ="${MAXSEQ:-16}"; CHUNK="${CHUNK:-64}"; VARIAN="${VARIAN:-resmi,eses}"
NAME=omni_es_vllm; S3=$LIT_STORE/lomba/es/v2; S3L=$LIT_STORE/lomba
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME; mkdir -p $OUT
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/OMNI_ES_VLLM_FAIL-$RUNID" $REG; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
mkdir -p $OUT; AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<25G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) | $LIT_DATA sisa ${AVAIL}G | boot=$(uptime -s)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
say deps
lit_need_pyh; lit_need uv; lit_need ffmpeg gcc g++ make   # release: checks only, installs nothing
VV=$LIT_DATA/venv_vllm
cek_venv(){ $VV/bin/python -c "import torch, torchvision, transformers, vllm, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; assert vllm.__version__.startswith('0.23'), vllm.__version__; print('deps ok torch', torch.__version__, 'vllm', vllm.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"; }
if ! cek_venv; then
  say "venv_vllm dipasang (vllm==0.23.0 menarik torch pasangannya)"; rm -rf "${VV:?}"; lit_venv $VV && $VV/bin/pip install -q --upgrade pip && \
  $VV/bin/pip install -q "vllm==0.23.0" && $VV/bin/pip install -q "transformers==4.57.6" soundfile librosa huggingface_hub || fail pip
  cek_venv || fail deps-versi
fi
export PATH=$VV/bin:$PATH HF_HOME=$LIT_DATA/hf
export MAX_JOBS="${MAX_JOBS:-6}" FLASHINFER_NVCC_THREADS=1 VLLM_CACHE_ROOT=$LIT_DATA/cache/vllm FLASHINFER_WORKSPACE_BASE=$LIT_DATA/cache/flashinfer TORCHINDUCTOR_CACHE_DIR=$LIT_DATA/cache/inductor TRITON_CACHE_DIR=$LIT_DATA/cache/triton
mkdir -p $LIT_DATA/cache; say "swap $(free -g | awk '/Swap/{print $2}')G MAX_JOBS=$MAX_JOBS nproc=$(nproc) ram=$(free -g | awk '/Mem/{print $2}')G"
say data
[ -f $LIT_DATA/sft_es/.ok ] || { lit_s3 cp $S3L/es/sft_es.tar $LIT_DATA/sft_es.tar $REG --only-show-errors || fail s3-data; sha256sum $LIT_DATA/sft_es.tar | grep -q "^fec026a7e0ef2745" || fail data-sha; tar xf $LIT_DATA/sft_es.tar -C $LIT_DATA || fail untar; rm -f $LIT_DATA/sft_es.tar; touch $LIT_DATA/sft_es/.ok; }
[ "$(ls $LIT_DATA/sft_es/wav | wc -l)" = 155 ] || fail data-count
if [ ! -f $LIT_DATA/es/.ok ]; then
  lit_s3 cp $S3L/es/omni/omni_es_data.tar $LIT_DATA/omni_es_data.tar $REG --only-show-errors || fail s3-miami
  sha256sum $LIT_DATA/omni_es_data.tar | grep -q "^087977de734c8b0a" || fail miami-sha
  mkdir -p $LIT_DATA/es && tar xf $LIT_DATA/omni_es_data.tar -C $LIT_DATA/es --strip-components=1 || fail untar-miami; rm -f $LIT_DATA/omni_es_data.tar
  [ "$(ls $LIT_DATA/es/miami | wc -l)" = 1215 ] || fail miami-count
  python - <<'PY' || fail wav-utuh
import soundfile as sf, glob, os, random
fs = sorted(glob.glob(os.environ['LIT_DATA'] + '/es/miami/*.wav')); random.seed(0)
for f in random.sample(fs, 30): i = sf.info(f); assert i.samplerate == 16000 and i.frames > 1600, (f, i.samplerate, i.frames)
print('ada != utuh: 30 sampel wav miami OK')
PY
  touch $LIT_DATA/es/.ok
fi
M=$LIT_DATA/models/omni30
if [ ! -f $M/.complete ]; then
  AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 80 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<80G utk model 30B"
  say "unduh $MID → $M"; mkdir -p $M
  python - <<PY || fail unduh-model
from huggingface_hub import snapshot_download
print('unduh selesai', snapshot_download("$MID", local_dir="$M", max_workers=16))
PY
  [ -f $M/config.json ] || fail model-config; touch $M/.complete
fi
say "model: $(du -sh $M | cut -f1) | $LIT_DATA sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G"
say SMOKE; rm -rf "${OUT:?}"/smoke; mkdir -p $OUT/smoke
python $JOB/omni_es_vllm.py --model $M --manifest $LIT_DATA/es/manifest_dev.jsonl --outdir $OUT/smoke --varian resmi --limit 3 --chunk 3 --max_num_seqs "$MAXSEQ" >> $LOG 2>&1 || fail smoke-rc
python - <<PY >> $LOG 2>&1 || fail smoke-isi
import json; d=[json.loads(l) for l in open('$OUT/smoke/hyp_dev_resmi.jsonl')]; assert len(d)==3, d
assert sum(1 for x in d if x['hyp'].strip())>=2, d; print('smoke OK', [x['hyp'][:80] for x in d])
PY
say "FULL varian=$VARIAN maxseq=$MAXSEQ chunk=$CHUNK"
python $JOB/omni_es_vllm.py --model $M --manifest $LIT_DATA/es/manifest_miami.jsonl,$LIT_DATA/es/manifest_dev.jsonl --outdir $OUT --varian "$VARIAN" --chunk "$CHUNK" --max_num_seqs "$MAXSEQ" >> $LOG 2>&1 || fail full-rc
NH=0; for f in $OUT/hyp_*.jsonl; do n=$(grep -c . $f); say "$(basename $f) $n baris"; NH=$((NH+1)); done
[ "$NH" -ge 4 ] || fail "hyp hanya $NH berkas"
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$NH berkas varian=$VARIAN model=$MID runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/OMNI_ES_VLLM_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NH berkas hyp"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
