#!/bin/bash
# COHRT-ES (1 Okt ±17:20 WIB) — UJI RUNTIME JURI Cohere-FT: konversi checkpoint (tf 5.8.1 native fp32) → FORMAT RESMI bf16 → muat & dekode dev155 di vLLM 0.23.0 +
#   transformers 4.57.6 (= image juri; vllm/model_executor/models/cohere_asr.py native) di A100 (= GPU juri) → banding dgn hyp HF tf 5.8.1 (cohereft 1705cf, 9,13).
# HIPOTESIS (SEBELUM jalan): jalur vLLM ≈ HF (Δ ≤ +0,40 = gerbang nilai_fp8; harapan |Δ| ≤ 0,2) · waktu muat+dekode 155 klip < 3 mnt ⇒ Cohere-FT LAYAK dikemas BILA vonis kolam K6 lolos.
# DOKCEK: konversi_cohere.py (baru; gerbang kunci/bentuk == resmi; buffer pra-pemroses dari resmi) · dekode_vllm_cohere.py (prompt = token kontrol vLLM cohere_asr persis) ·
#   nilai_fp8.py/lit_es/skor_resmi = SALINAN omnipak (lulus) · venv_vllm = pola omnipak (vllm 0.23.0 lalu transformers 4.57.6) · bobot resmi = mirror (sha256 = resmi).
# Env: RUNID, CF (RUNID cohereft, bawaan 20261001T1705cf), CEK (600). RESUME: tiap tahap bertanda (.ok/berkas ada). Marker COHRT_ES_DONE (n=) / COHRT_ES_FAIL (alasan=).
set -u -o pipefail
RUNID="${RUNID:?RUNID wajib}"; NAME=cohrt_es; S3=s3://lomba-arsip-khafid-2026/lomba/es; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME/$RUNID; VL=/data/venv_vllm; DR=/data/models/cohere_resmi
CF="${CF:-20261001T1705cf}"; CEK="${CEK:-600}"; DK=/data/models/cohere_ft${CEK}_resmi; SHA_RESMI=987bd3e141c7bfdb5a78f5db11397ee7737308357e6cc0a3f36a4979b158137a
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/COHRT_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive HF_HOME=/data/hf
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/COHRT_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
source $JOB/lib_job.sh || fail lib-job
lj_mount
mkdir -p $OUT; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
( while sleep 300; do say "DENYUT-LATAR $(ls -t $OUT/*.txt 2>/dev/null | head -1 | xargs -r tail -c 100 | tr -d '\n')" >> $LOG; done ) & HB=$!
say "BOOT runid=$RUNID host=$(hostname) cf=$CF cek=$CEK"
lj_disk_gate 45 "venv vllm 12 + resmi 4,2 + FT fp32 8,3 + resmi-bf16 4,2 + dev 1 + cache 3"
AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AV" -ge 45 ] || fail=disk fail "disk /data ${AV}G<45G"
nvidia-smi conf-compute -srs 1 2>/dev/null || true
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $LOG || fail nvidia-smi
say deps; lj_deps_dasar
cek_vl(){ $VL/bin/python -c "import torch, transformers, vllm, soundfile, safetensors; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; assert vllm.__version__.startswith('0.23'), vllm.__version__" 2>/dev/null; }
if ! cek_vl; then rm -rf $VL; python3 -m venv $VL && $VL/bin/pip install -q --upgrade pip && $VL/bin/pip install -q "vllm==0.23.0" && $VL/bin/pip install -q "transformers==4.57.6" soundfile librosa sentencepiece protobuf || fail pip-vllm; cek_vl || fail deps-vllm-versi; fi
$VL/bin/python -m pip freeze > $OUT/freeze_venv_vllm.txt
export PATH=$VL/bin:/usr/local/cuda/bin:$PATH MAX_JOBS=4 FLASHINFER_NVCC_THREADS=1 VLLM_CACHE_ROOT=/data/cache/vllm TORCHINDUCTOR_CACHE_DIR=/data/cache/inductor TRITON_CACHE_DIR=/data/cache/triton
[ -f $DR/.ok ] || { $VL/bin/python -c "from huggingface_hub import snapshot_download as s; s('evewashere/cohere-transcribe-03-2026-ungated', local_dir='$DR', ignore_patterns=['assets/*','demo/*','.eval_results/*'])" >> $LOG 2>&1 && touch $DR/.ok; } || fail unduh-resmi
[ "$(sha256sum $DR/model.safetensors | cut -c1-64)" = "$SHA_RESMI" ] || fail sha-resmi-beda
if [ ! -f $DK/.ok ]; then
  SZ=$(aws s3 ls "$S3/v2/cohereft_es/$CF/ckpt/langkah_$CEK/model.safetensors" $REG | awk '{print $3}'); [ -n "$SZ" ] || fail ckpt-ft-tak-ada
  lj_unduh_besar "$S3/v2/cohereft_es/$CF/ckpt/langkah_$CEK/model.safetensors" /data/ft.safetensors "$SZ" "$REG" || fail unduh-ft
  $VL/bin/python $JOB/konversi_cohere.py /data/ft.safetensors $DR $DK > $OUT/konversi.txt 2>&1; cat $OUT/konversi.txt | tee -a $LOG
  grep -q KONVERSI-OK $OUT/konversi.txt || fail konversi; rm -f /data/ft.safetensors; touch $DK/.ok
fi
$VL/bin/python -c "from transformers import AutoConfig, AutoTokenizer; c=AutoConfig.from_pretrained('$DK', trust_remote_code=True); t=AutoTokenizer.from_pretrained('$DK', trust_remote_code=True); print('GERBANG muat 4.57.6:', c.architectures, type(t).__name__)" | tee -a $LOG || fail config-tokenizer-4576
[ -f /data/dev/.ok ] || { aws s3 cp "$S3/enspa_dev.tar.gz" /data/enspa_dev.tar.gz $REG --only-show-errors && mkdir -p /data/dev && tar -xzf /data/enspa_dev.tar.gz -C /data/dev && rm -f /data/enspa_dev.tar.gz && touch /data/dev/.ok; } || fail unduh-devset
META=$(find /data/dev -name metadata.tsv -print -quit); KL=$(dirname "$(find /data/dev -name '*.mp3' | head -1)"); [ "$(ls $KL/*.mp3 | wc -l)" = 155 ] || fail devset-bukan-155
mkdir -p /data/devwav; for f in $KL/*.mp3; do b=$(basename $f .mp3); [ -f /data/devwav/$b.wav ] || ffmpeg -nostdin -loglevel error -y -i $f -ac 1 -ar 16000 /data/devwav/$b.wav || fail "wav $b"; done
ls /data/devwav/*.wav | sort | python3 -c "import sys, json, os; [print(json.dumps({'id': os.path.basename(l.strip())[:-4], 'audio': l.strip()})) for l in sys.stdin if l.strip()]" > $OUT/dev.jsonl
[ "$(grep -c . $OUT/dev.jsonl)" = 155 ] || fail daftar-dev
aws s3 cp "$S3/v2/cohereft_es/$CF/out/dev_cft$CEK.jsonl" /tmp/hf.jsonl $REG --only-show-errors || fail acuan-hf
python3 -c "import json; [print(d['id'] + '.wav\t' + d['text']) for d in map(json.loads, open('/tmp/hf.jsonl'))]" > $OUT/hyp_hf.tsv; [ "$(grep -c . $OUT/hyp_hf.tsv)" = 155 ] || fail acuan-hf-baris
say "SMOKE vLLM (3 klip)"; head -3 $OUT/dev.jsonl > $OUT/smoke.jsonl
timeout 1800 $VL/bin/python $JOB/dekode_vllm_cohere.py $DK $OUT/smoke.jsonl $OUT/smoke.tsv > $OUT/smoke_dek.txt 2>&1 || { tail -30 $OUT/smoke_dek.txt | cut -c1-300; fail smoke-vllm; }
grep SELESAI $OUT/smoke_dek.txt | tee -a $LOG; [ "$(cut -f2 $OUT/smoke.tsv | grep -c .)" -ge 2 ] || fail smoke-kosong
sleep 5; [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" = 0 ] || fail gpu-tak-bebas
say "DEKODE dev155 vLLM"; t0=$(date +%s)
timeout 3600 $VL/bin/python $JOB/dekode_vllm_cohere.py $DK $OUT/dev.jsonl $OUT/hyp_vllm.tsv > $OUT/dev_dek.txt 2>&1 || { tail -30 $OUT/dev_dek.txt | cut -c1-300; fail dekode-dev; }
grep SELESAI $OUT/dev_dek.txt | tee -a $LOG; say "dekode dev $(( $(date +%s) - t0 )) dtk (proses penuh, termasuk muat)"
$VL/bin/python $JOB/nilai_fp8.py $OUT/hyp_hf.tsv $OUT/hyp_vllm.tsv "$META" /data/devwav > $OUT/nilai.txt 2>&1 || { cat $OUT/nilai.txt; fail nilai; }
cat $OUT/nilai.txt | tee -a $LOG
say "unggah model resmi-bf16 ke B2"; aws s3 sync $DK "$OUTS3/cohere_ft${CEK}_resmi/" $REG --only-show-errors --exclude ".ok" || fail s3-model
kill $SYNC $HB 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=155 $(grep -E 'Δ' $OUT/nilai.txt) runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/COHRT_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=155"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
