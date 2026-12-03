#!/bin/bash
# EVAL-FP8 (16 Sep 2026) — UKUR MUTU bobot Omni hasil kuantisasi FP8 di dev 372, lewat vLLM (jalur yang sama dgn juri).
# GERBANG MUTU (ditetapkan SEBELUM melihat hasil, 16 Sep): bf16 = 0,2083 (dua dump sepakat: 0,20829 & 0,20824).
#   Lantai derau kita ±0,34 poin → FP8 SAH dipakai bila wer_resmi ≤ 0,2117. Di atas itu: kuantisasi merusak, paket TIDAK dikirim
#   betapapun kecilnya. Menetapkan ambang lebih dulu supaya hasil mengecewakan tidak bisa dibenarkan belakangan.
# Latar: paket 71,6 GB DITOLAK platform 3× (`zip I/O error`, main.py tak pernah jalan); FP8 menurunkannya ke ±39 GB.
# DOKCEK (16 Sep, dibaca sebelum menulis): (a) v2/jobs/eval_omni_vllm_lora.sh — blok venv_vllm (vllm 0.23.0 +
#   transformers 4.57.6 + soundfile/librosa), env MAX_JOBS/FLASHINFER_NVCC_THREADS/VLLM_CACHE_ROOT + swap 48G untuk JIT
#   FlashInfer, dan pemanggilan uji_omni_vllm.py (--limit 3 utk smoke lalu --chunk 64 utk 372, --varian jvid) disalin apa
#   adanya karena sudah lulus di A100; (b) d1_prep.sh:35 — wav dev berasal dari devset.tar.gz di B2 lomba/ (372 klip di
#   devset/indonesian_dev/clips), itulah yang diekstrak di sini; (c) k1_kemas.sh — gerbang compute capability (juri A100
#   cc 8.0; cc≥12 memicu MoE JIT tanpa nvcc) disalin supaya uji tak jalan di kartu yang tak mewakili juri;
#   (d) docs vLLM-Omni + uv.lock runtime — compressed-tensors 0.17.0 ada di runtime juri, jadi checkpoint FP8 sah dimuat.
# Env: RUNID, MODEL_S3 (prefix model FP8 di B2), WER_BF16 (pembanding), AMBANG (default 0.2117).
# Marker EVAL_FP8_DONE/FAIL-<RUNID> (DONE bawa n= + wer + delta + vonis). Resume: model & wav yang sudah ada dilewati.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=eval_fp8; S3=s3://lomba-arsip-khafid-2026/lomba/v2; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out; MG=/data/models/omni_fp8
AMBANG="${AMBANG:-0.2117}"; WER_BF16="${WER_BF16:-0.2083}"; MAXSEQ="${MAXSEQ:-32}"; SWAP_GB="${SWAP_GB:-48}"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/EVAL_FP8_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
source /root/job/lib_job.sh
lj_mount
rm -rf $OUT; mkdir -p $OUT /data/models /data/wav
aws s3 ls "$MARK/EVAL_FP8_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
say deps; lj_deps_dasar
NEED=90; [ -d $MG ] && NEED=40; lj_disk_gate $NEED "model FP8 31 GB + venv vllm + cache JIT"
nvidia-smi conf-compute -srs 1 >/dev/null 2>&1 || true   # 24 Sep: GPU .CC wajib di-set ready SEBELUM CUDA (insiden 0150qv Error 802); no-op di non-CC
nvidia-smi -L >> $LOG 2>&1 || fail tanpa-gpu
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' '); say "GPU cc $CC"
case "$CC" in 8.0|8.6|8.9|9.0) ;; *) fail "gpu-cc-$CC-tak-sah (juri A100 cc 8.0; cc≥12 memicu MoE JIT tanpa nvcc)";; esac
# --- model FP8 ---
if [ ! -f $MG/config.json ]; then
  say "unduh model FP8 dari ${MODEL_S3:?MODEL_S3 wajib}"
  mkdir -p $MG; aws s3 sync "$MODEL_S3" $MG $REG --only-show-errors || fail unduh-model
fi
python3 -c "
import json,sys
c=json.load(open('$MG/config.json'))
qc=c.get('quantization_config') or (c.get('text_config',{}) or {}).get('quantization_config')
assert qc, 'model yang diunduh BUKAN FP8 (tanpa quantization_config)'
print('quantization_config OK')" >> $LOG 2>&1 || fail model-bukan-fp8
say "model FP8 siap ($(du -sh $MG | cut -f1))"
# --- data dev (wav 372 + rujukan) ---
# Penanda, BUKAN jumlah berkas: percobaan sebelumnya meninggalkan 372 wav MENTAH di volume, sehingga syarat
# "jumlah < 372" tak terpenuhi dan konversi dilewati diam-diam — gerbang 16k lalu menolaknya (insiden 1350ef).
# Ada ≠ utuh: yang menentukan adalah penanda bahwa konversi BENAR-BENAR selesai, dan direktori dibersihkan dulu.
if [ ! -f /data/wav/.dev16k_ok ]; then
  rm -rf /data/wav/dev
  say "unduh devset"; aws s3 cp $S3L/devset.tar.gz /data/devset.tar.gz $REG --only-show-errors || fail unduh-devset
  mkdir -p /data/raw/devset && tar xzf /data/devset.tar.gz -C /data/raw/devset || fail ekstrak-devset
  # Jangan tebak struktur arsip: CARI direktori clips-nya. (16 Sep: kutebak satu tingkat meleset → fail salin-wav.)
  SRCW=$(find /data/raw/devset -maxdepth 4 -type d -name clips | head -1)
  [ -n "$SRCW" ] || fail "devset-tanpa-dir-clips (isi: $(find /data/raw/devset -maxdepth 3 -type d | head -5 | tr '\n' ' '))"
  say "sumber wav: $SRCW ($(ls "$SRCW" | wc -l) berkas)"
  # KONVERSI, bukan salin: uji_omni_vllm.py menuntut /data/wav/dev/<id>.wav pada 16 kHz (assert sr==16000), sedangkan
  # klip devset masih format aslinya → soundfile gagal membaca (insiden 1335ef). d1_prep melakukan konversi ini di
  # jalurnya sendiri; di sini dikerjakan langsung supaya job tidak bergantung pada volume bekas job lain.
  mkdir -p /data/wav/dev
  for FW in "$SRCW"/*; do
    BW=$(basename "$FW"); IDW="${BW%.*}"
    [ -f "/data/wav/dev/$IDW.wav" ] || ffmpeg -nostdin -loglevel error -y -i "$FW" -ar 16000 -ac 1 -c:a pcm_s16le "/data/wav/dev/$IDW.wav" || fail "konversi-$BW"
  done
  say "konversi 16k selesai: $(ls /data/wav/dev | wc -l) wav"
  touch /data/wav/.dev16k_ok
  rm -f /data/devset.tar.gz
fi
[ "$(ls /data/wav/dev | wc -l)" -ge 372 ] || fail "wav-dev-kurang ($(ls /data/wav/dev | wc -l))"
# gerbang isi, bukan sekadar jumlah: berkas DIBUKA dan laju cuplikannya diperiksa (ada ≠ utuh).
# Pakai modul `wave` (stdlib) — versi sebelumnya memakai soundfile yang BELUM terpasang di titik ini, sehingga
# ImportError menyamar sebagai "wav bukan 16k" (insiden 1555ef). Gerbang yang salah lapor lebih buruk dari tanpa gerbang.
python3 -c "
import wave, glob
f = sorted(glob.glob('/data/wav/dev/*.wav'))[0]
with wave.open(f) as w:
    sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
assert sr == 16000, f'{f} sr={sr} (harus 16000)'
assert ch == 1, f'{f} channel={ch} (harus mono)'
print(f'GERBANG wav OK: sr={sr} mono dur={n/sr:.1f}s')" >> $LOG 2>&1 || fail wav-bukan-16k
aws s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev-jsonl
# --- venv vllm (versi SAMA dgn runtime juri: vllm 0.23.0 + transformers 4.57.6) ---
cek_venv(){ /data/venv_vllm/bin/python -c "import torch, transformers, vllm, soundfile; assert torch.cuda.is_available(); assert transformers.__version__.startswith('4.57')" 2>/dev/null; }
if ! cek_venv; then
  say "pasang venv_vllm (vllm 0.23.0 + transformers 4.57.6 = versi juri)"; rm -rf /data/venv_vllm
  python3 -m venv /data/venv_vllm && /data/venv_vllm/bin/pip install -q --upgrade pip || fail venv
  /data/venv_vllm/bin/pip install -q "vllm==0.23.0" && /data/venv_vllm/bin/pip install -q "transformers==4.57.6" soundfile librosa huggingface_hub || fail pip
  cek_venv || fail deps-versi
fi
export PATH=/data/venv_vllm/bin:$PATH HF_HOME=/data/hf
python -m pip freeze > $OUT/freeze-vllm.txt
# GERBANG PENTING: bobot dikuantisasi pakai transformers 5.x, tapi juri memuat dgn vllm 0.23/transformers 4.57.
# Kalau config hasil kuantisasi tak terbaca versi juri, ketahuan DI SINI — bukan setelah 76 mnt unggah.
python -c "
from transformers import AutoConfig, AutoProcessor
c = AutoConfig.from_pretrained('$MG'); p = AutoProcessor.from_pretrained('$MG')
print('GERBANG versi-juri OK:', type(p).__name__, c.model_type)" >> $LOG 2>&1 || fail config-fp8-tak-terbaca-versi-juri
export MAX_JOBS="${MAX_JOBS:-6}" FLASHINFER_NVCC_THREADS=1 VLLM_CACHE_ROOT=/data/cache/vllm FLASHINFER_WORKSPACE_BASE=/data/cache/flashinfer TORCHINDUCTOR_CACHE_DIR=/data/cache/inductor
mkdir -p /data/cache
if [ ! -f /data/swap48 ]; then fallocate -l ${SWAP_GB}G /data/swap48 && chmod 600 /data/swap48 && mkswap -q /data/swap48 || fail swap; fi
swapon /data/swap48 2>/dev/null; say "swap $(free -g | awk '/Swap/{print $2}')G MAX_JOBS=$MAX_JOBS"
# --- SMOKE 3 klip lalu FULL 372 ---
say SMOKE; rm -rf $OUT/smoke; mkdir -p $OUT/smoke
python /root/job/uji_omni_vllm.py --model $MG --dev $OUT/dev_all.jsonl --out $OUT/smoke --limit 3 --chunk 3 --max_num_seqs "$MAXSEQ" --varian jvid >> $LOG 2>&1 || fail smoke-rc
python -c "import json; e=json.load(open('$OUT/smoke/eval_vllm.json')); assert e['n']==3 and e['hyp_kosong']<3, e; print('smoke OK', e['wer_resmi'])" >> $LOG 2>&1 || fail smoke-hasil
say "FULL 372 klip"
python /root/job/uji_omni_vllm.py --model $MG --dev $OUT/dev_all.jsonl --out $OUT --chunk 64 --max_num_seqs "$MAXSEQ" --varian jvid >> $LOG 2>&1 || fail full-rc
N=$(python -c "import json; print(json.load(open('$OUT/eval_vllm.json'))['n'])"); [ "$N" -ge 300 ] || fail "hasil hanya $N klip"
VONIS=$(python -c "
import json
e=json.load(open('$OUT/eval_vllm.json')); w=e['wer_resmi']; bf=float('$WER_BF16'); amb=float('$AMBANG')
d=(w-bf)*100
print(f\"n={e['n']} wer_fp8={w:.4f} wer_bf16={bf:.4f} delta={d:+.2f}poin ambang={amb:.4f} sec_per_klip={e['sec_per_klip']} vonis={'LULUS' if w<=amb else 'TOLAK'}\")")
say "$VONIS"; echo "$VONIS" > $OUT/vonis.txt
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE $VONIS runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
aws s3 cp /tmp/done.txt "$MARK/EVAL_FP8_DONE-$RUNID" $REG || fail s3-marker
say "DONE"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
