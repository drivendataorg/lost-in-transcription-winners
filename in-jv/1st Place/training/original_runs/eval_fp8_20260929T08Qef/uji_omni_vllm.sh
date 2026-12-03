#!/bin/bash
# UJI-OMNI-VLLM — dekode dev 372 dgn vLLM 0.23.0 (= versi runtime juri) utk Qwen3-Omni-30B-A3B-Instruct: LAJU + kesamaan WER vs HF.
# HIPOTESIS (13 Sep, sebelum terbang): vLLM memberi ≥4× laju vs HF batch-1 (5,8 dtk/klip) sehingga 2.118 klip tes muat < 90 mnt di A100 80 GB;
#   WER greedy vLLM ≈ HF (|Δ| ≤ 0,3 poin vs 0,2404 varian resmi). VONIS: laju ≤1,4 dtk/klip DAN |ΔWER| ≤0,3 → jalur vLLM SAH utk zip 30B;
#   laju lebih lambat → coba max_num_seqs lebih besar (satu kali) sebelum vonis; WER menyimpang >0,3 → selidiki (prompt/placeholder), bukan pakai.
# Volume BARU lit-v2-omni30v (omni30 sedang dipakai SFT); model diunduh lagi (66 GB). Env: RUNID (wajib), MID, MAXSEQ (16), CHUNK (64).
# Marker UJI_OMNIVLLM_DONE/FAIL-<RUNID>. Resume per potongan 64 klip. Perkiraan: unduh 15 mnt + muat 5 mnt + dekode 5–15 mnt.
# DOKCEK (13 Sep): uv.lock runtime: vllm 0.23.0, torch 2.11.0+cu130, transformers 4.57.6, torchvision 0.26.0 → venv ini memin vllm==0.23.0 lalu
#   transformers==4.57.6 (kombinasi yang sama dgn runtime); registry vLLM main memuat Qwen3OmniMoeForConditionalGeneration; docs multimodal_inputs
#   (audio tuple); lihat kepala uji_omni_vllm.py. Struktur job = uji_omni30.sh (terbang 13 Sep).
set -u
RUNID="${RUNID:?RUNID wajib}"; MID="${MID:-Qwen/Qwen3-Omni-30B-A3B-Instruct}"; MAXSEQ="${MAXSEQ:-16}"; CHUNK="${CHUNK:-64}"; MM_ATTN="${MM_ATTN:-}"
# 13 Sep run 1210vl FAIL smoke: vLLM 0.23.0 bug "cu_seqlens_q must be on CUDA" saat profiling encoder MM (fix #44264 baru di v0.24.0, 29 Jun 2026;
# runtime juri = 0.23.0) → skip_mm_profiling=True (default di .py) + opsi MM_ATTN=TORCH_SDPA sebagai cadangan. Catatan zip: main.py WAJIB pakai kiat yang sama.
NAME=uji_omni_vllm; S3=s3://lomba-arsip-khafid-2026/lomba/v2; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out/uji_omni_vllm
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/UJI_OMNIVLLM_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""
for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk
blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV (volume baru, blkid kosong)"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT /data/out; AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk /data ${AVAIL}G<25G"
say "volume $DEV di /data, sisa ${AVAIL}G"
# 13 Sep run 1230vl: job mulai dari AWAL 7× (tiap ±3 mnt) tepat sesudah "torch.compile took", TANPA traceback/Killed/marker → unit litjob
#   (Restart=on-failure, RestartSec 30) me-restart bash yang dibunuh utuh (cgroup) ATAU mesin reboot. Instance 90 GB RAM, model 60 GB (mmap).
#   Diagnosis wajib sebelum uang terbakar lagi: boot-time (reboot vs restart), jurnal unit run sebelumnya, pesan kernel (oom/xid/nvrm), status
#   systemd-oomd; sampler RAM tiap 15 dtk (DENYUT-RAM); PAGAR: start ke-4 → FAIL restart-loop (bukti sudah ada di job.out). systemd-oomd dimatikan
#   (pembunuh-cgroup senyap; hanya OOM kernel yang boleh membunuh, dan itu meninggalkan jejak di journalctl -k).
say "DIAG boot=$(uptime -s) mulai_ke=$(( $(cat $OUT/restart_count.$RUNID 2>/dev/null || echo 0) + 1 )) oomd=$(systemctl is-active systemd-oomd 2>/dev/null)"
journalctl -u litjob.service --no-pager -n 12 -o short-iso 2>/dev/null | sed 's/^/  [unit] /' | cut -c1-200
journalctl -k --no-pager -b -1 -n 300 2>/dev/null | grep -iE "oom|killed process|xid|nvrm|panic" | tail -8 | sed 's/^/  [k-prev] /' | cut -c1-200
journalctl -k --no-pager -n 400 2>/dev/null | grep -iE "oom|killed process|xid|nvrm|panic" | tail -8 | sed 's/^/  [k-now] /' | cut -c1-200
free -g | sed 's/^/  [ram] /'
RC=$(( $(cat $OUT/restart_count.$RUNID 2>/dev/null || echo 0) + 1 )); echo $RC > $OUT/restart_count.$RUNID
[ "$RC" -le 3 ] || fail "restart-loop mulai ke-$RC (lihat DIAG di job.out)"
systemctl disable --now systemd-oomd >/dev/null 2>&1 && say "systemd-oomd dimatikan"
( while true; do echo "DENYUT-RAM $(date -u +%H:%M:%S) $(free -g | awk '/Mem/{print "pakai "$3"G bebas "$4"G cache "$6"G"}') $(free -g | awk '/Swap/{print "swap "$3"/"$2"G"}') top=$(ps -eo rss,comm --sort=-rss | awk 'NR==2{printf "%s %dG", $2, $1/1048576}')" >> $LOG; sleep 15; done ) & RAMS=$!
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y ffmpeg python3-venv python3-dev >/dev/null 2>&1 || fail apt
nvidia-smi -L || fail deps-gpu; nvidia-smi --query-gpu=driver_version --format=csv,noheader
cek_venv(){ /data/venv_vllm/bin/python -c "import torch, torchvision, transformers, vllm, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; assert vllm.__version__.startswith('0.23'), vllm.__version__; print('deps ok torch', torch.__version__, 'vllm', vllm.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"; }
if ! cek_venv; then
  say "venv_vllm belum sah → pasang (vllm==0.23.0 menarik torch pasangannya sendiri)"; rm -rf /data/venv_vllm; python3 -m venv /data/venv_vllm && /data/venv_vllm/bin/pip install -q --upgrade pip && \
  /data/venv_vllm/bin/pip install -q "vllm==0.23.0" && /data/venv_vllm/bin/pip install -q "transformers==4.57.6" soundfile librosa huggingface_hub || fail pip
  cek_venv || fail deps-versi
fi
export PATH=/data/venv_vllm/bin:$PATH; export HF_HOME=/data/hf; pip freeze > $OUT/freeze-vllm.txt
# 13 Sep run 1310vl DIAG (FAKTA, journalctl -k): "Out of memory: Killed process (cicc)", RAM 6 GB → 60 GB dalam 30 dtk sesudah torch.compile;
#   cicc = kompilator nvcc yang dipanggil FlashInfer JIT lewat ninja; MAX_JOBS default = jumlah core (30) × ±5,7 GB anon per cicc ≫ 90 GB RAM →
#   OOM kernel membunuh cicc, systemd (OOMPolicy) menghentikan unit litjob → restart-loop senyap (run 1230vl 7×). Sumber: flashinfer CLAUDE.md +
#   DeepWiki "JIT Compilation Infrastructure": MAX_JOBS = ninja -j, FLASHINFER_NVCC_THREADS = nvcc --threads. Tuas: MAX_JOBS=6 (≈35 GB),
#   NVCC_THREADS=1, swap 48 GB di /data sebagai jaring, cache JIT/vLLM di /data agar tak dikompilasi ulang lintas instance.
#   CATATAN ZIP 30B: main.py WAJIB memasang MAX_JOBS kecil juga (RAM mesin juri tak diketahui; JIT terjadi bila kernel prebuilt tak ada utk GPU-nya).
export MAX_JOBS="${MAX_JOBS:-6}" FLASHINFER_NVCC_THREADS=1 VLLM_CACHE_ROOT=/data/cache/vllm FLASHINFER_WORKSPACE_BASE=/data/cache/flashinfer TORCHINDUCTOR_CACHE_DIR=/data/cache/inductor TRITON_CACHE_DIR=/data/cache/triton
mkdir -p /data/cache; if [ ! -f /data/swap48 ]; then fallocate -l 48G /data/swap48 && chmod 600 /data/swap48 && mkswap -q /data/swap48 || fail swap; fi
swapon /data/swap48 2>/dev/null; say "swap $(free -g | awk '/Swap/{print $2}')G MAX_JOBS=$MAX_JOBS nproc=$(nproc)"
aws s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev-jsonl
if [ ! -f /data/wav/dev/.ok ]; then
  mkdir -p /data/raw /data/wav/dev
  aws s3 cp $S3L/devset.tar.gz /data/raw/devset.tar.gz $REG --only-show-errors || fail s3-devset
  echo "$(sha256sum /data/raw/devset.tar.gz | cut -c1-16)" | grep -q effcb1b34991e3ba || fail devset-sha
  rm -rf /data/raw/devset && mkdir -p /data/raw/devset && tar xzf /data/raw/devset.tar.gz -C /data/raw/devset || fail untar
  CL=/data/raw/devset/indonesian_dev/clips; [ "$(ls $CL/*.mp3 | wc -l)" = 372 ] || fail devset-count
  for f in $CL/*.mp3; do b=$(basename "$f" .mp3); ffmpeg -nostdin -loglevel error -y -i "$f" -ac 1 -ar 16000 -c:a pcm_s16le "/data/wav/dev/$b.wav" || fail "ffmpeg-$b"; done
  [ "$(ls /data/wav/dev/*.wav | wc -l)" = 372 ] || fail wav-count; touch /data/wav/dev/.ok; rm -f /data/raw/devset.tar.gz
fi
M=/data/models/omni30
if [ ! -f $M/.complete ]; then
  AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 90 ] || fail=disk fail "disk /data ${AVAIL}G<90G utk model 30B"
  say "unduh $MID → $M"; mkdir -p $M
  python - <<PY || fail unduh-model
from huggingface_hub import snapshot_download
print('unduh selesai', snapshot_download("$MID", local_dir="$M", max_workers=16))
PY
  [ -f $M/config.json ] || fail model-config; touch $M/.complete
fi
say "model: $(du -sh $M | cut -f1)"
say SMOKE; rm -rf $OUT/smoke; mkdir -p $OUT/smoke
python /root/job/uji_omni_vllm.py --model $M --dev $OUT/dev_all.jsonl --out $OUT/smoke --limit 3 --chunk 3 --max_num_seqs "$MAXSEQ" --mm_attn "$MM_ATTN" >> $LOG 2>&1 || fail smoke-rc
python -c "import json; e=json.load(open('$OUT/smoke/eval_vllm.json')); assert e['n']==3 and e['hyp_kosong']<3, e; print('smoke OK', e['wer_resmi'], e['sec_per_klip'])" >> $LOG 2>&1 || fail smoke-isi
say "FULL max_num_seqs=$MAXSEQ chunk=$CHUNK"
if [ -f $OUT/eval_vllm.json ] && [ "$(python -c "import json; print(json.load(open('$OUT/eval_vllm.json'))['n'])")" -ge 300 ]; then say "skip-done: eval lengkap sudah ada"; else
  python /root/job/uji_omni_vllm.py --model $M --dev $OUT/dev_all.jsonl --out $OUT --chunk "$CHUNK" --max_num_seqs "$MAXSEQ" --mm_attn "$MM_ATTN" >> $LOG 2>&1 || fail full-rc
fi
N=$(python -c "import json; print(json.load(open('$OUT/eval_vllm.json'))['n'])"); [ "$N" -ge 300 ] || fail "hasil hanya $N klip"
RINGKAS=$(python -c "
import json; e=json.load(open('$OUT/eval_vllm.json')); print(f\"wer_resmi={e['wer_resmi']:.4f} wer_polos={e['wer_polos']:.4f} sec_per_klip={e['sec_per_klip']} sec_muat={e['sec_muat']} maxseq={e['max_num_seqs']}\")")
kill $SYNC $RAMS 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$N $RINGKAS model=$MID runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/UJI_OMNIVLLM_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N $RINGKAS"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
