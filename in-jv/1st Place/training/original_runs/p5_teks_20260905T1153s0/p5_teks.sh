#!/bin/bash
# P5 — PABRIK TEKS run-5 (naik dosis ≥10×) di GPU Verda dgn volume /data persisten. Marker: P5_TEKS_DONE/FAIL-<RUNID>.
# Env: NP (slot paralel llama-server, default 8), LIMIT_A (uji: batasi prompt tahap A), MAXTOK (default 3000; Gemma 4 = model berpikir).
# DOKCEK (5 Sep 2026): llama.cpp dipatok TAG b10793 (run-4 memakai clone tanpa tag → tidak reproduksibel; kini --branch b10793),
#  build CUDA: cmake -DGGML_CUDA=ON, target llama-server + llama-cli. llama-server: -np N slot paralel (continuous batching),
#  -c = konteks total (dibagi per slot → 4096/slot), -fa on, endpoint OpenAI-compatible /v1/chat/completions (seed/temperature/top_p per
#  permintaan), --reasoning-format deepseek memisahkan isi berpikir ke reasoning_content sehingga content = jawaban akhir saja.
#  GGUF: bartowski/google_gemma-4-26B-A4B-it-GGUF Q4_K_M (~16 GB; gerbang ukuran >12e9 + magic GGUF; sha256 dicatat di log utk dipatok).
#  Tahap A (prompt segar, pabrik5/prompts_run5a.jsonl) → saring → tahap B jawakan (seed_prompts_run3.py --prefix r5j) → saring → mutu.py.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=p5_teks; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; NP="${NP:-12}"; LIMIT_A="${LIMIT_A:-0}"; MAXTOK="${MAXTOK:--1}"; SHARD="${SHARD:-0}"; NSHARD="${NSHARD:-1}"; CTX="${CTX:-16384}"   # 12 slot × 16k ctx (KV ≈ sama dgn 6×32k); shard = pecah prompt ke beberapa GPU   # user 5 Sep: "llm biarkan reasoning, jangan pangkas kualitas, jangan batasi" → max_tokens -1 (tak terbatas), ctx 32768/slot, 6 slot (KV ≈ 6×32k muat di 96 GB). RUNID 104855 gagal karena jatah 3000.
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/P5_TEKS_FAIL-$RUNID" $REG; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
# --- disk data (pola d1_prep) ---
if mountpoint -q /data || { [ -d /data ] && touch /data/.tulis_ok 2>/dev/null; }; then DEV=""; echo "/data sudah termuat — lewati mount"; else
  ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done; fi
[ -n "$DEV" ] || [ -f /data/.tulis_ok ] || fail no-data-disk
[ -z "$DEV" ] || blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; [ -f /data/.tulis_ok ] || mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p /data/out /data/llama
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk /data ${AVAIL}G<25G"
say "disk $DEV di /data, sisa ${AVAIL}G; NP=$NP LIMIT_A=$LIMIT_A MAXTOK=$MAXTOK"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors --exclude "keluaran_*/*"; sleep 120; done ) &
SYNC=$!
# --- deps + GPU ---
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y cmake build-essential git curl python3 >/dev/null 2>&1 || fail apt
command -v nvcc >/dev/null || export PATH=/usr/local/cuda/bin:$PATH
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail no-gpu
# --- build llama.cpp b10793 CUDA (resume: binari di /data/llama/bin) ---
CACHE="$S3/pabrik/llama_b10793_cuda_bin.tgz"   # cache binari agar shard baru tak build ulang (±10 mnt)
if [ ! -x /data/llama/bin/llama-server ]; then
  if aws s3 ls "$CACHE" $REG >/dev/null 2>&1; then
    say "ambil cache binari llama.cpp dari B2"; aws s3 cp "$CACHE" /tmp/llama_bin.tgz $REG --only-show-errors && mkdir -p /data/llama && tar xzf /tmp/llama_bin.tgz -C /data/llama || fail cache-bin
  else
    say "build llama.cpp b10793 CUDA"
    rm -rf /data/llama/src; git clone -q --branch b10793 --depth 1 https://github.com/ggml-org/llama.cpp /data/llama/src || fail git-clone
    cmake -S /data/llama/src -B /data/llama/src/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release >/data/out/cmake.log 2>&1 || fail cmake
    cmake --build /data/llama/src/build -t llama-server llama-cli -j"$(nproc)" >/data/out/build.log 2>&1 || fail build
    mkdir -p /data/llama/bin && cp /data/llama/src/build/bin/llama-server /data/llama/src/build/bin/llama-cli /data/llama/bin/ && cp /data/llama/src/build/bin/*.so* /data/llama/bin/ 2>/dev/null
    rm -rf /data/llama/src
  fi
fi
[ -x /data/llama/bin/llama-server ] || fail bin-tak-ada
aws s3 ls "$CACHE" $REG >/dev/null 2>&1 || { tar czf /tmp/llama_bin.tgz -C /data/llama bin && aws s3 cp /tmp/llama_bin.tgz "$CACHE" $REG --only-show-errors && say "cache binari diunggah"; }
export LD_LIBRARY_PATH=/data/llama/bin
# --- GGUF ---
[ -s /data/gemma4.gguf ] || { say "unduh GGUF"; curl -sL -m 3600 -o /data/gemma4.gguf "https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/resolve/main/google_gemma-4-26B-A4B-it-Q4_K_M.gguf" || fail unduh-gguf; }
[ "$(stat -c %s /data/gemma4.gguf)" -gt 12000000000 ] || fail gguf-kecil
head -c 4 /data/gemma4.gguf | grep -q GGUF || fail gguf-magic
say "GGUF sha256 $(sha256sum /data/gemma4.gguf | cut -c1-16) ukuran $(stat -c %s /data/gemma4.gguf)"
# --- server ---
/data/llama/bin/llama-server -m /data/gemma4.gguf -ngl 99 -c $((NP*CTX)) -np "$NP" -fa on --host 127.0.0.1 --port 8080 --reasoning-format deepseek > /data/out/server.log 2>&1 &
SRV=$!
for i in $(seq 1 90); do curl -s -m 3 http://127.0.0.1:8080/health | grep -q '"ok"' && break; sleep 5; done
curl -s -m 3 http://127.0.0.1:8080/health | grep -q '"ok"' || { tail -20 /data/out/server.log; fail server-tak-siap; }
say "server siap (pid $SRV)"
# --- SMOKE: 3 prompt paralel → wajib ≥2 keluaran dgn ≥3 baris bernomor ---
rm -rf /data/out/smoke   # SMOKE selalu segar (RUNID 112338 gagal: smoke lama dari run yatim 111047 → klien 'tak ada kerja' → rc 2)
if [ "${RESET_A:-0}" = 1 ] && [ ! -f /data/out/.reset_a_done ]; then   # SEKALI-JALAN (insiden 13:29: eviksi+relaunch membawa RESET_A=1 lagi → 380 prompt terhapus)
  say "RESET_A: buang keluaran_a lama (versi berjatah)"; rm -rf /data/out/keluaran_a /data/out/kandidat_run5a.jsonl; touch /data/out/.reset_a_done
fi
say SMOKE; python3 /root/job/p5_klien.py --prompts /root/job/pabrik5/prompts_run5a.jsonl --keluar /data/out/smoke --limit 3 --paralel 3 --max-tokens "$MAXTOK" || fail smoke-rc
NS=0; for f in /data/out/smoke/r5f*.txt; do [ "$(grep -cE '^\s*[0-9]+[.)] ' "$f")" -ge 3 ] && NS=$((NS+1)); done
[ "$NS" -ge 2 ] || { head -c 600 /data/out/smoke/*.txt; fail "smoke-bernomor $NS/3"; }
say "SMOKE lolos $NS/3; cuplikan: $(head -c 300 "$(ls /data/out/smoke/r5f*.txt | head -1)" | tr '\n' ' ')"
# --- TAHAP A (resume: skip-done per prompt) ---
say "TAHAP A shard $SHARD/$NSHARD"; python3 /root/job/p5_klien.py --prompts /root/job/pabrik5/prompts_run5a.jsonl --keluar /data/out/keluaran_a --paralel "$NP" --max-tokens "$MAXTOK" --shard "$SHARD" --nshard "$NSHARD" ${LIMIT_A:+--limit $LIMIT_A} || fail klien-a
python3 /root/job/pabrik5/saring.py --keluaran /data/out/keluaran_a --prompts /root/job/pabrik5/prompts_run5a.jsonl --dev /root/job/manifest/dev.jsonl --hasil /data/out/kandidat_run5a.jsonl --lama /root/job/pabrik5/kandidat_lama.jsonl > /data/out/laporan_a.txt 2>&1 || fail saring-a
say "saring A: $(head -2 /data/out/laporan_a.txt | tr '\n' ' ')"
# --- TAHAP B: jawakan sumber id/bumbu/campur tahap A ---
python3 /root/job/pabrik5/seed_prompts_run3.py --kandidat /data/out/kandidat_run5a.jsonl --keluar /data/out/prompts_run5b.jsonl --prefix "r5j${SHARD}x" --seed0 $((20260908 + SHARD*10000)) || fail seed-b
say "TAHAP B: $(wc -l < /data/out/prompts_run5b.jsonl) prompt jawakan"
python3 /root/job/p5_klien.py --prompts /data/out/prompts_run5b.jsonl --keluar /data/out/keluaran_b --paralel "$NP" --max-tokens "$MAXTOK" || fail klien-b
python3 /root/job/pabrik5/saring.py --keluaran /data/out/keluaran_b --prompts /data/out/prompts_run5b.jsonl --dev /root/job/manifest/dev.jsonl --hasil /data/out/kandidat_run5b.jsonl --lama /data/out/kandidat_run5a.jsonl > /data/out/laporan_b.txt 2>&1 || fail saring-b
say "saring B: $(head -2 /data/out/laporan_b.txt | tr '\n' ' ')"
cat /data/out/kandidat_run5a.jsonl /data/out/kandidat_run5b.jsonl > /data/out/kandidat_run5.jsonl
N=$(grep -c . /data/out/kandidat_run5.jsonl)
python3 /root/job/pabrik5/mutu.py --kandidat /data/out/kandidat_run5.jsonl --dev /root/job/manifest/dev.jsonl --id50k /root/job/pabrik5/id_50k.txt --json /data/out/mutu_run5.json > /data/out/mutu_run5.txt 2>&1 || fail mutu
say "MUTU: $(python3 -c "import json; d=json.load(open('/data/out/mutu_run5.json')); print(d['vonis_generik'], d['kandidat'])")"
[ "$N" -ge $((1500 / NSHARD)) ] || fail "final-count n=$N (shard $SHARD/$NSHARD)"
kill $SRV 2>/dev/null
tar -cf /data/out/keluaran_run5.tar -C /data/out keluaran_a keluaran_b smoke
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors --exclude "keluaran_*/*" --exclude "smoke/*" || fail s3-sync
echo "n=$N shard=$SHARD/$NSHARD runid=$RUNID $(tr -d '\n' < /data/out/mutu_run5.json | cut -c1-500) $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/P5_TEKS_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
