#!/bin/bash
# P5 — PABRIK TEKS run-5 (naik dosis ≥10×) di GPU dgn volume $LIT_DATA persisten. Marker: P5_TEKS_DONE/FAIL-<RUNID>.
# Env: NP (slot paralel llama-server, default 8), LIMIT_A (uji: batasi prompt tahap A), MAXTOK (default 3000; Gemma 4 = model berpikir).
# DOKCEK (5 Sep 2026): llama.cpp dipatok TAG b10793 (run-4 memakai clone tanpa tag → tidak reproduksibel; kini --branch b10793),
#  build CUDA: cmake -DGGML_CUDA=ON, target llama-server + llama-cli. llama-server: -np N slot paralel (continuous batching),
#  -c = konteks total (dibagi per slot → 4096/slot), -fa on, endpoint OpenAI-compatible /v1/chat/completions (seed/temperature/top_p per
#  permintaan), --reasoning-format deepseek memisahkan isi berpikir ke reasoning_content sehingga content = jawaban akhir saja.
#  GGUF: bartowski/google_gemma-4-26B-A4B-it-GGUF Q4_K_M (~16 GB; gerbang ukuran >12e9 + magic GGUF; sha256 dicatat di log utk dipatok).
#  Tahap A (prompt segar, pabrik5/prompts_run5a.jsonl) → saring → tahap B jawakan (seed_prompts_run3.py --prefix r5j) → saring → mutu.py.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=p5_teks; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; PROMPTS_A="${PROMPTS_A:-prompts_run5a.jsonl}"; TAHAP_B="${TAHAP_B:-1}"; NAMA_RUN="${NAMA_RUN:-run5}"; MIN_N="${MIN_N:-1500}"; NP="${NP:-12}"; LIMIT_A="${LIMIT_A:-0}"; MAXTOK="${MAXTOK:--1}"; SHARD="${SHARD:-0}"; NSHARD="${NSHARD:-1}"; CTX="${CTX:-16384}"   # 12 slot × 16k ctx (KV ≈ sama dgn 6×32k); shard = pecah prompt ke beberapa GPU   # user 5 Sep: "llm biarkan reasoning, jangan pangkas kualitas, jangan batasi" → max_tokens -1 (tak terbatas), ctx 32768/slot, 6 slot (KV ≈ 6×32k muat di 96 GB). RUNID 104855 gagal karena jatah 3000.
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/P5_TEKS_FAIL-$RUNID" $REG; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
# --- disk data ---
mkdir -p $LIT_DATA/out $LIT_DATA/llama
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<25G"
say "disk $LIT_DATA, sisa ${AVAIL}G; NP=$NP LIMIT_A=$LIMIT_A MAXTOK=$MAXTOK"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors --exclude "keluaran_*/*"; sleep 120; done ) &
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop and llama-server when the job ends
# --- deps + GPU ---
say deps; lit_need cmake gcc g++ make git curl python3   # system packages are checked, not installed
command -v nvcc >/dev/null || export PATH=/usr/local/cuda/bin:$PATH
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail no-gpu
# --- build llama.cpp b10793 CUDA (resume: binari di $LIT_DATA/llama/bin) ---
# 7 Sep 23:10: cache binari dari B2 crash "Illegal instruction" di CPU mesin lain (A100 FIN-01) → cache DIKUNCI per sidik CPU (model name + flags)
# dan binari diuji (--version) sebelum dipakai; gagal uji → build ulang di mesin ini. Tanpa fallback senyap: alasan dicetak.
CPUKEY=$( (grep -m1 'model name' /proc/cpuinfo; grep -m1 flags /proc/cpuinfo) | md5sum | cut -c1-8)
CACHE="$S3/pabrik/llama_b10793_cuda_bin_cpu${CPUKEY}.tgz"   # cache per jenis CPU
uji_bin(){ timeout 30 $LIT_DATA/llama/bin/llama-server --version >/dev/null 2>&1; local rc=$?; [ $rc -lt 124 ]; }   # 132 = SIGILL, 124 = timeout → tidak lolos
build_llama(){
  say "build llama.cpp b10793 CUDA (cpu $CPUKEY)"; rm -rf "${LIT_DATA:?}"/llama
  git clone -q --branch b10793 --depth 1 https://github.com/ggml-org/llama.cpp $LIT_DATA/llama/src || fail git-clone
  cmake -S $LIT_DATA/llama/src -B $LIT_DATA/llama/src/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release >$LIT_DATA/out/cmake.log 2>&1 || fail cmake
  cmake --build $LIT_DATA/llama/src/build -t llama-server llama-cli -j"$(nproc)" >$LIT_DATA/out/build.log 2>&1 || fail build
  mkdir -p $LIT_DATA/llama/bin && cp $LIT_DATA/llama/src/build/bin/llama-server $LIT_DATA/llama/src/build/bin/llama-cli $LIT_DATA/llama/bin/ && cp $LIT_DATA/llama/src/build/bin/*.so* $LIT_DATA/llama/bin/ 2>/dev/null
  rm -rf "${LIT_DATA:?}"/llama/src
}
export LD_LIBRARY_PATH=$LIT_DATA/llama/bin
if [ -x $LIT_DATA/llama/bin/llama-server ] && uji_bin; then say "binari llama.cpp di volume lolos uji"
else
  if lit_s3 ls "$CACHE" $REG >/dev/null 2>&1; then
    say "ambil cache binari llama.cpp (cpu $CPUKEY) dari B2"; rm -rf "${LIT_DATA:?}"/llama; lit_s3 cp "$CACHE" $LIT_DATA/tmp/llama_bin.tgz $REG --only-show-errors && mkdir -p $LIT_DATA/llama && tar xzf $LIT_DATA/tmp/llama_bin.tgz -C $LIT_DATA/llama || fail cache-bin
    uji_bin || { say "cache binari GAGAL uji di CPU ini → build ulang"; build_llama; }
  else build_llama; fi
fi
[ -x $LIT_DATA/llama/bin/llama-server ] || fail bin-tak-ada
uji_bin || fail "binari-tak-jalan-di-cpu-$CPUKEY"
lit_s3 ls "$CACHE" $REG >/dev/null 2>&1 || { tar czf $LIT_DATA/tmp/llama_bin.tgz -C $LIT_DATA/llama bin && lit_s3 cp $LIT_DATA/tmp/llama_bin.tgz "$CACHE" $REG --only-show-errors && say "cache binari (cpu $CPUKEY) diunggah"; }
# --- GGUF ---
[ -s $LIT_DATA/gemma4.gguf ] || { say "unduh GGUF"; curl -sL -m 3600 -o $LIT_DATA/gemma4.gguf "https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/resolve/main/google_gemma-4-26B-A4B-it-Q4_K_M.gguf" || fail unduh-gguf; }
[ "$(stat -c %s $LIT_DATA/gemma4.gguf)" -gt 12000000000 ] || fail gguf-kecil
head -c 4 $LIT_DATA/gemma4.gguf | grep -q GGUF || fail gguf-magic
say "GGUF sha256 $(sha256sum $LIT_DATA/gemma4.gguf | cut -c1-16) ukuran $(stat -c %s $LIT_DATA/gemma4.gguf)"
# --- server ---
$LIT_DATA/llama/bin/llama-server -m $LIT_DATA/gemma4.gguf -ngl 99 -c $((NP*CTX)) -np "$NP" -fa on --host 127.0.0.1 --port 8080 --reasoning-format deepseek > $LIT_DATA/out/server.log 2>&1 &
SRV=$!
for i in $(seq 1 90); do curl -s -m 3 http://127.0.0.1:8080/health | grep -q '"ok"' && break; sleep 5; done
curl -s -m 3 http://127.0.0.1:8080/health | grep -q '"ok"' || { tail -20 $LIT_DATA/out/server.log; fail server-tak-siap; }
say "server siap (pid $SRV)"
# --- SMOKE: 3 prompt paralel → wajib ≥2 keluaran dgn ≥3 baris bernomor ---
rm -rf "${LIT_DATA:?}"/out/smoke   # SMOKE selalu segar (RUNID 112338 gagal: smoke lama dari run yatim 111047 → klien 'tak ada kerja' → rc 2)
if [ "${RESET_A:-0}" = 1 ] && [ ! -f $LIT_DATA/out/.reset_a_done ]; then   # SEKALI-JALAN (insiden 13:29: eviksi+relaunch membawa RESET_A=1 lagi → 380 prompt terhapus)
  say "RESET_A: buang keluaran_a lama (versi berjatah)"; rm -rf "${LIT_DATA:?}"/out/keluaran_a "${LIT_DATA:?}"/out/kandidat_run5a.jsonl; touch $LIT_DATA/out/.reset_a_done
fi
say SMOKE; python3 $JOB/p5_klien.py --prompts $JOB/pabrik5/$PROMPTS_A --keluar $LIT_DATA/out/smoke --limit 3 --paralel 3 --max-tokens "$MAXTOK" || fail smoke-rc
NS=0; for f in $LIT_DATA/out/smoke/*.txt; do [ "$(grep -cE '^\s*[0-9]+[.)] ' "$f")" -ge 3 ] && NS=$((NS+1)); done
[ "$NS" -ge 2 ] || { head -c 600 $LIT_DATA/out/smoke/*.txt; fail "smoke-bernomor $NS/3"; }
say "SMOKE lolos $NS/3; cuplikan: $(head -c 300 "$(ls $LIT_DATA/out/smoke/*.txt | head -1)" | tr '\n' ' ')"
# --- TAHAP A (resume: skip-done per prompt) ---
say "TAHAP A shard $SHARD/$NSHARD"; python3 $JOB/p5_klien.py --prompts $JOB/pabrik5/$PROMPTS_A --keluar $LIT_DATA/out/keluaran_a --paralel "$NP" --max-tokens "$MAXTOK" --shard "$SHARD" --nshard "$NSHARD" ${LIMIT_A:+--limit $LIMIT_A} || fail klien-a
python3 $JOB/pabrik5/saring.py --keluaran $LIT_DATA/out/keluaran_a --prompts $JOB/pabrik5/$PROMPTS_A --dev $JOB/manifest/dev.jsonl --hasil $LIT_DATA/out/kandidat_run5a.jsonl --lama $JOB/pabrik5/kandidat_lama.jsonl > $LIT_DATA/out/laporan_a.txt 2>&1 || fail saring-a
say "saring A: $(head -2 $LIT_DATA/out/laporan_a.txt | tr '\n' ' ')"
# --- TAHAP B: jawakan sumber id/bumbu/campur tahap A (7 Sep run-6: TAHAP_B=0 → dilewati; kandidat = tahap A saja) ---
if [ "$TAHAP_B" = 1 ]; then
python3 $JOB/pabrik5/seed_prompts_run3.py --kandidat $LIT_DATA/out/kandidat_run5a.jsonl --keluar $LIT_DATA/out/prompts_run5b.jsonl --prefix "r5j${SHARD}x" --seed0 $((20260908 + SHARD*10000)) || fail seed-b
say "TAHAP B: $(wc -l < $LIT_DATA/out/prompts_run5b.jsonl) prompt jawakan"
python3 $JOB/p5_klien.py --prompts $LIT_DATA/out/prompts_run5b.jsonl --keluar $LIT_DATA/out/keluaran_b --paralel "$NP" --max-tokens "$MAXTOK" || fail klien-b
python3 $JOB/pabrik5/saring.py --keluaran $LIT_DATA/out/keluaran_b --prompts $LIT_DATA/out/prompts_run5b.jsonl --dev $JOB/manifest/dev.jsonl --hasil $LIT_DATA/out/kandidat_run5b.jsonl --lama $LIT_DATA/out/kandidat_run5a.jsonl > $LIT_DATA/out/laporan_b.txt 2>&1 || fail saring-b
say "saring B: $(head -2 $LIT_DATA/out/laporan_b.txt | tr '\n' ' ')"
cat $LIT_DATA/out/kandidat_run5a.jsonl $LIT_DATA/out/kandidat_run5b.jsonl > $LIT_DATA/out/kandidat_run5.jsonl
else say "TAHAP B dilewati (TAHAP_B=0)"; cp $LIT_DATA/out/kandidat_run5a.jsonl $LIT_DATA/out/kandidat_run5.jsonl; fi
N=$(grep -c . $LIT_DATA/out/kandidat_run5.jsonl)
python3 $JOB/pabrik5/mutu.py --kandidat $LIT_DATA/out/kandidat_run5.jsonl --dev $JOB/manifest/dev.jsonl --id50k $JOB/pabrik5/id_50k.txt --json $LIT_DATA/out/mutu_run5.json > $LIT_DATA/out/mutu_run5.txt 2>&1 || fail mutu
say "MUTU: $(python3 -c "import json; d=json.load(open('$LIT_DATA/out/mutu_run5.json')); print(d['vonis_generik'], d['kandidat'])")"
[ "$N" -ge $((MIN_N / NSHARD)) ] || fail "final-count n=$N (shard $SHARD/$NSHARD)"
kill $SRV 2>/dev/null
cp $LIT_DATA/out/kandidat_run5.jsonl $LIT_DATA/out/kandidat_${NAMA_RUN}.jsonl; tar -cf $LIT_DATA/out/keluaran_${NAMA_RUN}.tar -C $LIT_DATA/out keluaran_a smoke $( [ -d $LIT_DATA/out/keluaran_b ] && echo keluaran_b )
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors --exclude "keluaran_*/*" --exclude "smoke/*" || fail s3-sync
echo "n=$N shard=$SHARD/$NSHARD runid=$RUNID $(tr -d '\n' < $LIT_DATA/out/mutu_run5.json | cut -c1-500) $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/P5_TEKS_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
