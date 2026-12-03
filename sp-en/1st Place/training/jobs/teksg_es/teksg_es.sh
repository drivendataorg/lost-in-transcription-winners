#!/bin/bash
# TEKSG-ES (24 Sep 2026) — teks Spanglish sintetis berprofil DEVSET dgn MESIN TEKS JV: Gemma 4 26B-A4B (Apache-2.0) di llama-server.
# Perintah user: "pakai llm yg dipakai jv id" (23 Sep) + "iya namun tetap uji, karena berhasil disana belum tentu berhasil disini" (24 Sep).
# HIPOTESIS: adu 1702t3 gagal karena MESIN, bukan tujuan: Qwen3-8B 3/7 (bimodal: 30/45 giliran 70–100 % Spanyol, 10/45 0–10 %;
#   klip campur 44 % vs devset 82 %; titik pindah median 0 vs 2) — dan mode berpikir Qwen3 menyala tanpa sengaja (1 percakapan 0 giliran).
#   Mistral-3.2 & Salamandra gagal dimuat (kelas multimodal / sentencepiece) ⇒ adu itu praktis SATU model. jv memakai Gemma 4 dgn
#   reasoning PENUH (vonis user jv 5 Sep: "biarkan reasoning, jangan pangkas") dan teksnya terbukti di papan jv (sintetis −0,53/−0,60).
#   RAMALAN: model berpikir mengikuti rencana per-giliran jauh lebih setia ⇒ klip campur ≥70 % & titik pindah median ≥1.
# GERBANG PRA-DAFTAR (nilai_teks.py, TAK DIUBAH dari adu 1702t3 — tolok sama): porsi Spanyol 35–55 % · klip campur ≥70 % ·
#   titik pindah median 1–4 · run es 5–14 & en 5–16 · kata/klip median 15–40 · klip berdiakritik ≥50 %.
#   ADU (N_ADU percakapan pertama) harus 7/7 ⇒ baru PRODUKSI; kurang ⇒ berhenti bersih TANPA produksi (DONE ber-vonis).
#   Lolos di sini BELUM berarti berguna: berikutnya QC putar-balik audio + uji latih di dev (gerbang masing-masing).
# DOKCEK — SALINAN jalur jv (lomba-transkripsi/v2/jobs/p5_teks.sh, run-5/6 terbukti): llama.cpp dipatok TAG b10793, build CUDA
#   (cmake -DGGML_CUDA=ON, target llama-server), cache binari per sidik CPU; GGUF bartowski/google_gemma-4-26B-A4B-it-GGUF Q4_K_M
#   (gerbang >12e9 bita + magic GGUF, sha dicatat); llama-server -np slot paralel, -fa on, --reasoning-format deepseek (content =
#   jawaban akhir; reasoning_content terpisah); klien p5_klien.py SALINAN UTUH (max_tokens -1, cadangan mentah bila 500).
#   Cache binari jv DIBACA saja (arsip jv tak diubah); cache kita diunggah ke prefix es.
#   NOL data lomba dikirim ke mana pun: prompt = instruksi + angka profil + entitas tulisan sendiri; model berjalan LOKAL.
# 24 Sep 00:30 — DIUBAH jadi ADU MULTI-MODEL (user: "jv rujukan, namun kita tetap uji mana llm yg paling cocok di spanyol english"):
#   Gemma 4 (rujukan jv) · Qwen3.5-35B-A3B · Qwen3.5-27B · Mistral-Small-3.2-24B · ALIA-40b-instruct-2606 (BSC, Spanyol) · gpt-oss-20b;
#   semua Apache-2.0, satu mesin & satu penilai. Pemenang = ukuran lolos terbanyak, seri → jarak profil ke devset terkecil.
# Env: RUNID (wajib), MODELS (tag|repo|berkas,…), N_CONVO (200), N_ADU (8), NP_ADU (8), GILIRAN (12), NP (12), CTX (16384).
# Marker TEKSG_ES_DONE/FAIL-<RUNID>. RESUME: binari & GGUF di volume, keluaran per prompt skip-done (klien). SMOKE: 3 prompt dulu.
set -u -o pipefail
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; NAME=teksg_es; S3=$LIT_STORE/lomba/es
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME/$RUNID
N_CONVO="${N_CONVO:-200}"; N_ADU="${N_ADU:-8}"; GILIRAN="${GILIRAN:-12}"; NP="${NP:-12}"; CTX="${CTX:-16384}"
# 24 Sep: PROMPT_VERSI=2 = prompt SPONTAN bertarget devset (otopsi_sintesis). Gerbang v2 = 7/7 profil DAN nilai_spontan LAYAK (adu & korpus penuh).
PROMPT_VERSI="${PROMPT_VERSI:-1}"; BOBOT_MEKSIKO="${BOBOT_MEKSIKO:-0}"   # v2.2: dialek devset = Meksiko (24 Sep)
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/TEKSG_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
lit_s3 ls "$MARK/TEKSG_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
mkdir -p $OUT $LIT_DATA/llama; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "keluaran/*" --exclude "adu_*/*" --exclude "smoke_*/*" --exclude "*.gguf"; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) n_convo=$N_CONVO n_adu=$N_ADU giliran=$GILIRAN np=$NP ctx=$CTX"
AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); PERLU=25; [ "$AV" -ge $PERLU ] || fail=disk fail "disk $LIT_DATA ${AV}G<${PERLU}G"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
lit_need cmake gcc g++ make git curl python3   # release: checks only, installs nothing
command -v nvcc >/dev/null || export PATH=/usr/local/cuda/bin:$PATH
# --- llama.cpp b10793 CUDA (salinan jv; cache per sidik CPU) ---
CPUKEY=$( (grep -m1 'model name' /proc/cpuinfo; grep -m1 flags /proc/cpuinfo) | md5sum | cut -c1-8)
CACHE="$S3/v2/pabrik/llama_b10793_cuda_bin_cpu${CPUKEY}.tgz"; CACHE_JV="$LIT_STORE/lomba/v2/pabrik/llama_b10793_cuda_bin_cpu${CPUKEY}.tgz"
uji_bin(){ timeout 30 $LIT_DATA/llama/bin/llama-server --version >/dev/null 2>&1; local rc=$?; [ $rc -lt 124 ]; }
build_llama(){
  say "build llama.cpp b10793 CUDA (cpu $CPUKEY)"; rm -rf "${LIT_DATA:?}"/llama
  git clone -q --branch b10793 --depth 1 https://github.com/ggml-org/llama.cpp $LIT_DATA/llama/src || fail git-clone
  cmake -S $LIT_DATA/llama/src -B $LIT_DATA/llama/src/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release > $OUT/cmake.log 2>&1 || { tail -20 $OUT/cmake.log; fail cmake; }
  cmake --build $LIT_DATA/llama/src/build -t llama-server -j"$(nproc)" > $OUT/build.log 2>&1 || { tail -20 $OUT/build.log; fail build; }
  mkdir -p $LIT_DATA/llama/bin && cp $LIT_DATA/llama/src/build/bin/llama-server $LIT_DATA/llama/bin/ && cp $LIT_DATA/llama/src/build/bin/*.so* $LIT_DATA/llama/bin/ 2>/dev/null
  rm -rf "${LIT_DATA:?}"/llama/src
}
export LD_LIBRARY_PATH=$LIT_DATA/llama/bin
if [ -x $LIT_DATA/llama/bin/llama-server ] && uji_bin; then say "binari llama.cpp di volume lolos uji"
else
  C=""; lit_s3 ls "$CACHE" $REG >/dev/null 2>&1 && C=$CACHE; [ -z "$C" ] && lit_s3 ls "$CACHE_JV" $REG >/dev/null 2>&1 && C=$CACHE_JV
  if [ -n "$C" ]; then
    say "ambil cache binari (cpu $CPUKEY) dari $C"; rm -rf "${LIT_DATA:?}"/llama; lit_s3 cp "$C" $LIT_DATA/tmp/llama_bin.tgz $REG --only-show-errors && mkdir -p $LIT_DATA/llama && tar xzf $LIT_DATA/tmp/llama_bin.tgz -C $LIT_DATA/llama || fail cache-bin
    uji_bin || { say "cache binari GAGAL uji di CPU ini → build ulang"; build_llama; }
  else build_llama; fi
fi
[ -x $LIT_DATA/llama/bin/llama-server ] || fail bin-tak-ada
uji_bin || fail "binari-tak-jalan-di-cpu-$CPUKEY"
lit_s3 ls "$CACHE" $REG >/dev/null 2>&1 || { tar czf $LIT_DATA/tmp/llama_bin.tgz -C $LIT_DATA/llama bin && lit_s3 cp $LIT_DATA/tmp/llama_bin.tgz "$CACHE" $REG --only-show-errors && say "cache binari (cpu $CPUKEY) diunggah ke prefix es"; }
# --- ADU MULTI-MODEL (user 24 Sep: "jv rujukan, namun kita tetap uji mana llm yg paling cocok di spanyol english") ---
# SATU mesin utk semua (llama-server GGUF, reasoning penuh, prompt/benih/penilai SAMA) — adu 1702t3 cacat karena tiap model
# butuh kelas/tokenizer transformers berbeda (2 dari 3 gagal muat). Semua kandidat Apache-2.0 (dicek HF API 24 Sep).
MODELS="${MODELS:-gemma4|bartowski/google_gemma-4-26B-A4B-it-GGUF|google_gemma-4-26B-A4B-it-Q4_K_M.gguf,qwen35moe|unsloth/Qwen3.5-35B-A3B-GGUF|Qwen3.5-35B-A3B-Q4_K_M.gguf,qwen35d|unsloth/Qwen3.5-27B-GGUF|Qwen3.5-27B-Q4_K_M.gguf,mistral32|bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF|mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf,alia40|mradermacher/ALIA-40b-instruct-2606-GGUF|ALIA-40b-instruct-2606.Q4_K_M.gguf,gptoss20|ggml-org/gpt-oss-20b-GGUF|gpt-oss-20b-MXFP4.gguf}"
NP_ADU="${NP_ADU:-8}"
mkdir -p $LIT_DATA/gguf
# ruang: mesin lama (HF transformers Qwen3-8B/Mistral/Salamandra + venv) digantikan jalur ini; GGUF Gemma dari 1721tg dipindah, tak diunduh ulang
# release: the original also deleted the volume folders models/ and venv_llm/ here (old engine on its own volume); not done in the shared $LIT_DATA
[ -s $LIT_DATA/gemma4.gguf ] && mv $LIT_DATA/gemma4.gguf $LIT_DATA/gguf/gemma4.gguf
say "disk bebas $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G setelah bersih-bersih"
SRV=""
mulai_server(){   # $1 gguf, $2 np → 0 bila sehat
  $LIT_DATA/llama/bin/llama-server -m "$1" -ngl 99 -c $(($2*CTX)) -np "$2" -fa on --host 127.0.0.1 --port 8080 --reasoning-format deepseek > $OUT/server_$(basename "$1" .gguf).log 2>&1 &
  SRV=$!
  for i in $(seq 1 120); do curl -s -m 3 http://127.0.0.1:8080/health | grep -q '"ok"' && return 0; kill -0 $SRV 2>/dev/null || return 1; sleep 5; done; return 1
}
henti_server(){ [ -n "$SRV" ] && { kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; }; SRV=""; sleep 3; }
unduh_gguf(){   # $1 repo, $2 berkas, $3 tujuan → gerbang ukuran = Content-Length HF + magic GGUF
  local url="https://huggingface.co/$1/resolve/main/$2" uk
  uk=$(curl -sIL -m 60 "$url" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
  [ -n "$uk" ] && [ "$uk" -gt 4000000000 ] || { say "  ukuran HF tak terbaca/kecil ($uk)"; return 1; }
  [ -s "$3" ] && [ "$(stat -c %s "$3")" = "$uk" ] && return 0
  # 24 Sep (1733ad): satu aliran curl dari HF hanya ±8 MB/dtk (disk turun 2,5 GB/5 mnt) → 5 model ±3,5 jam > batas job. Pola lj_unduh_paralel
  #   (lib_job.sh, B2) dipakai utk URL HTTP: 8 aliran Range paralel, bagian 1 GiB diulang sendiri, gabung + gerbang ukuran = Content-Length HF.
  local P=1073741824 N=$(( (uk + 1073741823) / 1073741824 )) D="$3.bagian"; mkdir -p "$D"
  seq 0 $((N-1)) | xargs -P 8 -I{} bash -c '
    i={}; a=$(( i * '"$P"' )); b=$(( a + '"$P"' - 1 )); [ $b -ge '"$uk"' ] && b=$(( '"$uk"' - 1 )); h=$(( b - a + 1 )); f="'"$D"'/p$i"
    for t in 1 2 3 4 5; do
      [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$h" ] && exit 0
      curl -sSL --connect-timeout 30 -m 1800 -r "$a-$b" -o "$f" "'"$url"'" || true
      [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$h" ] && exit 0
      rm -f "$f"; sleep $(( t * 5 ))
    done; exit 1' || { say "  unduh paralel gagal (bagian)"; rm -rf "${D:?}"; return 1; }
  : > "$3"; for i in $(seq 0 $((N-1))); do cat "$D/p$i" >> "$3" && rm -f "$D/p$i"; done; rmdir "$D" 2>/dev/null
  [ "$(stat -c %s "$3")" = "$uk" ] && head -c 4 "$3" | grep -q GGUF
}
cd $JOB
python3 prompt_teks.py --n $N_CONVO --giliran $GILIRAN --out $OUT/prompts.jsonl --versi $PROMPT_VERSI --bobot_meksiko $BOBOT_MEKSIKO | tee -a $LOG || fail prompt
[ "$(grep -c . $OUT/prompts.jsonl)" = "$N_CONVO" ] || fail prompt-baris
IDS=$(python3 -c "print(','.join(f'c{i:04d}' for i in range($N_ADU)))")
# DENYUT latar (24 Sep, insiden 1733ad: pengawas MATI-BISU membunuh job SEHAT — model berpikir diam >30 mnt krn klien baru mencetak tiap 10 prompt)
( while sleep 300; do say "DENYUT-ADU keluaran $(ls $OUT/adu_*/c*.txt $OUT/keluaran/c*.txt 2>/dev/null | wc -l) berkas · disk $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G · jenis galat klien: $(cat $OUT/adu_*/CATAT_GAGAL $OUT/keluaran/CATAT_GAGAL 2>/dev/null | cut -d' ' -f2 | cut -c1-24 | sort | uniq -c | sort -rn | head -3 | tr -s ' ' | tr '\n' ';')"; done ) & HB=$!   # 24 Sep: galat v2.1 ±42 % → jenis galat (tanpa teks) di denyut
BEST=""; BEST_NOK=-1; BEST_J=999; : > $OUT/adu_ringkas.tsv
for SPEC in $(echo "$MODELS" | tr ',' ' '); do
  TAG=${SPEC%%|*}; R2=${SPEC#*|}; REPO=${R2%%|*}; FILE=${R2#*|}; G=$LIT_DATA/gguf/$TAG.gguf
  say "KANDIDAT $TAG ($REPO/$FILE)"; t0=$(date +%s)
  unduh_gguf "$REPO" "$FILE" "$G" || { say "  LEWATI $TAG (unduh/gerbang GGUF gagal)"; rm -f "$G"; echo -e "$TAG\tunduh-gagal" >> $OUT/adu_ringkas.tsv; continue; }
  say "  GGUF $TAG sha256 $(sha256sum $G | cut -c1-16) ukuran $(stat -c %s $G)"
  mulai_server "$G" $NP_ADU || { tail -5 $OUT/server_$TAG.log | tee -a $LOG; say "  LEWATI $TAG (server gagal)"; henti_server; rm -f "$G"; echo -e "$TAG\tserver-gagal" >> $OUT/adu_ringkas.tsv; continue; }
  # SMOKE per model: 2 prompt → ≥1 berkas dgn ≥3 giliran (format bisa berbeda antar model)
  rm -rf "${OUT:?}"/smoke_$TAG
  python3 p5_klien.py --prompts $OUT/prompts.jsonl --keluar $OUT/smoke_$TAG --limit 2 --paralel 2 --max-tokens -1 >> $LOG 2>&1
  # 24 Sep (1733ad: qwen35moe gugur smoke padahal ok=2): gerbang smoke kini memakai PENGURAI YANG SAMA dgn penilaian (urai_teks.py) — dulu regex
  #   lebih sempit (tanpa 'Speaker A:') ⇒ format sah bisa gugur di smoke saja. Satu aturan utk satu hal.
  NS=$( { python3 urai_teks.py $OUT/smoke_$TAG $OUT/smoke_$TAG.jsonl 2>/dev/null || true; } | grep -oE "giliran [0-9]+" | head -1 | grep -oE "[0-9]+" ); NS=${NS:-0}
  say "  smoke $TAG: ${NS:-0} giliran terurai dari 2 prompt"
  [ "${NS:-0}" -ge 3 ] || { say "  LEWATI $TAG (smoke ${NS:-0} giliran terurai)"; henti_server; rm -f "$G"; echo -e "$TAG\tsmoke-gagal" >> $OUT/adu_ringkas.tsv; continue; }
  python3 p5_klien.py --prompts $OUT/prompts.jsonl --keluar $OUT/adu_$TAG --limit $N_ADU --paralel $NP_ADU --max-tokens -1 >> $LOG 2>&1 || say "  klien $TAG rc≠0 (dinilai dgn yang ada)"
  henti_server
  python3 urai_teks.py $OUT/adu_$TAG $OUT/adu_$TAG.jsonl --ids $IDS | tee -a $LOG || { say "  LEWATI $TAG (urai 0 giliran)"; rm -f "$G"; echo -e "$TAG\turai-gagal" >> $OUT/adu_ringkas.tsv; continue; }
  NA=$(grep -c . $OUT/adu_$TAG.jsonl)
  python3 nilai_teks.py $OUT/adu_$TAG.jsonl > $OUT/adu_$TAG.txt 2>&1 || { say "  LEWATI $TAG (nilai gagal)"; rm -f "$G"; continue; }
  tail -10 $OUT/adu_$TAG.txt >> $LOG
  read NOK J <<< "$(python3 skor_adu.py $OUT/adu_$TAG.txt | cut -d' ' -f1,2)"
  MNT=$(( ($(date +%s) - t0) / 60 ))
  [ "$NA" -ge 40 ] || { say "  $TAG giliran $NA < 40 ⇒ tak layak menang (format rapuh)"; NOK=0; }
  if [ "$PROMPT_VERSI" = 2 ]; then python3 nilai_spontan.py $OUT/adu_$TAG.jsonl > $OUT/adu_spontan_$TAG.txt 2>&1; RS=$?; tail -11 $OUT/adu_spontan_$TAG.txt | tee -a $LOG
    [ "$RS" = 0 ] || { say "  $TAG spontanitas TIDAK LAYAK ⇒ dihitung 0/7"; NOK=0; }; fi
  say "  $TAG: $NOK/7 ukuran · jarak $J · giliran $NA · $MNT mnt"
  echo -e "$TAG\t$NOK\t$J\t$NA\t$MNT" >> $OUT/adu_ringkas.tsv
  if [ "$NOK" -gt "$BEST_NOK" ] || { [ "$NOK" = "$BEST_NOK" ] && python3 -c "import sys; sys.exit(0 if $J < $BEST_J else 1)"; }; then
    [ -n "$BEST" ] && rm -f $LIT_DATA/gguf/$BEST.gguf; BEST=$TAG; BEST_NOK=$NOK; BEST_J=$J
  else rm -f "$G"; fi
done
say "RINGKAS ADU:"; cat $OUT/adu_ringkas.tsv | tee -a $LOG
[ -n "$BEST" ] || fail adu-tak-ada-kandidat
say "PEMENANG ADU: $BEST ($BEST_NOK/7 · jarak $BEST_J)"; echo "menang=$BEST skor=$BEST_NOK/7 jarak=$BEST_J" > $OUT/adu_vonis.txt
if [ "$BEST_NOK" -lt 7 ]; then
  kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
  echo "DONE n=0 VONIS ADU TIDAK LAYAK (terbaik $BEST $BEST_NOK/7) — tanpa produksi runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt
  lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/TEKSG_ES_DONE-$RUNID" $REG || fail s3-marker
  say "ADU TIDAK LAYAK ($BEST_NOK/7) — produksi dilewati"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
fi
mulai_server $LIT_DATA/gguf/$BEST.gguf $NP || { tail -10 $OUT/server_$BEST.log; fail server-produksi; }
mkdir -p $OUT/keluaran; cp $OUT/adu_$BEST/c*.txt $OUT/keluaran/ 2>/dev/null   # N_ADU percakapan pemenang dipakai ulang (resume klien)
# --- PRODUKSI (klien resume: N_ADU pertama dilewati) ---
say "PRODUKSI $N_CONVO percakapan × $GILIRAN giliran"
python3 p5_klien.py --prompts $OUT/prompts.jsonl --keluar $OUT/keluaran --paralel $NP --max-tokens -1 >> $LOG 2>&1 || fail klien-produksi
henti_server
python3 urai_teks.py $OUT/keluaran $OUT/teks_syn.jsonl | tee -a $LOG || fail urai
NG=$(grep -c . $OUT/teks_syn.jsonl); [ "$NG" -ge $((N_CONVO * GILIRAN / 2)) ] || fail "giliran-kurang n=$NG"
python3 nilai_teks.py $OUT/teks_syn.jsonl > $OUT/nilai.txt 2>&1 || fail nilai
if [ "$PROMPT_VERSI" = 2 ]; then python3 nilai_spontan.py $OUT/teks_syn.jsonl > $OUT/nilai_spontan.txt 2>&1 || echo "TIDAK LAYAK (spontanitas)" >> $OUT/nilai.txt; cat $OUT/nilai_spontan.txt >> $LOG; fi
cat $OUT/nilai.txt >> $LOG
if grep -q "TIDAK LAYAK" $OUT/nilai.txt; then say "CATATAN: korpus penuh TIDAK LAYAK — tidak diunggah sbg bahan suara"
else lit_s3 cp $OUT/teks_syn.jsonl "$S3/teks_syn_${BEST}_v${PROMPT_VERSI}_$RUNID.jsonl" $REG --only-show-errors || fail s3-teks; fi   # 24 Sep: nama jujur (dulu selalu "gemma")
tar -cf $OUT/keluaran.tar -C $OUT $(cd $OUT && ls -d keluaran adu_* smoke_* 2>/dev/null | grep -v "\." )
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "keluaran/*" --exclude "smoke_*/*" --exclude "adu_*/*" || fail s3-out
echo "DONE n=$NG menang=$BEST $(grep VONIS $OUT/nilai.txt | cut -c1-200) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/TEKSG_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NG"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
