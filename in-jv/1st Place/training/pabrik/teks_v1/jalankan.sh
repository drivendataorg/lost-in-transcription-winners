#!/bin/bash
# jalankan.sh — sisi-instance pabrik teks v1. Input: $LIT_DATA/pabrik/prompts.jsonl. Keluaran: $LIT_DATA/pabrik/keluaran/pNNN.txt
# Reproduksi terkunci: llama.cpp b10793 (binari rilis resmi) · GGUF Q4_K_M sha256 diverifikasi · --seed per-prompt dari prompts.jsonl.
set -u
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../../jobs/lit_env.sh"   # LIT_DATA/LIT_STORE checks, lit_need
lit_need curl python3
P=$LIT_DATA/pabrik   # was a folder in the home of root
mkdir -p $P; cd $P || exit 1
SHA_HARAP=1a7cea899376bbe1c6ae2f670caac1536f6f99c55c62d316d7af63f488cdee7e
gagal(){ echo "GAGAL: $1" | tee $P/FAIL; exit 1; }
[ -x l/llama-cli ] || { curl -sL -m 300 -o l.tgz https://github.com/ggml-org/llama.cpp/releases/download/b10793/llama-b10793-bin-ubuntu-x64.tar.gz && mkdir -p l && tar xzf l.tgz -C l --strip-components=1; } || gagal unduh-llamacpp
[ -s m.gguf ] || curl -sL -m 1800 -o m.gguf "https://huggingface.co/QuantFactory/gemma2-9b-cpt-sahabatai-v1-instruct-GGUF/resolve/main/gemma2-9b-cpt-sahabatai-v1-instruct.Q4_K_M.gguf" || gagal unduh-gguf
SHA=$(sha256sum m.gguf | cut -d' ' -f1); [ "$SHA" = "$SHA_HARAP" ] || gagal "sha-gguf-beda:$SHA"
export LD_LIBRARY_PATH=$P/l/lib:$P/l
mkdir -p keluaran
N=$(wc -l < prompts.jsonl)
i=0
while IFS= read -r baris; do
  i=$((i+1))
  pid=$(echo "$baris" | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")
  [ -s "keluaran/$pid.txt" ] && continue   # resume
  seed=$(echo "$baris" | python3 -c "import json,sys; print(json.load(sys.stdin)['seed'])")
  echo "$baris" | python3 -c "import json,sys; sys.stdout.write(json.load(sys.stdin)['prompt'])" > $P/p.txt
  ./l/llama-cli -m m.gguf -f $P/p.txt -st --seed "$seed" --temp 0.9 --top-p 0.95 -n 900 \
    --threads "$(nproc)" --no-display-prompt > "keluaran/$pid.txt" 2>/dev/null || echo "(gagal-gen $pid)" >> keluaran/CATAT_GAGAL
  [ $((i % 8)) -eq 0 ] && echo "DENYUT $i/$N $(date -u +%T)" >> $P/denyut.log
done < prompts.jsonl
echo "SELESAI $(ls keluaran/p*.txt | wc -l)/$N $(date -u +%FT%TZ)" > $P/DONE
