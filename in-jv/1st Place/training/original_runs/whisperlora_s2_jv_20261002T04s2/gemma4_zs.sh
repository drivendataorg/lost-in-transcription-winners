#!/bin/bash
# GEMMA4-ZS (23 Sep 2026, izin user "ok gasss") — ukur google/gemma-4-12B-it (Unified, encoder-free) ZERO-SHOT di dev 372.
# Latar: 56% posisi galat paket TIDAK punya kandidat benar di kolam (diagnostik 22 Sep). Tuas yang sudah diuji hanya mengatur ulang
#   suara antar kandidat yang SUDAH ada. Gemma 4 = keluarga LAIN (encoder-free, data & tokenizer lain) → calon penyumbang kata benar BARU.
# VONIS BUKAN DARI SINI: skrip ini menghasilkan hyp.jsonl; dekorelasi dihitung v2/analisis/103_minoritas.py di CPU Verda.
#   Gerbang yang ditulis SEBELUM hasil (RENCANA-V2.md 23 Sep 17:4x): kata benar UNIK >=300 LANJUT · 100-299 INFO · <100 TUTUP.
# DOKCEK (kartu HF google/gemma-4-12B-it + api/models, dibaca 23 Sep): (a) API resmi AutoProcessor + AutoModelForMultimodalLM,
#   apply_chat_template dgn blok {"type":"audio"}; (b) audio maks 30 dtk → segmentasi v13 <=28 dtk (lib_segmen SAMA) tetap sah;
#   (c) dua prompt ASR resmi di kartu (snippet "in its original language" & bagian 6 "{LANGUAGE}") → keduanya dijalankan penuh;
#   (d) model_type gemma4_unified, config transformers_version 5.10.0.dev0 → venv transformers==5.17.0 (stabil PyPI hari ini);
#   (e) lisensi apache-2.0 gated=False → boleh masuk zip bila lolos; (f) eval_fp8.sh/meralion_zs.sh — blok konversi dev 16k
#   + penanda .dev16k_ok + gerbang modul wave disalin APA ADANYA (terbukti 1605ef).
# K7: flash_attention_2 dari wheel prebuilt, TANPA fallback senyap — worker mati kalau attn aktif bukan flash_attention_2.
# Env: RUNID. Marker GEMMA4_ZS_DONE/FAIL-<RUNID> (DONE membawa n + wer kedua prompt). Resume: per-klip lewat hyp.jsonl.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=gemma4_zs; S3=s3://lomba-arsip-khafid-2026/lomba/v2; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out
MODEL="${MODEL:-google/gemma-4-12B-it}"
# ATTN: FA2 TERUKUR menolak Gemma 4 di RTX PRO 6000 (run 1845g4: "FlashAttention forward only supports head dimension at most 256").
# Aturan user 22 Sep: "sdpa boleh dipakai jika fa2 tdk bisa dan tidak lebih cepat". Pilihan EKSPLISIT, dicetak, masuk hasil.json.
ATTN="${ATTN:-sdpa}"   # IZIN-SDPA-USER 2026-09-23
FA_WHL="${FA_WHL:-https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl}"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/GEMMA4_ZS_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
source /root/job/lib_job.sh
lj_mount
mkdir -p $OUT /data/wav /data/hf
aws s3 ls "$MARK/GEMMA4_ZS_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
say deps; lj_deps_dasar
lj_cc_siap   # varian .CC: GPU harus di-set ready sebelum torch (solusi casmi26 22 Sep); no-op di kartu non-CC
lj_disk_gate 70 "gemma-4-12B bf16 ±24 GB + venv torch/transformers ±12 GB + wav dev ±2 GB"
nvidia-smi -L >> $LOG 2>&1 || fail tanpa-gpu
# --- data dev (wav 372 + rujukan) ---
# Penanda, BUKAN jumlah berkas (insiden 1350ef): yang menentukan adalah penanda bahwa konversi BENAR-BENAR selesai.
if [ ! -f /data/wav/.dev16k_ok ]; then
  rm -rf /data/wav/dev
  say "unduh devset"; aws s3 cp $S3L/devset.tar.gz /data/devset.tar.gz $REG --only-show-errors || fail unduh-devset
  mkdir -p /data/raw/devset && tar xzf /data/devset.tar.gz -C /data/raw/devset || fail ekstrak-devset
  SRCW=$(find /data/raw/devset -maxdepth 4 -type d -name clips | head -1)
  [ -n "$SRCW" ] || fail "devset-tanpa-dir-clips (isi: $(find /data/raw/devset -maxdepth 3 -type d | head -5 | tr '\n' ' '))"
  say "sumber wav: $SRCW ($(ls "$SRCW" | wc -l) berkas)"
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
# gerbang ISI, bukan jumlah: berkas DIBUKA (ada != utuh). Modul `wave` stdlib, bukan soundfile (insiden 1555ef).
python3 -c "
import wave, glob
f = sorted(glob.glob('/data/wav/dev/*.wav'))[0]
with wave.open(f) as w:
    sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
assert sr == 16000, f'{f} sr={sr} (harus 16000)'
assert ch == 1, f'{f} channel={ch} (harus mono)'
print(f'GERBANG wav OK: sr={sr} mono dur={n/sr:.1f}s')" >> $LOG 2>&1 || fail wav-bukan-16k
aws s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev-jsonl
# --- venv: transformers 5.17.0 (gemma4_unified butuh >=5.10) + flash-attn 2 wheel prebuilt ---
cek_venv(){ [ -x /data/venv_g4/bin/python ] || return 1; /data/venv_g4/bin/python -c "import torch, transformers, librosa, soundfile, flash_attn; assert torch.cuda.is_available(), 'cuda tak tersedia'; assert transformers.__version__=='5.17.0', 'transformers '+transformers.__version__; assert (torch.version.cuda or '').startswith('12.8'), 'torch cuda '+str(torch.version.cuda)" >>$LOG 2>&1; }
diag_venv(){   # 23 Sep insiden 1722g4: cek_venv memakai 2>/dev/null -> gerbang tahu gagal tapi MENELAN sebabnya. Tidak lagi.
  say "DIAG venv (sebab gagal, apa adanya):"
  /data/venv_g4/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available())" >>$LOG 2>&1 || true
  /data/venv_g4/bin/python -c "import transformers; print('transformers', transformers.__version__)" >>$LOG 2>&1 || true
  /data/venv_g4/bin/python -c "import flash_attn; print('flash_attn', flash_attn.__version__)" >>$LOG 2>&1 || true
  /data/venv_g4/bin/pip freeze >>$LOG 2>&1 || true
}
if ! cek_venv; then
  rm -rf /data/venv_g4; python3 -m venv /data/venv_g4 || fail venv
  lj_torch_fa2 /data/venv_g4   # torch cu128 (WAJIB cocok ABI dgn wheel flash-attn cu128; PyPI default kini cu130 — insiden 1955g4)
  lj_pip /data/venv_g4 "transformers==5.17.0" "accelerate" "librosa" "soundfile" "safetensors" "huggingface_hub"
  /data/venv_g4/bin/python -c "import flash_attn" 2>/dev/null || { say "pasang flash-attn wheel prebuilt"; /data/venv_g4/bin/pip install -q --no-deps "$FA_WHL" && /data/venv_g4/bin/pip install -q einops || fail pip-flash-attn; }
  cek_venv || { diag_venv; fail venv-cek; }
fi
/data/venv_g4/bin/python -m pip freeze > $OUT/freeze.txt
export HF_HOME=/data/hf HF_HUB_ENABLE_HF_TRANSFER=0
# --- SMOKE 3 klip (prompt asli) lalu FULL per prompt ---
say SMOKE
/data/venv_g4/bin/python /root/job/kemas/gemma4_zeroshot.py --model "$MODEL" --dev $OUT/dev_all.jsonl --wav /data/wav/dev --out $OUT/smoke --prompt asli --attn "$ATTN" --limit 3 >> $LOG 2>&1 || fail smoke-rc
grep -q "GERBANG-K7 OK" $LOG || fail "k7-attn-tak-sesuai ($ATTN)"
python3 -c "import json; h=json.load(open('$OUT/smoke/hasil.json')); assert h['n']==3 and h['kosong']<3, h; print('smoke OK', h)" >> $LOG 2>&1 || fail smoke-hasil
PROMPTS="${PROMPTS:-asli jawa}"   # 23 Sep: daftar prompt dibuat env agar koreksi prompt tak perlu mengubah kode job
for P in $PROMPTS; do
  if [ -f $OUT/$P/hasil.json ]; then say "resume: prompt $P sudah"; continue; fi
  say "FULL prompt=$P"
  /data/venv_g4/bin/python /root/job/kemas/gemma4_zeroshot.py --model "$MODEL" --dev $OUT/dev_all.jsonl --wav /data/wav/dev --out $OUT/$P --prompt $P --attn "$ATTN" >> $LOG 2>&1 || fail "full-$P-rc"
  grep -h HASIL $LOG | tail -1
done
RA=""; for P in $PROMPTS; do RA="$RA | $(python3 -c "import json; h=json.load(open('$OUT/$P/hasil.json')); print(f\"$P wer={h['wer_v13norm']} n={h['n_hyp']} kosong={h['kosong']} dps={h['dtk_per_potongan']}\")")"; done
RJ=""
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$(wc -l < $OUT/$(echo $PROMPTS | cut -d' ' -f1)/hyp.jsonl) $RA $RJ runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
aws s3 cp /tmp/done.txt "$MARK/GEMMA4_ZS_DONE-$RUNID" $REG || fail s3-marker
say "DONE $RA | $RJ"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
