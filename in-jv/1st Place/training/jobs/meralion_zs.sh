#!/bin/bash
# MERALION-ZS (17 Sep 2026) — ukur MERaLiON-2 3B & 10B ZERO-SHOT di dev 372: calon anggota ROVER dari keluarga LAIN yang KUAT.
# Latar: Whisper-FT di ROVER GUGUR karena rapuh (lemah 0,2860); butuh anggota keluarga-lain setara Qwen. SEA-SpeechBench (arXiv 2609.09672)
#   Indonesia zero-shot: MERaLiON-2-10B 0,09 · 3B 0,11 (Jawa tak diuji). Lisensi MERaLiON Public License v3: izin sublicense/sell, tanpa NC.
# DOKCEK: (a) kartu model HF MERaLiON-2-3B — contoh resmi AutoModelForSpeechSeq2Seq + AutoProcessor trust_remote_code, prompt template,
#   "Please transcribe this speech.", 16 kHz, maks 30 dtk → skrip memakai itu persis; (b) HF API: TIDAK gated, 3 berkas kode kustom;
#   (c) uv.lock runtime juri: transformers 4.57.6 (kartu minta 4.50.1) → venv dipasang PERSIS 4.57.6 = gerbang kompat;
#   (d) eval_fp8.sh — blok konversi dev ke wav 16k + penanda .dev16k_ok + gerbang modul wave (disalin apa adanya, terbukti 1605ef);
#   (e) tanpa vLLM → gerbang cc vLLM-MoE tidak relevan; kartu apa pun ≥24 GB sah utk uji WER (laju BUKAN patokan juri).
# ATURAN KEPUTUSAN (ditulis sebelum hasil, per model; WER normalisasi v13): ≤0,22 LANJUT-ROVER · 0,22–0,28 KANDIDAT-FT · >0,28 TUTUP.
# Env: RUNID. Marker MERALION_ZS_DONE/FAIL-<RUNID> (DONE bawa n= + wer & vonis kedua model). Resume: model yang hasil.json-nya ada dilewati.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=meralion_zs; S3=$LIT_STORE/lomba/v2; S3L=$LIT_STORE/lomba
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/MERALION_ZS_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; exit 1; }
source $JOB/lib_job.sh
mkdir -p $OUT $LIT_DATA/wav $LIT_DATA/hf
lit_s3 ls "$MARK/MERALION_ZS_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; lj_deps_dasar
lj_disk_gate 60 "model 10B ±21 GB + 3B ±7 GB + venv + wav dev"
nvidia-smi -L >> $LOG 2>&1 || fail tanpa-gpu
# --- data dev (wav 372 + rujukan) ---
# Penanda, BUKAN jumlah berkas: percobaan sebelumnya meninggalkan 372 wav MENTAH di volume, sehingga syarat
# "jumlah < 372" tak terpenuhi dan konversi dilewati diam-diam — gerbang 16k lalu menolaknya (insiden 1350ef).
# Ada ≠ utuh: yang menentukan adalah penanda bahwa konversi BENAR-BENAR selesai, dan direktori dibersihkan dulu.
if [ ! -f $LIT_DATA/wav/.dev16k_ok ]; then
  rm -rf "${LIT_DATA:?}"/wav/dev
  say "unduh devset"; lit_s3 cp $S3L/devset.tar.gz $LIT_DATA/devset.tar.gz $REG --only-show-errors || fail unduh-devset
  mkdir -p $LIT_DATA/raw/devset && tar xzf $LIT_DATA/devset.tar.gz -C $LIT_DATA/raw/devset || fail ekstrak-devset
  # Jangan tebak struktur arsip: CARI direktori clips-nya. (16 Sep: kutebak satu tingkat meleset → fail salin-wav.)
  SRCW=$(find $LIT_DATA/raw/devset -maxdepth 4 -type d -name clips | head -1)
  [ -n "$SRCW" ] || fail "devset-tanpa-dir-clips (isi: $(find $LIT_DATA/raw/devset -maxdepth 3 -type d | head -5 | tr '\n' ' '))"
  say "sumber wav: $SRCW ($(ls "$SRCW" | wc -l) berkas)"
  # KONVERSI, bukan salin: uji_omni_vllm.py menuntut $LIT_DATA/wav/dev/<id>.wav pada 16 kHz (assert sr==16000), sedangkan
  # klip devset masih format aslinya → soundfile gagal membaca (insiden 1335ef). d1_prep melakukan konversi ini di
  # jalurnya sendiri; di sini dikerjakan langsung supaya job tidak bergantung pada volume bekas job lain.
  mkdir -p $LIT_DATA/wav/dev
  for FW in "$SRCW"/*; do
    BW=$(basename "$FW"); IDW="${BW%.*}"
    [ -f "$LIT_DATA/wav/dev/$IDW.wav" ] || ffmpeg -nostdin -loglevel error -y -i "$FW" -ar 16000 -ac 1 -c:a pcm_s16le "$LIT_DATA/wav/dev/$IDW.wav" || fail "konversi-$BW"
  done
  say "konversi 16k selesai: $(ls $LIT_DATA/wav/dev | wc -l) wav"
  touch $LIT_DATA/wav/.dev16k_ok
  rm -f $LIT_DATA/devset.tar.gz
fi
[ "$(ls $LIT_DATA/wav/dev | wc -l)" -ge 372 ] || fail "wav-dev-kurang ($(ls $LIT_DATA/wav/dev | wc -l))"
# gerbang isi, bukan sekadar jumlah: berkas DIBUKA dan laju cuplikannya diperiksa (ada ≠ utuh).
# Pakai modul `wave` (stdlib) — versi sebelumnya memakai soundfile yang BELUM terpasang di titik ini, sehingga
# ImportError menyamar sebagai "wav bukan 16k" (insiden 1555ef). Gerbang yang salah lapor lebih buruk dari tanpa gerbang.
python3 -c "
import wave, glob
f = sorted(glob.glob('$LIT_DATA/wav/dev/*.wav'))[0]
with wave.open(f) as w:
    sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
assert sr == 16000, f'{f} sr={sr} (harus 16000)'
assert ch == 1, f'{f} channel={ch} (harus mono)'
print(f'GERBANG wav OK: sr={sr} mono dur={n/sr:.1f}s')" >> $LOG 2>&1 || fail wav-bukan-16k
lit_s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev-jsonl
# --- venv: transformers PERSIS versi juri (gerbang kompat kode kustom) ---
cek_venv(){ $LIT_DATA/venv_mer/bin/python -c "import torch, transformers, librosa, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6'" 2>/dev/null; }
if ! cek_venv; then
  rm -rf "${LIT_DATA:?}"/venv_mer; lit_venv $LIT_DATA/venv_mer || fail venv
  lj_pip $LIT_DATA/venv_mer "torch" "transformers==4.57.6" "accelerate" "librosa" "soundfile" "safetensors" "huggingface_hub"
  cek_venv || fail deps-versi
fi
$LIT_DATA/venv_mer/bin/python -m pip freeze > $OUT/freeze.txt
export HF_HOME=$LIT_DATA/hf HF_HUB_ENABLE_HF_TRANSFER=0
# --- SMOKE 3 klip (3B) lalu FULL per model ---
say SMOKE
$LIT_DATA/venv_mer/bin/python $JOB/kemas/meralion_zeroshot.py --model MERaLiON/MERaLiON-2-3B --dev $OUT/dev_all.jsonl --wav $LIT_DATA/wav/dev --out $OUT/smoke --limit 3 >> $LOG 2>&1 || fail smoke-rc
grep -q "GERBANG-KOMPAT OK" $LOG || fail kompat-transformers-4.57.6
python3 -c "import json; h=json.load(open('$OUT/smoke/hasil.json')); assert h['n']==3 and h['kosong']<3, h; print('smoke OK', h)" >> $LOG 2>&1 || fail smoke-hasil
for M in MERaLiON-2-3B MERaLiON-2-10B; do
  if [ -f $OUT/$M/hasil.json ]; then say "resume: $M sudah"; continue; fi
  say "FULL $M"
  $LIT_DATA/venv_mer/bin/python $JOB/kemas/meralion_zeroshot.py --model MERaLiON/$M --dev $OUT/dev_all.jsonl --wav $LIT_DATA/wav/dev --out $OUT/$M >> $LOG 2>&1 || fail "full-$M-rc"
  grep -h HASIL $LOG | tail -1
done
R3=$(python3 -c "import json; h=json.load(open('$OUT/MERaLiON-2-3B/hasil.json')); print(f\"3B wer={h['wer_v13norm']} vonis={h['vonis']} dps={h['dtk_per_potongan']}\")")
R10=$(python3 -c "import json; h=json.load(open('$OUT/MERaLiON-2-10B/hasil.json')); print(f\"10B wer={h['wer_v13norm']} vonis={h['vonis']} dps={h['dtk_per_potongan']}\")")
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=372 $R3 | $R10 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt
lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/MERALION_ZS_DONE-$RUNID" $REG || fail s3-marker
say "DONE $R3 | $R10"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
