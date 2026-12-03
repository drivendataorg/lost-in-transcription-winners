#!/bin/bash
# SFT-OMNI-TF5 — LoRA Qwen3-Omni-30B-A3B (thinker) lewat transformers 5.8.1 + implementasi expert grouped_mm, 1×H200, data ASLI jv-id, eval dev 372.
# Salinan sft_omni.sh (teruji 13 Sep, HF 4.57 eager 14,9 dtk/step) dgn perubahan MINIMAL: venv_tf5 (venv_omni + transformers 5.8.1), --experts grouped_mm,
#   BS 8 / GA 2, LoRA r=64, target boleh mencakup audio_tower, marker SFT_OMNI5_*. Bukti tuas (run 1840nm, container NeMo, kelas HF 5.8.1):
#   grouped_mm fwd+bwd batch 8 = 0,87 dtk vs eager 6,9 dtk (8×); zero-shot 4 klip dev benar (loss 0,26–0,88). Kelas kustom NeMo dicoret (rusak di 1 GPU).
# Sasaran user 13 Sep: paket submisi proyeksi papan ≤0,21 (dev ≤ ±0,145); juara 1 wajib. HIPOTESIS (sebelum terbang): zero-shot jvid 0,2182; 1.7B tunggal
#   0,2029. LoRA r=64 atensi teks+audio, 2 epoch ±24,5 rb klip asli, lr 1e-4 → dev jvid (k3k4): ≤0,1900 KUAT · 0,1900–0,2029 SEDANG (buka tuas: epoch/rank/
#   audio MLP/data) · >0,2029 = Omni kalah dari 1.7B tunggal → RESEP SALAH/KURANG (aturan user: cari cacatnya). Laju harapan ≈1,3 dtk/step (8 klip) →
#   24,5 rb klip ≈ 70 mnt/epoch; 2 epoch + smoke + eval ≈ 3 jam ≈ $6 (H200 spot).
# Env: RUNID (wajib), EPOCHS (2), LR (1e-4), BS (8), GA (2), LORA_R (64), LORA_TARGET (regex; default teks+audio atensi), MAX_ROWS (0), BS_EVAL (4),
#   EXPERTS (grouped_mm), SUMBER_LATIH (jember__slr35__slr41__cv_jv__cv_id). Volume lit-v2-omni30h (FIN-03): model, wav, manifest d8, venv_omni.
# Marker SFT_OMNI5_DONE/FAIL-<RUNID>. Resume: checkpoint waktu 5 mnt (.complete, buka-isi) + eval per klip (uji_omni30.py).
# DOKCEK (13 Sep): transformers integrations/moe.py (ExpertsInterface eager|batched_mm|grouped_mm; grouped_mm SM≥80, torch≥2.9, backward didukung;
#   kwarg experts_implementation diterima from_pretrained 5.8.1 — dibuktikan run 1840nm); docs HF qwen3_omni_moe (processor audio=, thinker.generate);
#   peft LoraConfig target_modules regex. torch 2.11 + torchvision 0.26 dari venv_omni (memori torchvision-multimodal-deps).
set -u
RUNID="${RUNID:?RUNID wajib}"; EPOCHS="${EPOCHS:-2}"; LR="${LR:-1e-4}"; BS="${BS:-4}"; GA="${GA:-4}"; AUG="${AUG:-0}"; AUG_ARGS=""; [ "$AUG" = 1 ] && AUG_ARGS="--aug 1"
LORA_EXPERTS="${LORA_EXPERTS:-0}"; [ "$LORA_EXPERTS" = 1 ] && AUG_ARGS="$AUG_ARGS --lora_experts 1 --lora_r_experts ${LORA_R_EXP:-8}"   # 22 Sep: LoRA experts (default 0 = lama)
LORA_R="${LORA_R:-64}"; MAX_ROWS="${MAX_ROWS:-0}"; BS_EVAL="${BS_EVAL:-4}"
# 13 Sep 19:15 (1910s5): LoRA teks+audio lr 1e-4 → loss NaN di step ~65. Pagar NaN dipasang di 70_sft_omni.py. Target default KEMBALI ke atensi teks saja
#   (resep yang terbukti stabil 880 step di HF 4.57); audio tower = kenop berikutnya (LORA_TARGET env) setelah angka WER pertama ada.
# 13 Sep 20:35 (user): flash-attention 2 dari WHEEL PREBUILT (jangan build): mjun0812/flash-attention-prebuild-wheels v0.9.4 (24 Mar 2026) →
#   flash_attn-2.8.3+cu128torch2.11-cp312 utk venv_tf5 (torch 2.11.0+cu128, py3.12); utk runtime juri (torch 2.11.0+cu130) ada +cu130torch2.11-cp312
#   (zip memakai vLLM = atensi sendiri, jadi wheel juri hanya bila jalur HF dipakai). Repo resmi Qwen3-Omni memakai attn_implementation=flash_attention_2.
ATTN="${ATTN:-flash_attention_2}"; FA_WHL="${FA_WHL:-https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl}"
# AUG (20 Sep): AUG=1 → --aug 1 (speed 0,3 · derau 0,4 · gain 0,5 · SpecAugment 0,5) di 70_sft_omni.py; default 0 = perilaku 13–19 Sep persis.
# SEED (17 Sep, soup Omni): diteruskan ke 70_sft_omni.py --seed (urutan data + inisialisasi LoRA). Default 20260913 = benih run-2 (2245s5),
#   jadi perilaku lama TIDAK berubah. Perakitan manifest tetap berbenih tetap (random.seed(0)) → data identik antar-benih; hanya pelatih yang beda.
SEED="${SEED:-20260913}"
EXPERTS="${EXPERTS:-grouped_mm}"; LORA_TARGET="${LORA_TARGET:-^(?!.*audio_tower)(?!.*visual).*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$}"
SUMBER_LATIH="${SUMBER_LATIH:-jember__slr35__slr41__cv_jv__cv_id}"; SUMBER_LATIH="${SUMBER_LATIH//__/ }"
NAME=sft_omni_tf5; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out/sft_omni_tf5_$RUNID; M=/data/models/omni30; TR=/data/train/omni_tf5_$RUNID
# 26 Sep (full-FT): BASE_S3 (opsional) = model dasar Omni utuh dari B2 (mis. fullft_wrap/<RUNID>/model_ft) menggantikan unduhan HF MID.
#   KOSONG = perilaku lama PERSIS (M=/data/models/omni30 dari HF). Diisi → M=/data/models/omni30_base_<md5 8> (terpisah dari model asli).
BASE_S3="${BASE_S3:-}"; [ -n "$BASE_S3" ] && M=/data/models/omni30_base_$(printf %s "$BASE_S3" | md5sum | cut -c1-8)
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/SFT_OMNI5_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""
for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV (volume baru tanpa filesystem; 9 Sep k1 FAIL mount di lit-v2-k1v7)"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }   # 24 Sep (insiden 03s2): volume BARU tak berformat → dulu gagal; pola k1_kemas 9 Sep yang terbukti
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT /data/out $TR; AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk /data ${AVAIL}G<25G"
say "volume $DEV di /data, sisa ${AVAIL}G"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
# --- deps: venv_tf5 = salinan venv_omni (torch 2.11/torchvision 0.26 cu128, peft, datasets) + transformers 5.8.1 (versi container NeMo yang terbukti) ---
nvidia-smi conf-compute -srs 1 >/dev/null 2>&1 || true   # 24 Sep: GPU .CC wajib di-set ready SEBELUM CUDA (insiden 0150qv Error 802); no-op di non-CC
say deps; export DEBIAN_FRONTEND=noninteractive; nvidia-smi -L || fail deps-gpu
# 14 Sep (v11, volume baru): venv_omni + model omni30 dibangun di sini bila belum ada (blok salinan uji_omni30.sh, teruji 13 Sep)
apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y ffmpeg python3-venv python3-dev >/dev/null 2>&1 || fail apt
cek_omni(){ /data/venv_omni/bin/python -c "import torch, torchvision, transformers, soundfile, numpy; from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor; from transformers import AutoVideoProcessor; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6'"; }
if ! cek_omni; then
  say "venv_omni belum sah → pasang"; rm -rf /data/venv_omni; python3 -m venv /data/venv_omni && /data/venv_omni/bin/pip install -q --upgrade pip && \
  /data/venv_omni/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128 && \
  /data/venv_omni/bin/pip install -q "transformers==4.57.6" "accelerate" "soundfile" "librosa" "numpy" "huggingface_hub" "peft" "datasets" || fail pip-omni
  cek_omni || fail deps-omni
fi
[ -x /data/venv_omni/bin/python ] || fail venv-omni-tidak-ada
cek_tf5(){ /data/venv_tf5/bin/python -c "import torch, torchvision, transformers, peft, datasets, soundfile, safetensors; from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor; from transformers.integrations.moe import ExpertsInterface; assert torch.cuda.is_available(); assert transformers.__version__ == '5.8.1', transformers.__version__; print('deps ok torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, torch.cuda.get_device_name(0))"; }
if ! cek_tf5; then
  say "venv_tf5 belum sah → salin venv_omni + transformers 5.8.1"; rm -rf /data/venv_tf5; cp -a /data/venv_omni /data/venv_tf5 || fail venv-salin
  /data/venv_tf5/bin/python -m pip install -q "transformers==5.8.1" "peft==0.21.0" "datasets==5.0.1" "accelerate==1.15.0" "safetensors==0.8.0" || fail pip-tf5   # 24 Sep: dikunci = freeze s2 inti B 1420s2 (celah reproduksi REPRODUKSI-V13 §8)
  cek_tf5 || fail deps-cek
fi
export PATH=/data/venv_tf5/bin:$PATH; export HF_HOME=/data/hf
if [ "$ATTN" = flash_attention_2 ]; then
  python -m pip install -q einops || fail pip-einops   # 2050s5: wheel sudah ada dari run sebelumnya → cabang pasang dilewati → einops tak terpasang; pasang selalu
  python -c "import flash_attn; print('flash_attn', flash_attn.__version__)" 2>/dev/null || { say "pasang flash-attn wheel prebuilt"; python -m pip install -q --no-deps "$FA_WHL" && python -m pip install -q einops || fail pip-flash-attn; }   # 2045s5: wheel --no-deps → einops (dependensi flash_attn) hilang
  python -c "import torch, flash_attn, einops; from flash_attn import flash_attn_func; from flash_attn.bert_padding import pad_input, unpad_input; q=torch.randn(1,8,4,64,device='cuda',dtype=torch.bfloat16); o=flash_attn_func(q,q,q); assert o.shape==q.shape; print('flash_attn OK', flash_attn.__version__, torch.__version__)" || fail flash-attn-cek
fi
python -m pip freeze > $OUT/freeze-sft-omni-tf5.txt   # bukan `pip` (shebang skrip pip di venv salinan masih menunjuk venv_omni)
python -c "import sys; assert sys.prefix == '/data/venv_tf5', sys.prefix; print('python =', sys.executable)" || fail venv-prefix
MID="${MID:-Qwen/Qwen3-Omni-30B-A3B-Instruct}"
if [ ! -f $M/.complete ]; then   # 14 Sep (v11): unduh model bila volume baru (blok uji_omni30.sh)
  AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AV" -ge 90 ] || fail=disk fail "disk /data ${AV}G<90G utk model 30B"
  say "unduh $MID → $M"; mkdir -p $M
  if [ -n "$BASE_S3" ]; then say "BASE_S3: $BASE_S3 → $M"; aws s3 sync "$BASE_S3" $M $REG --only-show-errors || fail unduh-base-s3
    NB=$(aws s3 ls "$BASE_S3/" --recursive $REG | grep -c "\.safetensors$"); NL=$(ls $M/*.safetensors 2>/dev/null | wc -l); [ "$NL" -ge 10 ] && [ "$NL" = "$NB" ] || fail "base-s3-tak-lengkap $NL/$NB"
  else
    python - <<PY || fail unduh-model
from huggingface_hub import snapshot_download
p = snapshot_download("$MID", local_dir="$M", max_workers=16); print('unduh selesai', p)
PY
  fi
  [ -f $M/config.json ] || fail model-config; touch $M/.complete
fi
[ -f $M/.complete ] || fail model-omni30-belum-ada
# --- EXTRA (13 Sep 19:25): sumber latih tambahan dari S3 raw (format t0_varian0.sh: <EX>_wav.tar berisi wav_<EX>/ + <EX>_train.jsonl skema d1),
#   mis. EXTRA=podcast (10.445 klip, 16,3 jam; TERBUKTI −0,53 poin pada 1.7B, 2 benih). Blok disalin dari t0_varian0.sh (teruji), tanpa IDS/diakritik.
EXTRA="${EXTRA:-}"; EXTRA="${EXTRA//__/ }"
# 14 Sep 23:40 INSIDEN (run-3 2240s5 gagal 2×, diag_wav 2350dw): di volume omni11 SEMUA 10.445 wav podcast berukuran 0 bita (mtime = stempel tar) padahal tar di B2
#   utuh (header RIFF + ukuran diverifikasi range-get) dan tar -xf tidak melapor galat; .podcast.ok tetap ditulis → ada ≠ utuh. Sebab ekstraksi kosong: TIDAK-TAHU.
#   Perbaikan: .ok hanya ditulis setelah VERIFIKASI (nol berkas 0-bita, ≥1.000 berkas, sf.info 3 sampel); tak utuh → unduh+ekstrak ulang 1×, lalu FAIL nyaring.
for EX in $EXTRA; do
  for coba in 1 2; do
    if [ ! -f /data/raw/.${EX}.ok ]; then
      mkdir -p /data/raw /data/wav
      aws s3 cp "$S3/raw/${EX}_wav.tar" /data/raw/${EX}_wav.tar $REG --only-show-errors || fail "extra-s3-$EX"
      say "EXTRA $EX: tar $(stat -c %s /data/raw/${EX}_wav.tar) bita"
      rm -rf /data/raw/x_$EX /data/wav/$EX; mkdir -p /data/raw/x_$EX
      tar -xf /data/raw/${EX}_wav.tar -C /data/raw/x_$EX || fail "extra-untar-$EX"
      mv /data/raw/x_$EX/wav_$EX /data/wav/$EX || fail "extra-mv-$EX"
      rm -rf /data/raw/${EX}_wav.tar /data/raw/x_$EX
    fi
    NF=$(ls /data/wav/$EX | wc -l); NZ=$(find /data/wav/$EX -maxdepth 1 -name '*.wav' -size 0 | wc -l)
    if [ "$NZ" -eq 0 ] && [ "$NF" -ge 1000 ] && python -c "
import soundfile as sf, glob, random; fs=sorted(glob.glob('/data/wav/$EX/*.wav')); random.seed(0)
for p in random.sample(fs, 3): i=sf.info(p); assert i.samplerate==16000 and i.frames>0, p
print('EXTRA $EX utuh: sampel 3 OK')"; then touch /data/raw/.${EX}.ok; break; fi
    say "EXTRA $EX TIDAK UTUH: $NZ dari $NF berkas 0 bita / sampel gagal (percobaan $coba)"; rm -f /data/raw/.${EX}.ok
    [ "$coba" -eq 2 ] && fail "extra-kosong-$EX"
  done
  aws s3 cp "$S3/raw/${EX}_train.jsonl" /data/manifest/${EX}_train.jsonl $REG --only-show-errors || fail "extra-jsonl-$EX"
  say "EXTRA $EX: $(grep -c . /data/manifest/${EX}_train.jsonl) baris, wav $(ls /data/wav/$EX | wc -l)"
done
# --- manifest latih: train_full d1_prep → buang dev → pilih sumber → BATASI cv_id (daftar v5, sama dgn t0) ---
TRAINF="${TRAINF:-}"   # 14 Sep (v11 s2): manifest latih langsung (mis. /data/manifest/dev_all.jsonl) → lewati perakitan manifest
if [[ "$TRAINF" == s3://* ]]; then aws s3 cp "$TRAINF" /data/manifest/trainf_$RUNID.jsonl $REG --only-show-errors || fail trainf-s3; TRAINF=/data/manifest/trainf_$RUNID.jsonl; fi   # 18 Sep: manifest lipatan dari B2
if [ -n "$TRAINF" ]; then [ -f "$TRAINF" ] || fail "TRAINF $TRAINF tidak ada"; cp "$TRAINF" /data/manifest/omni_latih.jsonl; say "TRAINF=$TRAINF ($(grep -c . /data/manifest/omni_latih.jsonl) baris)"; else
[ -f /data/manifest/train_full.jsonl ] || fail "manifest train_full belum ada (jalankan d1_prep di volume ini)"
aws s3 cp $S3/raw/cv_id_v5_ids.txt /data/manifest/batasi_ids.txt $REG --only-show-errors || fail batasi-unduh
python - "$SUMBER_LATIH" "$EXTRA" <<'PY' || fail manifest-latih
import json, sys, os
sumber = set(sys.argv[1].split()); ids = {l.strip() for l in open('/data/manifest/batasi_ids.txt') if l.strip()}
rows = [json.loads(l) for l in open('/data/manifest/train_full.jsonl', encoding='utf-8') if l.strip()]
# 13 Sep 20:25 AUDIT podcast (permintaan user): stempel waktu TSV MDC hanya detik bulat (durasi semua kelipatan 1.000 ms; wav 1,00 s berisi teks 36 huruf)
#   → batas potongan meleset ±1 dtk, klip pendek tak cocok dgn teksnya (45 klip >30 huruf/dtk, 34 klip <2 huruf/dtk, 760 klip 1 dtk = 7,3 %).
#   Saringan kewajaran utk SEMUA EXTRA: durasi ≥ EXTRA_MIN_MS dan EXTRA_RATE_LO ≤ huruf/dtk ≤ EXTRA_RATE_HI → podcast sisa 9.486/10.445 (90,8 %), 15,9 jam, jv 169.
min_ms = int(os.environ.get('EXTRA_MIN_MS', '2000')); lo = float(os.environ.get('EXTRA_RATE_LO', '3')); hi = float(os.environ.get('EXTRA_RATE_HI', '22'))
for ex in sys.argv[2].split():   # EXTRA: baris skema d1 (audio/ref/duration/sumber) — sumber = nama EXTRA, ikut disaring oleh SUMBER_LATIH
    tambah = [json.loads(l) for l in open(f'/data/manifest/{ex}_train.jsonl', encoding='utf-8') if l.strip()]; assert len(tambah) >= int(os.environ.get('EXTRA_MIN_BARIS', '1000')), (ex, len(tambah))   # 19 Sep: env (cvsp_jv ±221 baris)
    n0 = len(tambah); tambah = [r for r in tambah if r.get('duration', 0) >= min_ms and lo <= len((r.get('ref') or '').strip()) / (r['duration'] / 1000) <= hi]
    assert len(tambah) >= 0.5 * n0, ('saringan EXTRA membuang >50 %', ex, n0, len(tambah))
    print(f'EXTRA {ex}: {n0} → {len(tambah)} baris setelah saringan durasi≥{min_ms} ms & {lo}–{hi} huruf/dtk', flush=True)
    for r in tambah: r['sumber'] = ex
    rows += tambah; sumber.add(ex)
assert not any(r.get('sumber') == 'dev' and 'dev' in sumber for r in rows)
out = []; per = {}
for r in rows:
    s = r.get('sumber');
    if s == 'dev' or s not in sumber: continue
    if s == 'cv_id' and r['id'] not in ids: continue
    assert (r.get('ref') or '').strip(), ('ref kosong', r['id']); assert os.path.exists(r['audio']), r['audio']
    out.append(r); per[s] = per.get(s, 0) + 1
assert len(out) >= 1000, len(out)
open('/data/manifest/omni_latih.jsonl', 'w', encoding='utf-8').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in out)
print('manifest latih omni:', len(out), 'baris', per)
PY
fi
NL=$(grep -c . /data/manifest/omni_latih.jsonl); say "latih $NL baris (MAX_ROWS=$MAX_ROWS)"
# 14 Sep (v11 s2): INIT_ADAPTER = adapter awal (dir lokal atau s3://) → --init_adapter
INIT_ADAPTER="${INIT_ADAPTER:-}"; INIT_ARGS=""
if [ -n "$INIT_ADAPTER" ]; then
  if [[ "$INIT_ADAPTER" == s3://* ]]; then mkdir -p /data/adapter_init; aws s3 sync "$INIT_ADAPTER" /data/adapter_init $REG --only-show-errors || fail init-adapter-s3; INIT_ADAPTER=/data/adapter_init; fi
  [ -f "$INIT_ADAPTER/adapter_model.safetensors" ] || fail init-adapter-tidak-utuh; INIT_ARGS="--init_adapter $INIT_ADAPTER"; say "init adapter: $INIT_ADAPTER"
fi
# 24 Sep 2026 (disiapkan sebelum paket inti B): job ini dulu MENGANDALKAN wav dev peninggalan d1_prep di volume. Di volume BARU
#   gerbang di bawah pasti gagal. Kelas insiden malam 23 Sep (2240n2/0145qv): job mengambil sendiri masukannya. Blok = salinan PERSIS
#   yang terbukti di gemma4_zs.sh / meralion_zs.sh (penanda .dev16k_ok, cari dir clips, ffmpeg 16 kHz mono). Volume lama (≥372 wav) dilewati.
if [ ! -f /data/wav/.dev16k_ok ] && [ "$(ls /data/wav/dev 2>/dev/null | wc -l)" -lt 372 ]; then
  say "wav dev belum ada → siapkan sendiri"; rm -rf /data/wav/dev /data/raw/devset; mkdir -p /data/wav/dev /data/raw/devset
  aws s3 cp s3://lomba-arsip-khafid-2026/lomba/devset.tar.gz /data/devset.tar.gz $REG --only-show-errors || fail unduh-devset
  tar xzf /data/devset.tar.gz -C /data/raw/devset || fail ekstrak-devset
  SRCW=$(find /data/raw/devset -maxdepth 4 -type d -name clips | head -1); [ -n "$SRCW" ] || fail devset-tanpa-dir-clips
  for FW in "$SRCW"/*; do BW=$(basename "$FW"); IDW="${BW%.*}"; ffmpeg -nostdin -loglevel error -y -i "$FW" -ar 16000 -ac 1 -c:a pcm_s16le "/data/wav/dev/$IDW.wav" || fail "konversi-$BW"; done
  [ "$(ls /data/wav/dev | wc -l)" -ge 372 ] || fail "wav-dev-kurang ($(ls /data/wav/dev | wc -l))"; touch /data/wav/.dev16k_ok; rm -f /data/devset.tar.gz
  say "wav dev siap: $(ls /data/wav/dev | wc -l)"
fi
# --- dev (untuk eval): dev_all.jsonl + wav dev (dari probe) ---
aws s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev; [ "$(ls /data/wav/dev 2>/dev/null | wc -l)" -ge 372 ] || fail wav-dev-tidak-ada   # 14 Sep: cek isi (volume d1 tanpa .ok)
# --- 14 Sep 23:25 (run-3 2240s5 FAIL full-latih: soundfile.LibsndfileError tanpa nama berkas, 1 step sesudah SMOKE lulus; ≈$0,55):
#   GERBANG AUDIO UTUH — buka header SEMUA wav manifest sebelum latih (ada ≠ utuh; volume d1 1800d1 belum pernah dipakai latih).
#   Rusak/hilang ≤0,5 % → dibuang EKSPLISIT (daftar di $OUT/audio_rusak.txt + baris log); lebih → FAIL audio-rusak.
say "gerbang audio utuh: $(grep -c . /data/manifest/omni_latih.jsonl) baris"
python - /data/manifest/omni_latih.jsonl $OUT/audio_rusak.txt <<'PYC' || fail audio-rusak
import json, os, sys, collections, soundfile as sf
src, dst = sys.argv[1], sys.argv[2]; rows = [json.loads(l) for l in open(src) if l.strip()]
rusak = []; per = collections.Counter()
for r in rows:
    p = r['audio']
    try:
        if not os.path.exists(p): raise FileNotFoundError(p)
        i = sf.info(p); assert i.samplerate == 16000 and i.frames > 0, f'sr={i.samplerate} frames={i.frames}'
    except Exception as e:
        rusak.append(f'{r.get("sumber","?")}\t{p}\t{type(e).__name__}: {str(e)[:80]}'); per[r.get('sumber','?')] += 1
open(dst, 'w').write('\n'.join(rusak) + ('\n' if rusak else ''))
print(f'audio rusak/hilang: {len(rusak)}/{len(rows)} per sumber {dict(per)}', flush=True)
if len(rusak) > 0.005 * len(rows): print('GERBANG GAGAL: >0,5 % rusak'); sys.exit(1)
if rusak:
    bad = {l.split('\t')[1] for l in rusak}
    with open(src, 'w') as f:
        for r in rows:
            if r['audio'] not in bad: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'DIBUANG EKSPLISIT {len(bad)} baris → manifest {len(rows)-len(bad)} baris', flush=True)
PYC
cp $OUT/audio_rusak.txt /data/out/ 2>/dev/null
# --- SMOKE: 4 langkah latih (8 baris) + eval 2 klip dgn adapter ---
say SMOKE; rm -rf $TR/smoke $OUT/smoke; mkdir -p $OUT/smoke
python /root/job/latih/70_sft_omni.py --model_path $M --train_file /data/manifest/omni_latih.jsonl --output_dir $TR/smoke --max_steps 4 --max_rows 8 --batch_size 1 --grad_acc 1 --save_minutes 0.05 --log_steps 1 --lora_r "$LORA_R" --lora_alpha "$((LORA_R*2))" --lora_target "$LORA_TARGET" --experts "$EXPERTS" --attn "$ATTN" $AUG_ARGS $INIT_ARGS >> $LOG 2>&1 || fail smoke-latih
[ -f $TR/smoke/final/.complete ] && [ -f $TR/smoke/final/adapter_config.json ] || fail smoke-adapter
python /root/job/uji_omni30.py --model $M --adapter $TR/smoke/final --dev $OUT/dev_all.jsonl --out $OUT/smoke --limit 2 --varian jvid --bs 2 --experts "$EXPERTS" --attn "$ATTN" >> $LOG 2>&1 || fail smoke-eval
[ -f $OUT/smoke/eval_omni30.json ] || fail smoke-eval-json
say "SMOKE lulus"
# --- FULL latih (resume otomatis dari checkpoint utuh) ---
if [ -f $TR/full/final/.complete ]; then say "skip-done: adapter final sudah ada"; else
  say "FULL latih epochs=$EPOCHS lr=$LR bs=$BS ga=$GA r=$LORA_R target=$LORA_TARGET experts=$EXPERTS attn=$ATTN max_rows=$MAX_ROWS"
  python /root/job/latih/70_sft_omni.py --model_path $M --train_file /data/manifest/omni_latih.jsonl --output_dir $TR/full --epochs "$EPOCHS" --lr "$LR" --batch_size "$BS" --grad_acc "$GA" --lora_r "$LORA_R" --max_rows "$MAX_ROWS" --save_minutes 5 --log_steps 10 --lora_alpha "$((LORA_R*2))" --lora_target "$LORA_TARGET" --experts "$EXPERTS" --attn "$ATTN" --seed "$SEED" $AUG_ARGS $INIT_ARGS >> $LOG 2>&1 || fail full-latih
fi
[ -f $TR/full/final/.complete ] || fail final-tidak-utuh
cp -r $TR/full/final $OUT/adapter_final; cp $TR/full/train_info.json $OUT/ 2>/dev/null
# --- EVAL dev 372 dgn adapter, varian resmi, batch BS_EVAL (juga mengukur laju) ---
say "EVAL dev bs=$BS_EVAL"; mkdir -p $OUT/eval
python /root/job/uji_omni30.py --model $M --adapter $TR/full/final --dev $OUT/dev_all.jsonl --out $OUT/eval --varian jvid --bs "$BS_EVAL" --experts "$EXPERTS" --attn "$ATTN" >> $LOG 2>&1 || fail eval-rc
[ -f $OUT/eval/eval_omni30.json ] || fail eval-json
RINGKAS=$(python -c "
import json; e=json.load(open('$OUT/eval/eval_omni30.json')); v=e['varian']['jvid']; print(f\"n={v['n']} wer_resmi={v['wer_resmi']:.4f} wer_polos={v['wer_polos']:.4f} sec_total={v['sec_total']} bs={e['bs']}\")")
N=$(python -c "import json; print(json.load(open('$OUT/eval/eval_omni30.json'))['n'])"); [ "$N" -ge 300 ] || fail "eval hanya $N klip"
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "$RINGKAS latih=$NL seed=$SEED epochs=$EPOCHS lr=$LR r=$LORA_R bs=$BS ga=$GA experts=$EXPERTS attn=$ATTN target=$LORA_TARGET runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/SFT_OMNI5_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N $RINGKAS"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
