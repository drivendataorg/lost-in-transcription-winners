#!/bin/bash
# SFT-OMNI-TF5 — LoRA Qwen3-Omni-30B-A3B (thinker) lewat transformers 5.8.1 + implementasi expert grouped_mm, 1×H200, data ASLI jv-id, eval dev 372.
# Salinan sft_omni.sh (teruji 13 Sep, HF 4.57 eager 14,9 dtk/step) dgn perubahan MINIMAL: venv_tf5 (venv_omni + transformers 5.8.1), --experts grouped_mm,
#   BS 8 / GA 2, LoRA r=64, target boleh mencakup audio_tower, marker SFT_OMNI5_*. Bukti tuas (run 1840nm, container NeMo, kelas HF 5.8.1):
#   grouped_mm fwd+bwd batch 8 = 0,87 dtk vs eager 6,9 dtk (8×); zero-shot 4 klip dev benar (loss 0,26–0,88). Kelas kustom NeMo dicoret (rusak di 1 GPU).
# Sasaran user 13 Sep: paket submisi proyeksi papan ≤0,21 (dev ≤ ±0,145); juara 1 wajib. HIPOTESIS (sebelum terbang): zero-shot jvid 0,2182; 1.7B tunggal
#   0,2029. LoRA r=64 atensi teks+audio, 2 epoch ±24,5 rb klip asli, lr 1e-4 → dev jvid (k3k4): ≤0,1900 KUAT · 0,1900–0,2029 SEDANG (buka tuas: epoch/rank/
#   audio MLP/data) · >0,2029 = Omni kalah dari 1.7B tunggal → RESEP SALAH/KURANG (aturan user: cari cacatnya). Laju harapan ≈1,3 dtk/step (8 klip) →
#   24,5 rb klip ≈ 70 mnt/epoch; 2 epoch + smoke + eval ≈ 3 jam ≈ $6 (H200 spot).
# Env: RUNID (wajib), [DDP=1: torchrun semua GPU, batch efektif sama — 2 Okt], EPOCHS (2), LR (1e-4), BS (8), GA (2), LORA_R (64), LORA_TARGET (regex; default teks+audio atensi), MAX_ROWS (0), BS_EVAL (4),
#   EXPERTS (grouped_mm), SUMBER_LATIH (jember__slr35__slr41__cv_jv__cv_id). Volume lit-v2-omni30h (FIN-03): model, wav, manifest d8, venv_omni.
# Marker SFT_OMNI5_DONE/FAIL-<RUNID>. Resume: checkpoint waktu 5 mnt (.complete, buka-isi) + eval per klip (uji_omni30.py).
# DOKCEK (13 Sep): transformers integrations/moe.py (ExpertsInterface eager|batched_mm|grouped_mm; grouped_mm SM≥80, torch≥2.9, backward didukung;
#   kwarg experts_implementation diterima from_pretrained 5.8.1 — dibuktikan run 1840nm); docs HF qwen3_omni_moe (processor audio=, thinker.generate);
#   peft LoraConfig target_modules regex. torch 2.11 + torchvision 0.26 dari venv_omni (memori torchvision-multimodal-deps).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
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
NAME=sft_omni_tf5; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out/sft_omni_tf5_$RUNID; M=$LIT_DATA/models/omni30; TR=$LIT_DATA/train/omni_tf5_$RUNID
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
# 26 Sep (full-FT): BASE_S3 (opsional) = model dasar Omni utuh dari B2 (mis. fullft_wrap/<RUNID>/model_ft) menggantikan unduhan HF MID.
#   KOSONG = perilaku lama PERSIS (M=$LIT_DATA/models/omni30 dari HF). Diisi → M=$LIT_DATA/models/omni30_base_<md5 8> (terpisah dari model asli).
BASE_S3="${BASE_S3:-}"; [ -n "$BASE_S3" ] && M=$LIT_DATA/models/omni30_base_$(printf %s "$BASE_S3" | md5sum | cut -c1-8)
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/SFT_OMNI5_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
mkdir -p $OUT $LIT_DATA/out $TR; AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<25G"
say "volume $LIT_DATA, sisa ${AVAIL}G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
# --- deps: venv_tf5 = salinan venv_omni (torch 2.11/torchvision 0.26 cu128, peft, datasets) + transformers 5.8.1 (versi container NeMo yang terbukti) ---
say deps; nvidia-smi -L || fail deps-gpu
# 14 Sep (v11, volume baru): venv_omni + model omni30 dibangun di sini bila belum ada (blok salinan uji_omni30.sh, teruji 13 Sep)
lit_need ffmpeg; lit_need_pyh   # system packages are checked, not installed
cek_omni(){ $LIT_DATA/venv_omni/bin/python -c "import torch, torchvision, transformers, soundfile, numpy; from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor; from transformers import AutoVideoProcessor; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6'"; }
if ! cek_omni; then
  say "venv_omni belum sah → pasang"; rm -rf "${LIT_DATA:?}"/venv_omni; lit_venv $LIT_DATA/venv_omni && $LIT_DATA/venv_omni/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_omni/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $LIT_DATA/venv_omni/bin/pip install -q "transformers==4.57.6" "accelerate" "soundfile" "librosa" "numpy" "huggingface_hub" "peft" "datasets" || fail pip-omni
  cek_omni || fail deps-omni
fi
[ -x $LIT_DATA/venv_omni/bin/python ] || fail venv-omni-tidak-ada
cek_tf5(){ $LIT_DATA/venv_tf5/bin/python -c "import torch, torchvision, transformers, peft, datasets, soundfile, safetensors; from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor; from transformers.integrations.moe import ExpertsInterface; assert torch.cuda.is_available(); assert transformers.__version__ == '5.8.1', transformers.__version__; print('deps ok torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, torch.cuda.get_device_name(0))"; }
if ! cek_tf5; then
  say "venv_tf5 belum sah → salin venv_omni + transformers 5.8.1"; rm -rf "${LIT_DATA:?}"/venv_tf5; cp -a $LIT_DATA/venv_omni $LIT_DATA/venv_tf5 || fail venv-salin
  $LIT_DATA/venv_tf5/bin/python -m pip install -q "transformers==5.8.1" "peft==0.21.0" "datasets==5.0.1" "accelerate==1.15.0" "safetensors==0.8.0" || fail pip-tf5   # 24 Sep: dikunci = freeze s2 inti B 1420s2 (celah reproduksi REPRODUKSI-V13 §8)
  cek_tf5 || fail deps-cek
fi
export PATH=$LIT_DATA/venv_tf5/bin:$PATH; export HF_HOME=$LIT_DATA/hf
if [ "$ATTN" = flash_attention_2 ]; then
  python -m pip install -q einops || fail pip-einops   # 2050s5: wheel sudah ada dari run sebelumnya → cabang pasang dilewati → einops tak terpasang; pasang selalu
  python -c "import flash_attn; print('flash_attn', flash_attn.__version__)" 2>/dev/null || { say "pasang flash-attn wheel prebuilt"; python -m pip install -q --no-deps "$FA_WHL" && python -m pip install -q einops || fail pip-flash-attn; }   # 2045s5: wheel --no-deps → einops (dependensi flash_attn) hilang
  python -c "import torch, flash_attn, einops; from flash_attn import flash_attn_func; from flash_attn.bert_padding import pad_input, unpad_input; q=torch.randn(1,8,4,64,device='cuda',dtype=torch.bfloat16); o=flash_attn_func(q,q,q); assert o.shape==q.shape; print('flash_attn OK', flash_attn.__version__, torch.__version__)" || fail flash-attn-cek
fi
python -m pip freeze > $OUT/freeze-sft-omni-tf5.txt   # bukan `pip` (shebang skrip pip di venv salinan masih menunjuk venv_omni)
python -c "import sys; assert sys.prefix == '$LIT_DATA/venv_tf5', sys.prefix; print('python =', sys.executable)" || fail venv-prefix
MID="${MID:-Qwen/Qwen3-Omni-30B-A3B-Instruct}"
if [ ! -f $M/.complete ]; then   # 14 Sep (v11): unduh model bila volume baru (blok uji_omni30.sh)
  AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AV" -ge 90 ] || fail=disk fail "disk $LIT_DATA ${AV}G<90G utk model 30B"
  say "unduh $MID → $M"; mkdir -p $M
  if [ -n "$BASE_S3" ]; then say "BASE_S3: $BASE_S3 → $M"; lit_s3 sync "$BASE_S3" $M $REG --only-show-errors || fail unduh-base-s3
    NB=$(lit_s3 ls "$BASE_S3/" --recursive $REG | grep -c "\.safetensors$"); NL=$(ls $M/*.safetensors 2>/dev/null | wc -l); [ "$NL" -ge 10 ] && [ "$NL" = "$NB" ] || fail "base-s3-tak-lengkap $NL/$NB"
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
    if [ ! -f $LIT_DATA/raw/.${EX}.ok ]; then
      mkdir -p $LIT_DATA/raw $LIT_DATA/wav
      # 2 Okt 17:5x (kelas IncompleteRead B2 13wt/08wsk4): unduh tar EXTRA tangguh + cek ukuran = objek B2
      _sz=$(lit_s3 ls "$S3/raw/${EX}_wav.tar" $REG | awk -v k="${EX}_wav.tar" '$4==k{print $3}'); [ -n "$_sz" ] || fail "extra-ukuran-$EX"
      for _c in 1 2 3 4; do lit_s3 cp "$S3/raw/${EX}_wav.tar" $LIT_DATA/raw/${EX}_wav.tar $REG --only-show-errors && [ "$(stat -c %s $LIT_DATA/raw/${EX}_wav.tar)" = "$_sz" ] && break; say "EXTRA $EX: unduh gagal/ukuran beda (percobaan $_c) → ulang 20 dtk"; rm -f $LIT_DATA/raw/${EX}_wav.tar; sleep 20; [ $_c = 4 ] && fail "extra-s3-$EX"; done
      say "EXTRA $EX: tar $(stat -c %s $LIT_DATA/raw/${EX}_wav.tar) bita"
      rm -rf "${LIT_DATA:?}"/raw/x_$EX "${LIT_DATA:?}"/wav/$EX; mkdir -p $LIT_DATA/raw/x_$EX
      tar -xf $LIT_DATA/raw/${EX}_wav.tar -C $LIT_DATA/raw/x_$EX || fail "extra-untar-$EX"
      mv $LIT_DATA/raw/x_$EX/wav_$EX $LIT_DATA/wav/$EX || fail "extra-mv-$EX"
      rm -rf "${LIT_DATA:?}"/raw/${EX}_wav.tar "${LIT_DATA:?}"/raw/x_$EX
    fi
    NF=$(ls $LIT_DATA/wav/$EX | wc -l); NZ=$(find $LIT_DATA/wav/$EX -maxdepth 1 -name '*.wav' -size 0 | wc -l)
    if [ "$NZ" -eq 0 ] && [ "$NF" -ge 1000 ] && python -c "
import soundfile as sf, glob, random; fs=sorted(glob.glob('$LIT_DATA/wav/$EX/*.wav')); random.seed(0)
for p in random.sample(fs, 3): i=sf.info(p); assert i.samplerate==16000 and i.frames>0, p
print('EXTRA $EX utuh: sampel 3 OK')"; then touch $LIT_DATA/raw/.${EX}.ok; break; fi
    say "EXTRA $EX TIDAK UTUH: $NZ dari $NF berkas 0 bita / sampel gagal (percobaan $coba)"; rm -f $LIT_DATA/raw/.${EX}.ok
    [ "$coba" -eq 2 ] && fail "extra-kosong-$EX"
  done
  lit_s3 cp "$S3/raw/${EX}_train.jsonl" $LIT_DATA/manifest/${EX}_train.jsonl $REG --only-show-errors || fail "extra-jsonl-$EX"
  say "EXTRA $EX: $(grep -c . $LIT_DATA/manifest/${EX}_train.jsonl) baris, wav $(ls $LIT_DATA/wav/$EX | wc -l)"
done
# --- manifest latih: train_full d1_prep → buang dev → pilih sumber → BATASI cv_id (daftar v5, sama dgn t0) ---
TRAINF="${TRAINF:-}"   # 14 Sep (v11 s2): manifest latih langsung (mis. $LIT_DATA/manifest/dev_all.jsonl) → lewati perakitan manifest
if [[ "$TRAINF" == s3://* || "$TRAINF" == "$LIT_STORE"/* ]]; then lit_s3 cp "$TRAINF" $LIT_DATA/manifest/trainf_$RUNID.jsonl $REG --only-show-errors || fail trainf-s3; TRAINF=$LIT_DATA/manifest/trainf_$RUNID.jsonl; fi   # 18 Sep: manifest lipatan dari B2
if [ -n "$TRAINF" ]; then [ -f "$TRAINF" ] || fail "TRAINF $TRAINF tidak ada"; cp "$TRAINF" $LIT_DATA/manifest/omni_latih.jsonl; say "TRAINF=$TRAINF ($(grep -c . $LIT_DATA/manifest/omni_latih.jsonl) baris)"; else
[ -f $LIT_DATA/manifest/train_full.jsonl ] || fail "manifest train_full belum ada (jalankan d1_prep di volume ini)"
lit_s3 cp $S3/raw/cv_id_v5_ids.txt $LIT_DATA/manifest/batasi_ids.txt $REG --only-show-errors || fail batasi-unduh
python - "$SUMBER_LATIH" "$EXTRA" <<'PY' || fail manifest-latih
import json, sys, os
D = os.environ['LIT_DATA']
sumber = set(sys.argv[1].split()); ids = {l.strip() for l in open(f'{D}/manifest/batasi_ids.txt') if l.strip()}
rows = [json.loads(l) for l in open(f'{D}/manifest/train_full.jsonl', encoding='utf-8') if l.strip()]
# 13 Sep 20:25 AUDIT podcast (permintaan user): stempel waktu TSV MDC hanya detik bulat (durasi semua kelipatan 1.000 ms; wav 1,00 s berisi teks 36 huruf)
#   → batas potongan meleset ±1 dtk, klip pendek tak cocok dgn teksnya (45 klip >30 huruf/dtk, 34 klip <2 huruf/dtk, 760 klip 1 dtk = 7,3 %).
#   Saringan kewajaran utk SEMUA EXTRA: durasi ≥ EXTRA_MIN_MS dan EXTRA_RATE_LO ≤ huruf/dtk ≤ EXTRA_RATE_HI → podcast sisa 9.486/10.445 (90,8 %), 15,9 jam, jv 169.
min_ms = int(os.environ.get('EXTRA_MIN_MS', '2000')); lo = float(os.environ.get('EXTRA_RATE_LO', '3')); hi = float(os.environ.get('EXTRA_RATE_HI', '22'))
for ex in sys.argv[2].split():   # EXTRA: baris skema d1 (audio/ref/duration/sumber) — sumber = nama EXTRA, ikut disaring oleh SUMBER_LATIH
    tambah = [json.loads(l) for l in open(f'{D}/manifest/{ex}_train.jsonl', encoding='utf-8') if l.strip()]; assert len(tambah) >= int(os.environ.get('EXTRA_MIN_BARIS', '1000')), (ex, len(tambah))   # 19 Sep: env (cvsp_jv ±221 baris)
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
open(f'{D}/manifest/omni_latih.jsonl', 'w', encoding='utf-8').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in out)
print('manifest latih omni:', len(out), 'baris', per)
PY
fi
NL=$(grep -c . $LIT_DATA/manifest/omni_latih.jsonl); say "latih $NL baris (MAX_ROWS=$MAX_ROWS)"
# 14 Sep (v11 s2): INIT_ADAPTER = adapter awal (dir lokal atau s3://) → --init_adapter
INIT_ADAPTER="${INIT_ADAPTER:-}"; INIT_ARGS=""
if [ -n "$INIT_ADAPTER" ]; then
  if [[ "$INIT_ADAPTER" == s3://* || "$INIT_ADAPTER" == "$LIT_STORE"/* ]]; then mkdir -p $LIT_DATA/adapter_init; lit_s3 sync "$INIT_ADAPTER" $LIT_DATA/adapter_init $REG --only-show-errors || fail init-adapter-s3; INIT_ADAPTER=$LIT_DATA/adapter_init; fi
  [ -f "$INIT_ADAPTER/adapter_model.safetensors" ] || fail init-adapter-tidak-utuh; INIT_ARGS="--init_adapter $INIT_ADAPTER"; say "init adapter: $INIT_ADAPTER"
fi
# 24 Sep 2026 (disiapkan sebelum paket inti B): job ini dulu MENGANDALKAN wav dev peninggalan d1_prep di volume. Di volume BARU
#   gerbang di bawah pasti gagal. Kelas insiden malam 23 Sep (2240n2/0145qv): job mengambil sendiri masukannya. Blok = salinan PERSIS
#   yang terbukti di gemma4_zs.sh / meralion_zs.sh (penanda .dev16k_ok, cari dir clips, ffmpeg 16 kHz mono). Volume lama (≥372 wav) dilewati.
if [ ! -f $LIT_DATA/wav/.dev16k_ok ] && [ "$(ls $LIT_DATA/wav/dev 2>/dev/null | wc -l)" -lt 372 ]; then
  say "wav dev belum ada → siapkan sendiri"; rm -rf "${LIT_DATA:?}"/wav/dev "${LIT_DATA:?}"/raw/devset; mkdir -p $LIT_DATA/wav/dev $LIT_DATA/raw/devset
  lit_s3 cp $LIT_STORE/lomba/devset.tar.gz $LIT_DATA/devset.tar.gz $REG --only-show-errors || fail unduh-devset
  tar xzf $LIT_DATA/devset.tar.gz -C $LIT_DATA/raw/devset || fail ekstrak-devset
  SRCW=$(find $LIT_DATA/raw/devset -maxdepth 4 -type d -name clips | head -1); [ -n "$SRCW" ] || fail devset-tanpa-dir-clips
  for FW in "$SRCW"/*; do BW=$(basename "$FW"); IDW="${BW%.*}"; ffmpeg -nostdin -loglevel error -y -i "$FW" -ar 16000 -ac 1 -c:a pcm_s16le "$LIT_DATA/wav/dev/$IDW.wav" || fail "konversi-$BW"; done
  [ "$(ls $LIT_DATA/wav/dev | wc -l)" -ge 372 ] || fail "wav-dev-kurang ($(ls $LIT_DATA/wav/dev | wc -l))"; touch $LIT_DATA/wav/.dev16k_ok; rm -f $LIT_DATA/devset.tar.gz
  say "wav dev siap: $(ls $LIT_DATA/wav/dev | wc -l)"
fi
# --- dev (untuk eval): dev_all.jsonl + wav dev (dari probe) ---
lit_s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev; [ "$(ls $LIT_DATA/wav/dev 2>/dev/null | wc -l)" -ge 372 ] || fail wav-dev-tidak-ada   # 14 Sep: cek isi (volume d1 tanpa .ok)
# --- 14 Sep 23:25 (run-3 2240s5 FAIL full-latih: soundfile.LibsndfileError tanpa nama berkas, 1 step sesudah SMOKE lulus; ≈$0,55):
#   GERBANG AUDIO UTUH — buka header SEMUA wav manifest sebelum latih (ada ≠ utuh; volume d1 1800d1 belum pernah dipakai latih).
#   Rusak/hilang ≤0,5 % → dibuang EKSPLISIT (daftar di $OUT/audio_rusak.txt + baris log); lebih → FAIL audio-rusak.
say "gerbang audio utuh: $(grep -c . $LIT_DATA/manifest/omni_latih.jsonl) baris"
python - $LIT_DATA/manifest/omni_latih.jsonl $OUT/audio_rusak.txt <<'PYC' || fail audio-rusak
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
cp $OUT/audio_rusak.txt $LIT_DATA/out/ 2>/dev/null
# --- 2 Okt 18:2x DDP (user "pakai GPU paralel"; riset: LoRA MoE 30B muat 1 GPU → DDP baku, ZeRO-3+LoRA rusak, ckpt use_reentrant=False aman DDP):
#   DDP=1 & >1 GPU → torchrun 1 proses/GPU, GA_RUN = GA / NGPU → batch efektif SAMA (BS×GA). DDP=0 / 1 GPU = perilaku lama PERSIS (python, GA).
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU"); DDP="${DDP:-0}"; PYL="python"; GA_RUN=$GA
if [ "$DDP" = 1 ] && [ "$NGPU" -gt 1 ]; then
  [ $((GA % NGPU)) -eq 0 ] || fail "ddp-ga-$GA-tak-habis-dibagi-$NGPU"; GA_RUN=$((GA / NGPU)); PYL="python -m torch.distributed.run --standalone --nproc_per_node=$NGPU"
  say "DDP AKTIF: $NGPU GPU · BS $BS × GA $GA_RUN × $NGPU = batch efektif $((BS * GA_RUN * NGPU)) (= BS $BS × GA $GA 1 GPU)"
fi
# --- SMOKE: 4 langkah latih (8 baris) + eval 2 klip dgn adapter ---
say SMOKE; rm -rf "${TR:?}"/smoke "${OUT:?}"/smoke; mkdir -p $OUT/smoke
$PYL $JOB/latih/70_sft_omni.py --model_path $M --train_file $LIT_DATA/manifest/omni_latih.jsonl --output_dir $TR/smoke --max_steps 4 --max_rows 8 --batch_size 1 --grad_acc 1 --save_minutes 0.05 --log_steps 1 --lora_r "$LORA_R" --lora_alpha "$((LORA_R*2))" --lora_target "$LORA_TARGET" --experts "$EXPERTS" --attn "$ATTN" $AUG_ARGS $INIT_ARGS >> $LOG 2>&1 || fail smoke-latih
[ -f $TR/smoke/final/.complete ] && [ -f $TR/smoke/final/adapter_config.json ] || fail smoke-adapter
python $JOB/uji_omni30.py --model $M --adapter $TR/smoke/final --dev $OUT/dev_all.jsonl --out $OUT/smoke --limit 2 --varian jvid --bs 2 --experts "$EXPERTS" --attn "$ATTN" >> $LOG 2>&1 || fail smoke-eval
[ -f $OUT/smoke/eval_omni30.json ] || fail smoke-eval-json
say "SMOKE lulus"
# --- FULL latih (resume otomatis dari checkpoint utuh) ---
if [ -f $TR/full/final/.complete ]; then say "skip-done: adapter final sudah ada"; else
  say "FULL latih epochs=$EPOCHS lr=$LR bs=$BS ga=$GA (per proses $GA_RUN · GPU $NGPU · DDP $DDP) r=$LORA_R target=$LORA_TARGET experts=$EXPERTS attn=$ATTN max_rows=$MAX_ROWS"
  $PYL $JOB/latih/70_sft_omni.py --model_path $M --train_file $LIT_DATA/manifest/omni_latih.jsonl --output_dir $TR/full --epochs "$EPOCHS" --lr "$LR" --batch_size "$BS" --grad_acc "$GA_RUN" --lora_r "$LORA_R" --max_rows "$MAX_ROWS" --save_minutes 5 --log_steps 10 --lora_alpha "$((LORA_R*2))" --lora_target "$LORA_TARGET" --experts "$EXPERTS" --attn "$ATTN" --seed "$SEED" $AUG_ARGS $INIT_ARGS >> $LOG 2>&1 || fail full-latih
fi
[ -f $TR/full/final/.complete ] || fail final-tidak-utuh
cp -r $TR/full/final $OUT/adapter_final; cp $TR/full/train_info.json $OUT/ 2>/dev/null
# 2 Okt 19:0x (TUAS SARING, user "kecepatan"): EVAL=0 → eval dev per-benih DILEWATI (soup tak memakainya; hemat ±15 mnt jalur kritis). Bawaan EVAL=1 = perilaku lama.
if [ "${EVAL:-1}" = 1 ]; then
# --- EVAL dev 372 dgn adapter, varian resmi, batch BS_EVAL (juga mengukur laju) ---
say "EVAL dev bs=$BS_EVAL"; mkdir -p $OUT/eval
python $JOB/uji_omni30.py --model $M --adapter $TR/full/final --dev $OUT/dev_all.jsonl --out $OUT/eval --varian jvid --bs "$BS_EVAL" --experts "$EXPERTS" --attn "$ATTN" >> $LOG 2>&1 || fail eval-rc
[ -f $OUT/eval/eval_omni30.json ] || fail eval-json
RINGKAS=$(python -c "
import json; e=json.load(open('$OUT/eval/eval_omni30.json')); v=e['varian']['jvid']; print(f\"n={v['n']} wer_resmi={v['wer_resmi']:.4f} wer_polos={v['wer_polos']:.4f} sec_total={v['sec_total']} bs={e['bs']}\")")
N=$(python -c "import json; print(json.load(open('$OUT/eval/eval_omni30.json'))['n'])"); [ "$N" -ge 300 ] || fail "eval hanya $N klip"
else
  RINGKAS="eval=dilewati(EVAL=0)"; N=0; say "EVAL dilewati (EVAL=0)"
fi
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "$RINGKAS latih=$NL seed=$SEED epochs=$EPOCHS lr=$LR r=$LORA_R bs=$BS ga=$GA experts=$EXPERTS attn=$ATTN target=$LORA_TARGET runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/SFT_OMNI5_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N $RINGKAS"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
