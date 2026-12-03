#!/bin/bash
# r2 SFT of Qwen3-ASR-1.7B on Bangor Miami (produces lomba/juara_miami_r2/checkpoint-3198).
# RECONSTRUCTED on 14 Nov 2026 from miami_sft.sh (the r1 script): the original r2 copy was edited on the training VM on 7 Aug 2026 and not archived.
# Every changed value is taken from the r2 checkpoint itself or verified against it:
#  - training_args.bin of checkpoint-3198: output_dir ./qwen_miami_r2, num_train_epochs 3, save_steps 600 = eval_steps 600;
#    all other arguments equal r1 (lr 2e-5, linear, warmup_ratio 0.02, batch 8 x grad-acc 4, bf16, seed 42, adamw_torch_fused).
#  - clip filter: keeping clips >= 0.8 s WITHOUT the >= 2-word filter gives 34,254 clips -> 150 dev + 34,104 train ->
#    3 x ceil(ceil(34,104/8)/4) = 3,198 optimizer steps = global_step of checkpoint-3198. Keeping the 2-word filter would give
#    31,649 train clips (2,970 steps); the r1 filter (>= 2 s and >= 2 words) gives 13,876 clips (4 epochs = 1,736 steps = checkpoint-1736).
#  - initialisation: base Qwen/Qwen3-ASR-1.7B (step-10 loss 46.1, as in r1's 52.0; a run started from r1 would begin near 0.3).
set -e
# release: runs as a normal user in $LIT_DATA/lomba (was ~/lomba on the VM); bucket copies go to $LIT_STORE via lit_s3 (was gsutil).
#   The venvs ./venv (qwen-asr + this recipe) and ./venv_omni (soundfile) in $LIT_DATA/lomba were built by hand on the original
#   machine; release (repair R4): built below if missing, with the pinned r3_es recipe.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../jobs/lit_env.sh"
lit_need ffmpeg tar script
mkdir -p "$LIT_DATA/lomba"; cd "$LIT_DATA/lomba"
# release (repair R4): build the two venvs if missing (same pins as r3_es: torch 2.11.0 cu128, transformers 4.57.6, qwen-asr 0.0.6)
lit_need uv
[ -f venv/.ok ] || { rm -rf venv; lit_venv venv && ./venv/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  ./venv/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" datasets soundfile librosa sentencepiece safetensors accelerate numpy && touch venv/.ok; }
[ -f venv_omni/.ok ] || { rm -rf venv_omni; lit_venv venv_omni && ./venv_omni/bin/pip install -q soundfile numpy && touch venv_omni/.ok; }
echo "=== PRA-TERBANG SFT MIAMI ==="
df -h "$LIT_DATA" | awk 'NR==2{print "[disk]", $4, "bebas (butuh ~35G: klip 2,5G + 4-5 ckpt x7G)"}'
free -g | awk 'NR==2{print "[ram]", $7, "G bebas"}'

# 1. bahan
[ -s miami.tar.gz ] || lit_s3 cp $LIT_STORE/lomba/miami/miami.tar.gz ./
# ujaran.tsv: from step 0 (README: copy it into the job folder); the val package is only needed for the eval in step 5
if [ -s "$JOB/ujaran.tsv" ]; then cp "$JOB/ujaran.tsv" ujaran.tsv
else [ -s miami_val_paket.tar.gz ] || lit_s3 cp $LIT_STORE/lomba/miami/miami_val_paket.tar.gz ./
  tar --no-same-owner -xzf miami_val_paket.tar.gz ujaran.tsv; fi
mkdir -p mp3
tar --no-same-owner -xzf miami.tar.gz -C mp3 --wildcards 'miami/audios/*.mp3'
echo "[mp3] $(ls mp3/miami/audios/*.mp3 | wc -l) sesi"

# 2. potong klip latih (semua sesi KECUALI 8 sesi val), saring >=0,8 dtk (r2: tanpa saringan >=2 kata)
cat > potong_train_miami.py <<'EOF'
import os, subprocess
import soundfile as sf

VAL = {'herring1','maria1','maria2','maria16','maria18','maria19','sastre1','zeledon1'}
os.makedirs('miami_klip', exist_ok=True)
uj = [l.rstrip('\n').split('\t') for l in open('ujaran.tsv', encoding='utf-8')]
sesi_semua = sorted({r[0] for r in uj} - VAL)
tot = 0
with open('ref_train_miami.tsv', 'w', encoding='utf-8') as refo:
    for s in sesi_semua:
        w = os.path.join(os.environ['LIT_DATA'], 'tmp', f'{s}.wav')   # release: was /tmp
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-i',
                        f'mp3/miami/audios/{s}.mp3','-ac','1','-ar','16000',w], check=True)
        audio, sr = sf.read(w, dtype='int16'); os.remove(w)
        n = 0
        for sesi, spk, a, b, teks in uj:
            if sesi != s: continue
            a, b = int(a), int(b)
            if b - a < 800: continue
            seg = audio[a*16:b*16]
            if len(seg) < 12800: continue
            nama = f'{s}_{a:08d}_{b:08d}.wav'
            sf.write(f'miami_klip/{nama}', seg, 16000)
            refo.write(f'{nama}\t{teks}\n'); n += 1
        tot += n
        print(f'{s}: {n}', flush=True)
print(f'POTONG-TRAIN-SELESAI {tot} klip', flush=True)
EOF
./venv_omni/bin/python potong_train_miami.py
JAM=$(./venv_omni/bin/python - <<'EOF'
import soundfile as sf, glob
print(f"{sum(sf.info(f).duration for f in glob.glob('miami_klip/*.wav'))/3600:.1f}")
EOF
)
echo "[latih] $JAM jam"

# 3. jsonl (target teks asli, prefiks language English — diajarkan via SFT)
cat > buat_jsonl_miami.py <<'EOF'
import json, os, random
rows = [l.rstrip('\n').split('\t') for l in open('ref_train_miami.tsv', encoding='utf-8')]
random.Random(13).shuffle(rows)
dev = rows[:150]; train = rows[150:]
def tulis(nama, rs):
    with open(nama, 'w', encoding='utf-8') as o:
        for n, t in rs:
            o.write(json.dumps({'audio': os.path.join(os.environ['LIT_DATA'], 'lomba', 'miami_klip', n),   # release: was an absolute path on the original machine
                                'text': f'language English<asr_text>{t}'}, ensure_ascii=False) + '\n')
tulis('train_miami.jsonl', train); tulis('dev_miami.jsonl', dev)
print(f'JSONL-SELESAI train {len(train)} dev {len(dev)}', flush=True)
EOF
./venv/bin/python buat_jsonl_miami.py

# 4. latih (lr bawaan skrip = 2e-5, r2: 3 epoch, save/eval tiap 600) + pemangkas ckpt keep-2
rm -rf "${LIT_DATA:?}"/lomba/qwen_miami_r2
nohup bash -c 'while true; do
  u=$(ls -d "${LIT_DATA:?}"/lomba/qwen_miami_r2/checkpoint-* 2>/dev/null | sort -t- -k2 -n)
  n=$(echo "$u" | grep -c checkpoint || true)
  if [ "$n" -gt 2 ]; then echo "$u" | head -n -2 | xargs -r rm -rf; fi
  sleep 120
done' > pangkas_miami_r2.log 2>&1 &
script -qfc "./venv/bin/python $JOB/qwen3_asr_sft.py --model_path Qwen/Qwen3-ASR-1.7B \
  --train_file train_miami.jsonl --eval_file dev_miami.jsonl \
  --output_dir ./qwen_miami_r2 --batch_size 8 --grad_acc 4 --epochs 3 \
  --save_steps 600" sft_miami_r2.log
echo "SFT-SELESAI: $(ls -d qwen_miami_r2/checkpoint-* | tail -1)"

# 5. eval subset-1215 yang sama dgn ZS (banding apel-ke-apel)
CK=$(ls -d qwen_miami_r2/checkpoint-* | sort -t- -k2 -n | tail -1)
# release (repair R3): r3_es loads the processor and chat template from this checkpoint, so both files are copied from the
# base-model snapshot (honours HF_HOME; was ~/.cache/huggingface, preprocessor_config.json only, errors ignored).
for f in preprocessor_config.json chat_template.json; do
  src=$(ls "${HF_HOME:-$HOME/.cache/huggingface}"/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/*/$f 2>/dev/null | head -1)
  [ -n "$src" ] || { echo "STOP: $f not found in the Qwen/Qwen3-ASR-1.7B snapshot under ${HF_HOME:-$HOME/.cache/huggingface}"; exit 1; }
  cp "$src" $CK/
done
cat > infer_miami_ft.py <<'EOF'
import glob, sys
from qwen_asr import Qwen3ASRModel
ck = sys.argv[1]
m = Qwen3ASRModel.from_pretrained(ck, max_inference_batch_size=64)
files = sorted(glob.glob('val_klip/*.wav'))[:1215]
print(len(files), 'klip', flush=True)
with open('hyp_miami_r2.tsv', 'w', encoding='utf-8') as o:
    for i in range(0, len(files), 128):
        seg = files[i:i+128]
        for f, r in zip(seg, m.transcribe(audio=seg, language=None)):
            o.write(f.split('/')[-1] + '\t' + r.text.strip().replace('\t',' ').replace('\n',' ') + '\n')
        print(min(i+128, len(files)), flush=True)
print('INFER-FT-SELESAI', flush=True)
EOF
# release (repair R1): the eval needs miami_val_paket.tar.gz (val_klip/), which is not in the release inputs; without it
# the eval is skipped so that step 6 still stores the checkpoint for r3_es.
[ -s miami_val_paket.tar.gz ] || lit_s3 cp $LIT_STORE/lomba/miami/miami_val_paket.tar.gz ./ 2>/dev/null || true
if [ -d val_klip ] || [ -s miami_val_paket.tar.gz ]; then
  [ -d val_klip ] || tar --no-same-owner -xzf miami_val_paket.tar.gz val_klip
  ./venv/bin/python infer_miami_ft.py $CK
else echo "[eval] miami_val_paket.tar.gz not in LIT_STORE/lomba/miami: step 5 eval skipped"; fi

# 6. arsip: hyp + checkpoint final ke $LIT_STORE (was GCS; same keys)
[ ! -s hyp_miami_r2.tsv ] || lit_s3 cp hyp_miami_r2.tsv $LIT_STORE/lomba/hasil/
lit_s3 cp --recursive $CK $LIT_STORE/lomba/juara_miami_r2/$(basename $CK)/
lit_s3 ls $LIT_STORE/lomba/juara_miami_r2/ | head -3
# r3_es reads the r2 checkpoint from lomba/juara_miami_r2/checkpoint-3198/ (the original run's key), which is where this script stores it.
echo "MIAMI-SFT-BERES"
