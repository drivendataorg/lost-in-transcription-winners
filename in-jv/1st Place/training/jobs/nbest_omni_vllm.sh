#!/bin/bash
# NBEST-OMNI-VLLM (15 Sep 2026, goal user "lebih agresif, tuas besar") — dump KANDIDAT SAMPLING Omni run-2 di dev 372 utk dua tuas sekaligus:
#   (a) pemilih skor-maks di dalam sampel satu model (resep track Nahuatl v15: samp_n=8 T=0,7 → −0,51 poin SIGNIFIKAN, jurnal nah 15 Sep 00:00),
#   (b) voter tambahan ROVER/oracle bersama kolam v10 (Omni greedy sbg voter = 0,1641; oracle 2-arah v10/Omni 0,1490, 66_banding 15 Sep).
# Volume BARU (semua volume Omni dihapus 15 Sep 04:30) → bootstrap penuh: venv_vllm (vllm 0.23.0 + transformers 4.57.6 = runtime juri),
#   model asli dari HF (66 GB), devset dari B2 + konversi 16k (resep probe_omni7b.sh), adapter run-2 dari B2, merge (venv_merge, blok eval_omni_vllm_lora.sh
#   yang lolos 2310ev/1800ev), lalu uji_omni_vllm.py --n_samp 8 --temp 0.7 (greedy tetap jadi 'hyp' = angka pembanding 0,2312 mentah run-2 HF / vLLM ≈).
# HIPOTESIS (tertulis sebelum terbang): greedy vLLM run-2 mentah ≈0,23 (±0,5 dari HF 0,2312); oracle kolam 8 sampel+greedy (dihitung di VPS, penilai
#   resmi + penjaga + K3/K4) ≤0,152 → pemilih dicoba (gerbang dev ≤0,1620); oracle >0,152 → Omni DITUTUP. Laju sampling harus ≤4× greedy agar
#   2.118 klip muat 2 jam (greedy 0,15–0,32 dtk/klip).
# DOKCEK: vLLM SamplingParams(n=8, temperature, top_p, seed, logprobs=0) → RequestOutput.outputs[i].{text,cumulative_logprob,token_ids} (docs vllm
#   sampling_params; sama dgn yang dipakai dump_kandidat.py track nah). skip_mm_profiling + MAX_JOBS (memori zip-30b-vllm-jit-maxjobs).
# Env: RUNID (wajib), ADAPTER (s3 run-2), NSAMP (8), TEMP (0.7), MAXSEQ (8), MID. Marker NBEST_OMNI_DONE/FAIL-<RUNID> (DONE bawa n= + wer + laju).
# RESUME: model/.complete, gabungan/.complete, hyp_vllm.jsonl per potongan (uji_omni_vllm.py) → skip-done marker DONE.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; NSAMP="${NSAMP:-8}"; TEMP="${TEMP:-0.7}"; MAXSEQ="${MAXSEQ:-8}"; MID="${MID:-Qwen/Qwen3-Omni-30B-A3B-Instruct}"
SEED_SAMP="${SEED_SAMP:-14}"   # 16:50: benih sampling (dump ke-3 = benih lain utk uji ketahanan MBR + ukur laju MAXSEQ besar)
VARIAN="${VARIAN:-jvid}"   # 27 Sep (v23 lengan C): varian instruksi Omni utk SMOKE & FULL (uji_omni30.VARIAN); bawaan jvid = perilaku lama PERSIS
ADAPTER="${ADAPTER:-$LIT_STORE/lomba/v2/sft_omni_tf5/20260913T2245s5/out/sft_omni_tf5_20260913T2245s5/adapter_final}"
NAME=nbest_omni_vllm; S3=$LIT_STORE/lomba/v2; S3N=$LIT_STORE/lomba
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out/nbest_omni_$RUNID; M=$LIT_DATA/models/omni30; MGNAME="${MGNAME:-run2}"; MG=$LIT_DATA/models/omni30_lora_$MGNAME   # 15 Sep 19:45: MGNAME per adapter (cegah .complete gabungan adapter lain terpakai)
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
# 26 Sep (full-FT): BASE_S3 (opsional) = model dasar Omni utuh dari B2 (mis. fullft_wrap/<RUNID>/model_ft) menggantikan unduhan HF MID.
#   KOSONG = perilaku lama PERSIS (M=$LIT_DATA/models/omni30 dari HF). Diisi → M=$LIT_DATA/models/omni30_base_<md5 8> (terpisah dari model asli).
BASE_S3="${BASE_S3:-}"; [ -n "$BASE_S3" ] && M=$LIT_DATA/models/omni30_base_$(printf %s "$BASE_S3" | md5sum | cut -c1-8)
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/NBEST_OMNI_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $LIT_DATA/out ] && lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; exit 1; }
mkdir -p $OUT $LIT_DATA/out $LIT_DATA/wav/dev $LIT_DATA/manifest $LIT_DATA/models
lit_s3 ls "$MARK/NBEST_OMNI_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done: marker DONE sudah ada"; exit 0; }
# 17:10 1700nb FAIL disk 119G<170G pada volume yang SUDAH berisi model+venv (kebutuhan sisa hanya gabungan 60 + cache) → ambang dinamis
NEED=170; [ -f $M/.complete ] && NEED=80
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge "$NEED" ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<${NEED}G (model 66 bila belum ada + gabungan 60 + venv/cache)"
say "volume $LIT_DATA, sisa ${AVAIL}G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; lit_need ffmpeg; lit_need_pyh   # system packages are checked, not installed

nvidia-smi -L || fail deps-gpu
# --- venv_vllm (blok eval_omni_vllm_lora.sh, lolos 1800ev) ---
cek_venv(){ $LIT_DATA/venv_vllm/bin/python -c "import torch, torchvision, transformers, vllm, soundfile, huggingface_hub; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; assert vllm.__version__.startswith('0.23'), vllm.__version__; print('deps ok torch', torch.__version__, 'vllm', vllm.__version__, 'transformers', transformers.__version__)"; }
if ! cek_venv; then
  say "venv_vllm belum sah → pasang (vllm==0.23.0)"; rm -rf "${LIT_DATA:?}"/venv_vllm; lit_venv $LIT_DATA/venv_vllm && $LIT_DATA/venv_vllm/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_vllm/bin/pip install -q "vllm==0.23.0" && $LIT_DATA/venv_vllm/bin/pip install -q "transformers==4.57.6" soundfile librosa huggingface_hub || fail pip
  cek_venv || fail deps-versi
fi
export PATH=$LIT_DATA/venv_vllm/bin:$PATH; export HF_HOME=$LIT_DATA/hf; python -m pip freeze > $OUT/freeze-vllm.txt
# --- model asli (blok sft_omni_tf5.sh) ---
if [ ! -f $M/.complete ]; then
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
python -c "import json,os; c=json.load(open('$M/config.json')); assert 'Qwen3OmniMoe' in json.dumps(c.get('architectures')), c.get('architectures'); n=len([f for f in os.listdir('$M') if f.endswith('.safetensors')]); assert n>=10, n; print('model OK shard', n)" || fail model-utuh
# --- dev 372: devset + manifest + konversi 16k (blok probe_omni7b.sh) ---
# 17 Sep: manifest khusus dump (DEVM) — volume bekas d1_prep/latih SUDAH punya $LIT_DATA/manifest/dev_all.jsonl buatan d1 (isi/jalur audio lain) sehingga
#   syarat lama "manifest belum ada" melewati unduh devset → NCLIP 0. Sekarang devset & manifest uji_pemilih diperiksa TERPISAH; isi = sama dgn 1640nb.
DEVM=$LIT_DATA/manifest/dev_all_nbest.jsonl
if [ "$(ls $LIT_DATA/raw_devset/indonesian_dev/clips 2>/dev/null | wc -l)" != 372 ]; then
  lit_s3 cp "$S3N/devset.tar.gz" $LIT_DATA/devset.tar.gz $REG --only-show-errors || fail s3-devset
  rm -rf "${LIT_DATA:?}"/raw_devset; mkdir -p $LIT_DATA/raw_devset; tar -xzf $LIT_DATA/devset.tar.gz -C $LIT_DATA/raw_devset || fail untar-devset
fi
[ -f $DEVM ] || lit_s3 cp "$S3/uji_pemilih/dev_all.jsonl" $DEVM $REG --only-show-errors || fail s3-manifest
# 19 Sep (tuas #1 GER): DEVM_S3 = manifest lain (mis. u0b+jatengsin3 utk hipotesis latih GER, atau dev ber-instr_u utk pass-2); EXTRA_WAV = paket
#   raw/<ex>_wav.tar (isi wav_<ex>/) diekstrak ke $LIT_DATA/wav/<ex>/ (= cara sft_omni_tf5); NMIN = jumlah klip minimum hasil (bawaan 372 = dev).
NMIN="${NMIN:-372}"; EXTRA_WAV="${EXTRA_WAV:-}"
for EX in ${EXTRA_WAV//__/ }; do
  if [ ! -f $LIT_DATA/wav/.$EX.ok ]; then
    # 2 Okt 17:5x (kelas IncompleteRead B2 13wt/08wsk4): unduh tar EXTRA tangguh + cek ukuran = objek B2
    _sz=$(lit_s3 ls "$S3/raw/${EX}_wav.tar" $REG | awk -v k="${EX}_wav.tar" '$4==k{print $3}'); [ -n "$_sz" ] || fail "extra-ukuran-$EX"
    for _c in 1 2 3 4; do lit_s3 cp "$S3/raw/${EX}_wav.tar" $LIT_DATA/raw_$EX.tar $REG --only-show-errors && [ "$(stat -c %s $LIT_DATA/raw_$EX.tar)" = "$_sz" ] && break; say "EXTRA $EX: unduh gagal/ukuran beda (percobaan $_c) → ulang 20 dtk"; rm -f $LIT_DATA/raw_$EX.tar; sleep 20; [ $_c = 4 ] && fail "extra-wav-$EX"; done
    rm -rf "${LIT_DATA:?}"/raw_x_$EX "${LIT_DATA:?}"/wav/$EX; mkdir -p $LIT_DATA/raw_x_$EX $LIT_DATA/wav; tar -xf $LIT_DATA/raw_$EX.tar -C $LIT_DATA/raw_x_$EX || fail "untar-$EX"
    mv $LIT_DATA/raw_x_$EX/wav_$EX $LIT_DATA/wav/$EX || fail "mv-$EX"; rm -rf "${LIT_DATA:?}"/raw_$EX.tar "${LIT_DATA:?}"/raw_x_$EX; touch $LIT_DATA/wav/.$EX.ok
  fi
  say "EXTRA_WAV $EX: $(ls $LIT_DATA/wav/$EX | wc -l) wav"
done
NCLIP=$(ls $LIT_DATA/raw_devset/indonesian_dev/clips 2>/dev/null | wc -l); [ "$NCLIP" = 372 ] || fail "devset ${NCLIP}≠372"
python - <<'PY' || fail konversi
import json, os, subprocess
D = os.environ['LIT_DATA']
rows = [json.loads(l) for l in open(f'{D}/manifest/dev_all_nbest.jsonl') if l.strip()]
src = {os.path.splitext(f)[0]: os.path.join(f'{D}/raw_devset/indonesian_dev/clips', f) for f in os.listdir(f'{D}/raw_devset/indonesian_dev/clips')}
n = 0
for r in rows:
    dst = r['audio']; k = os.path.splitext(os.path.basename(dst))[0]
    assert dst.startswith(f'{D}/wav/dev/'), dst
    if os.path.exists(dst) and os.path.getsize(dst) > 1000: continue
    assert k in src, f'klip {k} tak ada di devset'
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src[k], '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', dst], check=True); n += 1
import soundfile as sf
for r in rows: i_ = sf.info(r['audio']); assert i_.samplerate == 16000 and i_.channels == 1 and i_.frames > 16000, r['audio']   # 17 Sep: SEMUA dibuka (volume d1 pernah berisi wav rusak)
print('konversi baru', n, 'dari', len(rows), '; semua', len(rows), 'wav dibuka OK')
PY
rm -f $LIT_DATA/devset.tar.gz
# 23 Sep 2026 (insiden 2240n2 "devm-audio-hilang", ±$0,1): blok ini DULU berjalan SEBELUM konversi wav, jadi pada VOLUME BARU
# ia selalu gagal — wav-nya memang belum dibuat. Gerbangnya benar, LETAKNYA yang salah. Dipindah ke SESUDAH konversi.
if [ -n "${DEVM_S3:-}" ]; then
  DEVM=$LIT_DATA/manifest/devm_$RUNID.jsonl; lit_s3 cp "$DEVM_S3" $DEVM $REG --only-show-errors || fail s3-devm
  python3 -c "import json,os,sys; b=[json.loads(l)['audio'] for l in open('$DEVM') if l.strip() and not os.path.exists(json.loads(l)['audio'])]; print('audio hilang', len(b), b[:3]); sys.exit(1 if b else 0)" >> $LOG 2>&1 || fail devm-audio-hilang
  say "DEVM_S3 $(grep -c . $DEVM) baris"
fi
# --- adapter run-2 dari B2 + merge (venv_merge = venv_vllm + peft; blok eval_omni_vllm_lora.sh) ---
if ! $LIT_DATA/venv_merge/bin/python -c "import peft, transformers, safetensors; from transformers import Qwen3OmniMoeForConditionalGeneration" 2>/dev/null; then
  say "venv_merge = salinan venv_vllm + peft"; rm -rf "${LIT_DATA:?}"/venv_merge; cp -a $LIT_DATA/venv_vllm $LIT_DATA/venv_merge && $LIT_DATA/venv_merge/bin/python -m pip install -q peft safetensors || fail pip-merge; fi
PYM=$LIT_DATA/venv_merge/bin/python
# 22 Sep: merge memakai venv_tf5 (transformers 5.8.1 = jalur paket eval_omni_vllm_lora.sh yang terbukti) bila ada — WAJIB utk adapter LoRA experts
#   (tensor experts fused 3D hanya ada di 5.x). Atensi merge: FA2 bila flash_attn terpasang; sdpa HANYA bila FA2 tak bisa (aturan user 22 Sep).
# 23 Sep 2026: BUAT_TF5=1 (EKSPLISIT, bukan otomatis) → bila venv_tf5 belum ada di volume, bangun di sini khusus utk MERGE adapter
#   LoRA experts (inti B). Sebelumnya venv_tf5 hanya lahir dari job latih sft_omni_tf5 di volume yang sama; di volume dump murni
#   (mis. lit-v2-seg40) ia tak pernah ada → gerbang "adapter-experts-butuh-venv_tf5" pasti menyala. Resep = versi terbukti 22 Sep:
#   torch 2.11.0+cu128 · transformers 5.8.1 · peft 0.21.0 (dicetak venv_merge 22 Sep) · accelerate 1.15.0 · safetensors. Merge = TANPA-FORWARD.
if [ "${BUAT_TF5:-0}" = 1 ] && ! $LIT_DATA/venv_tf5/bin/python -c "import peft, transformers, safetensors; assert transformers.__version__=='5.8.1'" 2>/dev/null; then
  say "BUAT_TF5=1: bangun venv_tf5 utk merge adapter experts"; rm -rf "${LIT_DATA:?}"/venv_tf5; lit_venv $LIT_DATA/venv_tf5 || fail venv-tf5
  $LIT_DATA/venv_tf5/bin/pip install -q "torch==2.11.0" "torchvision" --index-url https://download.pytorch.org/whl/cu128 || fail pip-tf5-torch
  $LIT_DATA/venv_tf5/bin/pip install -q "transformers==5.8.1" "peft==0.21.0" "accelerate==1.15.0" "safetensors" "numpy" || fail pip-tf5
  $LIT_DATA/venv_tf5/bin/python -c "import torch, transformers, peft; from transformers import Qwen3OmniMoeForConditionalGeneration; assert transformers.__version__=='5.8.1' and peft.__version__=='0.21.0'; print('venv_tf5 OK', torch.__version__, transformers.__version__, peft.__version__)" >> $LOG 2>&1 || fail venv-tf5-cek
fi
MERGE_TF5=0; if [ -x $LIT_DATA/venv_tf5/bin/python ] && $LIT_DATA/venv_tf5/bin/python -c "import peft, transformers, safetensors" 2>/dev/null; then PYM=$LIT_DATA/venv_tf5/bin/python; MERGE_TF5=1; fi
ATTN_MERGE=sdpa; $PYM -c "import flash_attn" 2>/dev/null && ATTN_MERGE=flash_attention_2
say "python merge: $PYM ($($PYM -c 'import transformers,peft; print(transformers.__version__, peft.__version__)')) attn_merge=$ATTN_MERGE"
# 17 Sep (goal ≤0,2175): SOUP = daftar adapter s3 dipisah "__" → tiap bahan diunduh + gerbang ukuran r64 → latih/80_soup_lora_cat.py (uniform soup via CAT,
#   gerbang numerik ΔW di skrip) → ADAPTER = hasil soup. SOUP kosong = perilaku lama persis (satu ADAPTER). Wajib MGNAME unik bila SOUP dipakai.
SOUP="${SOUP:-}"; SOUP_EXP=0; SZ0=""
# 17 Sep 21:10 (uji anggota independen): ZEROSHOT=1 → tanpa adapter/merge, dump model DASAR ($M). Bukti pendorong: Whisper zero-shot lemah hampir lolos
#   ROVER (−0,39) sedangkan Whisper FT kuat gagal (−0,15) → fine-tune pada data kita yang membuat galat berkorelasi. MGNAME wajib "zeroshot".
ZEROSHOT="${ZEROSHOT:-0}"
if [ "$ZEROSHOT" = 1 ]; then
  [ "$MGNAME" = zeroshot ] || fail "ZEROSHOT butuh MGNAME=zeroshot"; [ -z "$SOUP" ] || fail "ZEROSHOT dan SOUP tak boleh bersama"
  MG=$M; say "ZERO-SHOT: model dasar $MG tanpa adapter"; echo '{"zeroshot": true}' > $OUT/adapter_config.json
elif [ -n "$SOUP" ]; then
  [ "$MGNAME" != run2 ] || fail "SOUP butuh MGNAME unik (bukan run2)"
  BAHAN=(); i=0
  for s in ${SOUP//__/ }; do
    [[ "$s" == s3://* || "$s" == "$LIT_STORE"/* ]] || fail "bahan soup bukan s3: $s"
    d=$LIT_DATA/soup_bahan_${MGNAME}_$i; rm -rf "${d:?}"; mkdir -p $d; lit_s3 sync "$s" $d $REG --only-show-errors || fail "soup-unduh-$i"
    [ -f "$d/adapter_model.safetensors" ] && [ -f "$d/adapter_config.json" ] || fail "bahan soup $i tidak utuh: $s"
    SZ=$(stat -c %s "$d/adapter_model.safetensors")
    # 29 Sep (soup B+D+E, audit vonis §4.1): bahan boleh adapter EXPERTS (target_parameters; 1.535.221.776 B resep inti B) → skrip 82 (CAT per expert, tata letak diuji di peft terpasang)
    if python3 -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if (c.get('target_parameters') or []) else 1)" "$d/adapter_config.json"; then SOUP_EXP=1; [ -z "${SZ0:-}" ] && SZ0=$SZ; [ "$SZ" = "$SZ0" ] && [ "$SZ" -ge 1535221776 ] || fail "bahan soup experts $i ukuran $SZ ≠ bahan-0 $SZ0 atau < 1535221776 ($s)"   # 29 Sep: bahan boleh adapter s2 di atas soup (r192, 3×); syarat = semua bahan berukuran sama
    else [ "$SZ" = 276903344 ] || fail "bahan soup $i ukuran $SZ ≠ 276903344 ($s)"; fi
    say "bahan soup $i: $s ($SZ B)"; BAHAN+=("$d"); i=$((i+1))
  done
  [ "${#BAHAN[@]}" -ge 2 ] || fail "soup butuh ≥2 bahan (dapat ${#BAHAN[@]})"
  rm -rf "${LIT_DATA:?}"/adapter_$MGNAME
  if [ "${SOUP_EXP:-0}" = 1 ]; then [ "$MERGE_TF5" = 1 ] || fail "soup-experts-butuh-venv_tf5 (BUAT_TF5=1)"
    $PYM $JOB/latih/82_soup_lora_cat_experts.py --out $LIT_DATA/adapter_$MGNAME "${BAHAN[@]}" >> $LOG 2>&1 || fail soup
  else $PYM $JOB/latih/80_soup_lora_cat.py --out $LIT_DATA/adapter_$MGNAME "${BAHAN[@]}" >> $LOG 2>&1 || fail soup; fi
  grep -q "SOUP-OK $LIT_DATA/adapter_$MGNAME" $LOG || fail soup-tanpa-ok
  cp $LIT_DATA/adapter_$MGNAME/soup_info.json $OUT/; ADAPTER=$LIT_DATA/adapter_$MGNAME
  [ -f "$ADAPTER/adapter_model.safetensors" ] && [ -f "$ADAPTER/adapter_config.json" ] || fail "adapter soup tidak utuh"
  say "adapter SOUP ${#BAHAN[@]} bahan: $ADAPTER ($(du -sh $ADAPTER | cut -f1))"; cp "$ADAPTER"/adapter_config.json $OUT/
  # adapter soup = artefak paket (INIT_ADAPTER tahap-2) → B2 SEBELUM dump; verifikasi ukuran B2 = lokal (aturan: penting ke B2 saat jadi)
  lit_s3 sync $LIT_DATA/adapter_$MGNAME "$OUTS3/adapter_$MGNAME" $REG --only-show-errors || fail soup-s3
  SZL=$(stat -c %s $LIT_DATA/adapter_$MGNAME/adapter_model.safetensors); lit_s3 ls "$OUTS3/adapter_$MGNAME/adapter_model.safetensors" $REG | grep -q " $SZL " || fail soup-s3-ukuran
  say "adapter soup di B2: $OUTS3/adapter_$MGNAME ($SZL B)"
else
if [[ "$ADAPTER" == s3://* || "$ADAPTER" == "$LIT_STORE"/* ]]; then rm -rf "${LIT_DATA:?}"/adapter_$MGNAME; mkdir -p $LIT_DATA/adapter_$MGNAME; lit_s3 sync "$ADAPTER" $LIT_DATA/adapter_$MGNAME $REG --only-show-errors || fail adapter-s3; ADAPTER=$LIT_DATA/adapter_$MGNAME; fi
[ -f "$ADAPTER/adapter_model.safetensors" ] && [ -f "$ADAPTER/adapter_config.json" ] || fail "adapter tidak utuh: $ADAPTER"
SZ=$(stat -c %s "$ADAPTER/adapter_model.safetensors")
# 22 Sep 23:23 (1430n2 FAIL): adapter LoRA EXPERTS (target_parameters) ≈1,5 GB ≠ ukuran atensi-saja → gerbang ukuran persis hanya utk atensi-saja;
#   adapter experts dibuka isinya: WAJIB memuat kunci experts + kunci atensi (ada ≠ utuh).
# 23 Sep 2026 (insiden 2340n2, ±$0,1): grep di atas juga cocok pada adapter ATENSI-SAJA yang confignya menulis
# "target_parameters": [] (peft baru selalu menulis kunci itu) → gerbang menuntut kunci experts yang memang TIDAK ADA.
# Sekarang dibaca sebagai JSON: cabang experts hanya dipakai bila daftarnya BENAR-BENAR berisi.
# SATU SUMBER KEBENARAN (23 Sep, insiden 2340n2 & 0040n2): "apakah ini adapter EXPERTS" dihitung SEKALI ke $IS_EXPERTS
# dan dipakai di semua gerbang. Sebelumnya tiap gerbang meng-grep sendiri dan dua-duanya salah pada adapter atensi-saja.
IS_EXPERTS=0; python3 -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if (c.get('target_parameters') or []) else 1)" "$ADAPTER/adapter_config.json" && IS_EXPERTS=1
say "jenis adapter: $([ "$IS_EXPERTS" = 1 ] && echo EXPERTS || echo ATENSI-SAJA)"
if [ "$IS_EXPERTS" = 1 ]; then
  python3 - "$ADAPTER/adapter_model.safetensors" <<'PYX' || fail "adapter experts tak utuh ($SZ bita)"
import json, struct, sys
f = open(sys.argv[1], 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); k = [x for x in h if x != '__metadata__']
ne = sum('experts' in x for x in k); na = sum('self_attn' in x for x in k); print(f'adapter experts: {len(k)} tensor (experts {ne}, atensi {na})')
assert ne > 0 and na > 0
PYX
  say "adapter LoRA experts $SZ bita (isi diperiksa)"
else [ "$SZ" = 276903344 ] || fail "adapter ukuran $SZ ≠ 276903344 (LoRA r64 Omni, B2 15 Sep)"; fi
say "adapter: $ADAPTER ($(du -sh $ADAPTER | cut -f1))"; cp "$ADAPTER"/adapter_config.json $OUT/
fi
# hitung ULANG dari $ADAPTER FINAL (mencakup jalur SOUP juga, bukan hanya jalur adapter tunggal) — jangan biarkan
# gerbang merge bergantung pada nilai yang mungkin tak pernah di-set: default senyap = kelas kegagalan yang kita larang.
IS_EXPERTS=0
[ -n "${ADAPTER:-}" ] && [ -f "$ADAPTER/adapter_config.json" ] && python3 -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if (c.get('target_parameters') or []) else 1)" "$ADAPTER/adapter_config.json" && IS_EXPERTS=1
say "jenis adapter final: $([ "$IS_EXPERTS" = 1 ] && echo EXPERTS || echo ATENSI-SAJA/tanpa-adapter)"
if [ "$ZEROSHOT" = 1 ]; then say "ZERO-SHOT: merge dilewati"; elif [ -f $MG/.complete ]; then say "skip-done: gabungan $MG sudah ada"; else
  rm -rf "${MG:?}"; mkdir -p $MG
  if [ "$IS_EXPERTS" = 1 ] && [ "$MERGE_TF5" != 1 ]; then fail "adapter-experts-butuh-venv_tf5"; fi
  $PYM - "$M" "$ADAPTER" "$MG" "$ATTN_MERGE" "${LORA_SKALA:-1}" <<'PY' >> $LOG 2>&1 || fail merge
import torch, sys, os, json, time
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from peft import PeftModel
from safetensors import safe_open
M, AD, OUT, ATTN = sys.argv[1:5]; SK = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0; t = time.time()   # 22 Sep WiSE-FT: SK<1 = lora_B × SK (interpolasi ke zero-shot)
proc = Qwen3OmniMoeProcessor.from_pretrained(M)
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(M, dtype=torch.bfloat16, device_map='cuda', enable_audio_output=False, attn_implementation=ATTN)
with safe_open(os.path.join(AD, 'adapter_model.safetensors'), 'pt') as f: kunci = list(f.keys())
assert any('lora_' in k for k in kunci), 'adapter tanpa lora_*'
penuh = any('.thinker.' in k for k in kunci[:50]); pm = PeftModel.from_pretrained(model if penuh else model.thinker, AD)
if SK != 1.0:
    nB = 0
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if 'lora_B' in n: p.mul_(SK); nB += 1
    assert nB > 0, 'WISE-FT: tidak ada lora_B'; print(f'WISE-FT: lora_B x {SK} pada {nB} tensor', flush=True)
if penuh: model = pm.merge_and_unload(); tempat = 'model penuh'
else: model.thinker = pm.merge_and_unload(); tempat = 'thinker'
print(f'MERGE: {len(kunci)} tensor adapter → {tempat}; muat+gabung {time.time()-t:.0f} dtk', flush=True)
assert not any('lora_' in n for n, _ in model.named_parameters()), 'masih ada parameter lora_ setelah merge'
model.save_pretrained(OUT, safe_serialization=True, max_shard_size='5GB'); proc.save_pretrained(OUT)
idx = json.load(open(os.path.join(OUT, 'model.safetensors.index.json'))); ks = list(idx['weight_map'].keys())
salah = [k for k in ks if not k.startswith('thinker.')]; print(f'MERGE simpan: {len(ks)} kunci, bukan-thinker {len(salah)} {salah[:3]}', flush=True)
assert ks and not salah, 'kunci tidak berawalan thinker. → vLLM tidak akan memuat'
print('MERGE selesai', round(time.time() - t), 'dtk', flush=True)
PY
  touch $MG/.complete
fi
say "normalisasi berkas non-bobot $MG ← $M (1800ev: format 5.x gagal di 4.57.6; di sini merge sudah 4.57.6, tetap disamakan)"
[ "$ZEROSHOT" = 1 ] || for f in $M/*; do b=$(basename $f); case "$b" in *.safetensors|model.safetensors.index.json) ;; *) [ -f "$f" ] && cp -f "$f" $MG/$b ;; esac; done
python -c "
from transformers import AutoProcessor, AutoConfig; c=AutoConfig.from_pretrained('$MG'); p=AutoProcessor.from_pretrained('$MG'); print('GERBANG gabungan OK:', type(p).__name__, c.architectures)" >> $LOG 2>&1 || fail gabungan-prosesor
export MAX_JOBS="${MAX_JOBS:-6}" FLASHINFER_NVCC_THREADS=1 VLLM_CACHE_ROOT=$LIT_DATA/cache/vllm FLASHINFER_WORKSPACE_BASE=$LIT_DATA/cache/flashinfer TORCHINDUCTOR_CACHE_DIR=$LIT_DATA/cache/inductor TRITON_CACHE_DIR=$LIT_DATA/cache/triton
mkdir -p $LIT_DATA/cache; say "MAX_JOBS=$MAX_JOBS"
# --- SMOKE 3 klip (n_samp 2) lalu FULL 372 (n_samp $NSAMP) ---
say SMOKE; rm -rf "${OUT:?}"/smoke; mkdir -p $OUT/smoke
python $JOB/uji_omni_vllm.py --model $MG --dev $DEVM --out $OUT/smoke --limit 3 --chunk 3 --max_num_seqs "$MAXSEQ" --varian "$VARIAN" --n_samp 2 --temp "$TEMP" --segmen "${SEGMEN:-0}" >> $LOG 2>&1 || fail smoke-rc   # 19 Sep: segmen sama dgn FULL (instr_u per unit)
python -c "
import json; e=json.load(open('$OUT/smoke/eval_vllm.json')); assert e['n']==3 and e['hyp_kosong']<3 and e['klip_dgn_samp']==3, e
d=[json.loads(l) for l in open('$OUT/smoke/hyp_vllm.jsonl')]; assert all(len(x['samp'])==2 and any(s['t'] for s in x['samp']) for x in d), d[0]
print('smoke OK', e['wer_resmi'], 'greedy', e['sec_per_klip'], 'samp', e['sec_samp_per_klip'])" >> $LOG 2>&1 || fail smoke-isi
# 18 Sep TTA: SPEEDS="0.9__1.1" → setelah smoke, dump GREEDY dev per laju (speed perturbation) ke $OUT/speed_<s>; dump utama DILEWATI bila NSAMP=0
SPEEDS="${SPEEDS:-}"
for SPD in ${SPEEDS//__/ }; do
  say "TTA greedy speed=$SPD"; mkdir -p $OUT/speed_$SPD
  python $JOB/uji_omni_vllm.py --model $MG --dev $DEVM --out $OUT/speed_$SPD --chunk 32 --max_num_seqs "$MAXSEQ" --varian jvid --n_samp 0 --speed "$SPD" >> $LOG 2>&1 || fail "tta-$SPD-rc"
  NT=$(python -c "import json; print(json.load(open('$OUT/speed_$SPD/eval_vllm.json'))['n'])"); [ "$NT" -ge 372 ] || fail "tta-$SPD hanya $NT"
  say "TTA $SPD: $(python -c "import json; e=json.load(open('$OUT/speed_$SPD/eval_vllm.json')); print('wer_resmi', round(e['wer_resmi'],4), 'sec/klip', e['sec_per_klip'])")"
done
if [ -n "$SPEEDS" ] && [ "$NSAMP" = 0 ]; then
  kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
  RT=$(grep -a "TTA .*wer_resmi" $LOG | tr '\n' ' ' | cut -c1-300)
  echo "n=372 tta $RT runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/NBEST_OMNI_DONE-$RUNID" $REG || fail s3-marker
  say "DONE n=372 tta"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
fi
say "FULL max_num_seqs=$MAXSEQ n_samp=$NSAMP temp=$TEMP"
PREFIX="${PREFIX:-}"; PREFIX="${PREFIX//__/ }"   # 28 Sep: awalan paksa balasan (tuas tag Jawa Omni lewat LATIH), mis. "language__Javanese<asr_text>"; kosong = lama persis
[ -n "$PREFIX" ] && say "PREFIX balasan: '$PREFIX'"
[ "${BUANG_TAG:-0}" = 1 ] && say "BUANG_TAG=1: awalan language X<asr_text> dibuang dari keluaran (v23-T tahap-1 menulis tag sendiri)"
python $JOB/uji_omni_vllm.py --model $MG --dev $DEVM --out $OUT --chunk 32 --max_num_seqs "$MAXSEQ" --varian "$VARIAN" --n_samp "$NSAMP" --temp "$TEMP" --seed_samp "$SEED_SAMP" --segmen "${SEGMEN:-0}" --prefix "$PREFIX" $([ "${BUANG_TAG:-0}" = 1 ] && echo --buang_tag) >> $LOG 2>&1 || fail full-rc   # SEGMEN=28 → per unit = jalur paket
N=$(python -c "import json; print(json.load(open('$OUT/eval_vllm.json'))['n'])"); [ "$N" -ge "$NMIN" ] || fail "hasil hanya $N klip (< $NMIN)"
if [ "$NSAMP" -gt 0 ]; then NS=$(python -c "import json; print(json.load(open('$OUT/eval_vllm.json'))['klip_dgn_samp'])"); [ "$NS" -ge "$NMIN" ] || fail "sampel hanya $NS klip"; fi
RINGKAS=$(python -c "
import json; e=json.load(open('$OUT/eval_vllm.json')); print(f\"wer_greedy={e['wer_resmi']:.4f} sec_greedy={e['sec_per_klip']} sec_samp={e['sec_samp_per_klip']} n_samp={e['n_samp']} temp={e['temp']} sec_muat={e['sec_muat']}\")")
[ "$ZEROSHOT" = 1 ] || rm -rf "${MG:?}"   # gabungan bisa dibuat ulang dari adapter di B2; hemat volume (ZEROSHOT: $MG = model dasar, JANGAN dihapus)
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$N $RINGKAS runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/NBEST_OMNI_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N $RINGKAS"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
