#!/bin/bash
# EVAL-OMNI-VLLM-LORA — gabungkan adapter LoRA Omni ke thinker, simpan checkpoint layout PENUH (kunci thinker.*), lalu eval dev 372 lewat vLLM 0.23
# (= runtime juri) → angka WER & laju yang SAMA dengan yang akan dilihat juri. Jalur zip 30B: main.py memuat dir gabungan ini dgn vLLM.
# HIPOTESIS (13 Sep 21:10): WER vLLM ≈ WER eval HF adapter (|Δ| ≤0,5 poin; 1330vl: vLLM 0,2355 vs HF 0,2404 pada model dasar); laju ≤0,3 dtk/klip.
# VONIS: |Δ| ≤0,5 & laju ≤0,3 → dir gabungan SAH utk kemasan; Δ >0,5 → selidiki (kunci/merge), jangan kemas.
# Volume lit-v2-omni30h (venv_tf5 utk merge; venv_vllm dipasang di sini bila belum ada; model asli $LIT_DATA/models/omni30; wav dev). DISK: gabungan ±60 GB
#   → wajib sisa ≥70 GB; dir gabungan DIHAPUS sesudah DONE kecuali KEEP=1 (bisa dibuat ulang dari adapter kecil yang ada di B2).
# Env: RUNID (wajib), ADAPTER (dir lokal $LIT_DATA/train/omni_tf5_<runid>/full/final atau s3://…/adapter_final), MAXSEQ (16), KEEP (0), ATTN_MERGE (sdpa).
# Marker EVAL_OMNIVLLM_DONE/FAIL-<RUNID> (DONE bawa n= + wer + laju). Resume: dir gabungan yang sudah .complete dilewati; eval per potongan (uji_omni_vllm.py).
# DOKCEK: uji_omni30.py --adapter (kunci NeMo 'thinker.' → model penuh, kunci 70_sft_omni → model.thinker; peft merge_and_unload); transformers
#   save_pretrained(safe_serialization) menulis model.safetensors.index.json → diverifikasi semua kunci berawalan thinker. (kelas penuh dimuat
#   enable_audio_output=False → tanpa talker/code2wav; vLLM 0.23 registry Qwen3OmniMoeForConditionalGeneration = thinker → kunci talker tak dibutuhkan;
#   isu LlamaFactory #10345: checkpoint thinker-only berkunci 'model.layers.' TIDAK bisa dimuat vLLM → karena itu kita simpan dari kelas PENUH).
#   uji_omni_vllm.sh (13 Sep): venv_vllm vllm==0.23.0 + transformers 4.57.6; MAX_JOBS=6 (FlashInfer JIT); skip_mm_profiling (bug cu_seqlens).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; ADAPTER="${ADAPTER:?ADAPTER wajib}"; MAXSEQ="${MAXSEQ:-16}"; KEEP="${KEEP:-0}"; ATTN_MERGE="${ATTN_MERGE:-sdpa}"
NAME=eval_omni_vllm_lora; S3=$LIT_STORE/lomba/v2; S3L=$LIT_STORE/lomba
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out/eval_omni_vllm_lora_$RUNID; M=$LIT_DATA/models/omni30; MG=$LIT_DATA/models/omni30_lora_$RUNID
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/EVAL_OMNIVLLM_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
mkdir -p $OUT $LIT_DATA/out
# 2300ev FAIL disk 63G<70G: cache JIT + sisa gabungan lama → bersihkan dulu.
rm -rf "${LIT_DATA:?}"/models/omni30_lora_* "${LIT_DATA:?}"/adapter_2* "${LIT_DATA:?}"/raw 2>/dev/null
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); say "sisa disk sesudah bersih-bersih: ${AVAIL}G"; NEED=70; [ -f $M/config.json ] || NEED=$((NEED+70))   # 24 Sep (K4): ambang DINAMIS dari isi volume — gabungan ±60 GB selalu dibuat ulang (baris di atas menghapusnya); +70 GB bila model dasar belum ada
[ "$AVAIL" -ge "$NEED" ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<${NEED}G (gabungan ±60 GB$([ -f $M/config.json ] || echo " + model dasar ±66 GB"))"
say "volume $LIT_DATA, sisa ${AVAIL}G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; lit_need ffmpeg; lit_need_pyh   # system packages are checked, not installed

nvidia-smi -L || fail deps-gpu; [ -f $M/config.json ] || fail model-asli
# python utk MERGE: venv_tf5 (transformers 5.8.1) bila ada; kalau tidak (volume omni30v hanya punya venv_vllm: transformers 4.57.6) → venv_merge =
#   salinan venv_vllm + peft (uji_omni30.py --adapter di 4.57.6 sudah terbukti menggabung adapter ke thinker). Pilihan dicetak, bukan senyap.
if [ -x $LIT_DATA/venv_tf5/bin/python ]; then PYM=$LIT_DATA/venv_tf5/bin/python; else
  [ -x $LIT_DATA/venv_vllm/bin/python ] || fail "tak ada venv_tf5 maupun venv_vllm utk merge"
  if ! $LIT_DATA/venv_merge/bin/python -c "import peft, transformers, safetensors; from transformers import Qwen3OmniMoeForConditionalGeneration" 2>/dev/null; then
    say "venv_merge = salinan venv_vllm + peft"; rm -rf "${LIT_DATA:?}"/venv_merge; cp -a $LIT_DATA/venv_vllm $LIT_DATA/venv_merge && $LIT_DATA/venv_merge/bin/python -m pip install -q peft safetensors || fail pip-merge; fi
  PYM=$LIT_DATA/venv_merge/bin/python; fi
say "python merge: $PYM ($($PYM -c 'import transformers,peft; print(transformers.__version__, peft.__version__)'))"
# --- adapter: lokal atau dari B2 ---
if [[ "$ADAPTER" == s3://* || "$ADAPTER" == "$LIT_STORE"/* ]]; then mkdir -p $LIT_DATA/adapter_$RUNID; lit_s3 sync "$ADAPTER" $LIT_DATA/adapter_$RUNID $REG --only-show-errors || fail adapter-s3; ADAPTER=$LIT_DATA/adapter_$RUNID; fi
[ -f "$ADAPTER/adapter_model.safetensors" ] && [ -f "$ADAPTER/adapter_config.json" ] || fail "adapter tidak utuh: $ADAPTER"
say "adapter: $ADAPTER ($(du -sh $ADAPTER | cut -f1))"; cp "$ADAPTER"/adapter_config.json $OUT/
# --- MERGE (venv_tf5) → checkpoint layout penuh, kunci thinker.* ---
if [ -f $MG/.complete ]; then say "skip-done: gabungan $MG sudah ada"; else
  rm -rf "${MG:?}"; mkdir -p $MG
  $PYM - "$M" "$ADAPTER" "$MG" "$ATTN_MERGE" <<'PY' >> $LOG 2>&1 || fail merge
import torch, sys, os, json, time
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from peft import PeftModel
from safetensors import safe_open
M, AD, OUT, ATTN = sys.argv[1:5]; t = time.time()
proc = Qwen3OmniMoeProcessor.from_pretrained(M)
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(M, dtype=torch.bfloat16, device_map='cuda', enable_audio_output=False, attn_implementation=ATTN)
with safe_open(os.path.join(AD, 'adapter_model.safetensors'), 'pt') as f: kunci = list(f.keys())
assert any('lora_' in k for k in kunci), 'adapter tanpa lora_*'
if any('.thinker.' in k for k in kunci[:50]): pm = PeftModel.from_pretrained(model, AD); model = pm.merge_and_unload(); tempat = 'model penuh'
else: pm = PeftModel.from_pretrained(model.thinker, AD); model.thinker = pm.merge_and_unload(); tempat = 'thinker'
print(f'MERGE: {len(kunci)} tensor adapter → {tempat}; muat+gabung {time.time()-t:.0f} dtk', flush=True)
assert not any('lora_' in n for n, _ in model.named_parameters()), 'masih ada parameter lora_ setelah merge'
model.save_pretrained(OUT, safe_serialization=True, max_shard_size='5GB'); proc.save_pretrained(OUT)
idx = json.load(open(os.path.join(OUT, 'model.safetensors.index.json'))); ks = list(idx['weight_map'].keys())
salah = [k for k in ks if not k.startswith('thinker.')]; print(f'MERGE simpan: {len(ks)} kunci, contoh {ks[:2]}, bukan-thinker {len(salah)} {salah[:3]}', flush=True)
assert ks and not salah, 'kunci tidak berawalan thinker. → vLLM tidak akan memuat'
print('MERGE selesai', round(time.time() - t), 'dtk', flush=True)
PY
  touch $MG/.complete
fi
say "gabungan: $(du -sh $MG | cut -f1) sisa disk $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G"
# 1800ev FAIL smoke: merge di venv_tf5 (transformers 5.8.1) menyimpan tokenizer/processor format 5.x → 4.57.6 (vLLM/juri) gagal "Qwen2TokenizerFast has no attribute image_token".
#   Normalisasi: semua berkas NON-bobot (config/tokenizer/processor/chat_template) diambil dari model asli $M (format yang terbukti dimuat 4.57.6 + vLLM); bobot+index tetap hasil merge. Beda config dicetak.
say "normalisasi berkas non-bobot $MG ← $M"; diff <(python3 -m json.tool $M/config.json) <(python3 -m json.tool $MG/config.json) | head -30 >> $LOG
for f in $M/*; do b=$(basename $f); case "$b" in *.safetensors|model.safetensors.index.json) ;; *) [ -f "$f" ] && cp -f "$f" $MG/$b ;; esac; done
ls $MG >> $LOG
# --- venv_vllm (blok uji_omni_vllm.sh) ---
cek_venv(){ $LIT_DATA/venv_vllm/bin/python -c "import torch, torchvision, transformers, vllm, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; assert vllm.__version__.startswith('0.23'), vllm.__version__; print('deps ok torch', torch.__version__, 'vllm', vllm.__version__, 'transformers', transformers.__version__)"; }
if ! cek_venv; then
  say "venv_vllm belum sah → pasang (vllm==0.23.0)"; rm -rf "${LIT_DATA:?}"/venv_vllm; lit_venv $LIT_DATA/venv_vllm && $LIT_DATA/venv_vllm/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_vllm/bin/pip install -q "vllm==0.23.0" && $LIT_DATA/venv_vllm/bin/pip install -q "transformers==4.57.6" soundfile librosa huggingface_hub || fail pip
  cek_venv || fail deps-versi
fi
export PATH=$LIT_DATA/venv_vllm/bin:$PATH; export HF_HOME=$LIT_DATA/hf; python -m pip freeze > $OUT/freeze-vllm.txt
python -c "
from transformers import AutoProcessor, AutoConfig; c=AutoConfig.from_pretrained('$MG'); p=AutoProcessor.from_pretrained('$MG'); print('GERBANG gabungan OK:', type(p).__name__, c.architectures)" >> $LOG 2>&1 || fail gabungan-prosesor
export MAX_JOBS="${MAX_JOBS:-6}" FLASHINFER_NVCC_THREADS=1 VLLM_CACHE_ROOT=$LIT_DATA/cache/vllm FLASHINFER_WORKSPACE_BASE=$LIT_DATA/cache/flashinfer TORCHINDUCTOR_CACHE_DIR=$LIT_DATA/cache/inductor TRITON_CACHE_DIR=$LIT_DATA/cache/triton
mkdir -p $LIT_DATA/cache; say "MAX_JOBS=$MAX_JOBS"
lit_s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev-jsonl; [ "$(ls $LIT_DATA/wav/dev 2>/dev/null | wc -l)" -ge 372 ] || fail wav-dev
# --- SMOKE 3 klip lalu FULL 372 (uji_omni_vllm.py: resume per potongan, DENYUT per potongan) ---
say SMOKE; rm -rf "${OUT:?}"/smoke; mkdir -p $OUT/smoke
python $JOB/uji_omni_vllm.py --model $MG --dev $OUT/dev_all.jsonl --out $OUT/smoke --limit 3 --chunk 3 --max_num_seqs "$MAXSEQ" --varian jvid >> $LOG 2>&1 || fail smoke-rc
python -c "import json; e=json.load(open('$OUT/smoke/eval_vllm.json')); assert e['n']==3 and e['hyp_kosong']<3, e; print('smoke OK', e['wer_resmi'], e['sec_per_klip'])" >> $LOG 2>&1 || fail smoke-isi
say "FULL max_num_seqs=$MAXSEQ varian jvid"
python $JOB/uji_omni_vllm.py --model $MG --dev $OUT/dev_all.jsonl --out $OUT --chunk 64 --max_num_seqs "$MAXSEQ" --varian jvid >> $LOG 2>&1 || fail full-rc
N=$(python -c "import json; print(json.load(open('$OUT/eval_vllm.json'))['n'])"); [ "$N" -ge 300 ] || fail "hasil hanya $N klip"
RINGKAS=$(python -c "
import json; e=json.load(open('$OUT/eval_vllm.json')); print(f\"wer_jvid={e['wer_resmi']:.4f} wer_polos={e['wer_polos']:.4f} sec_per_klip={e['sec_per_klip']} sec_muat={e['sec_muat']} maxseq={e['max_num_seqs']}\")")
# 14 Sep (v11): KEMAS=1 → zip submisi Omni: main.py (=kemas/main_omni.py) + lib_segmen.py + lib_teks.py + LICENSE + assets/model (dir gabungan, simpan tanpa kompresi) → B2
KEMAS="${KEMAS:-0}"
if [ "$KEMAS" = 1 ]; then
  lit_need zip unzip   # system packages are checked, not installed
  AVZ=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVZ" -ge 70 ] || fail=disk fail "disk $LIT_DATA ${AVZ}G<70G utk zip 60 GB"
  K=$LIT_DATA/kemas_omni/$RUNID; rm -rf "${K:?}"; mkdir -p $K/src/assets
  cp $JOB/kemas/main_omni.py $K/src/main.py; cp $JOB/kemas/lib_segmen.py $K/src/lib_segmen.py; cp $JOB/latih/lib_teks.py $K/src/lib_teks.py
  [ -f $JOB/kemas/LICENSE ] || fail license-hilang; cp $JOB/kemas/LICENSE $K/src/LICENSE
  ln -s $MG $K/src/assets/model
  say "KEMAS zip Omni (store, ikuti symlink): $(du -sh $MG | cut -f1)"
  ( cd $K/src && zip -q -0 -r $K/submission_v2.zip main.py lib_segmen.py lib_teks.py LICENSE assets ) || fail zip
  unzip -l $K/submission_v2.zip | tail -1 | tee -a $OUT/kemas.txt; unzip -p $K/submission_v2.zip LICENSE | grep -q "Mozilla Public License Version 2.0" || fail zip-license
  unzip -l $K/submission_v2.zip | grep -q "assets/model/config.json" || fail zip-model
  sha256sum $K/submission_v2.zip | tee -a $OUT/kemas.txt; ls -l $K/submission_v2.zip | tee -a $OUT/kemas.txt
  say "unggah zip ke B2"; lit_s3 cp $K/submission_v2.zip "$OUTS3/submission_v2.zip" $REG --only-show-errors || fail s3-zip
  say "zip di B2: $OUTS3/submission_v2.zip"; rm -rf "${K:?}"
fi
[ "$KEEP" = 1 ] || { say "hapus gabungan $MG (KEEP=0)"; rm -rf "${MG:?}"; }
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$N $RINGKAS kemas=$KEMAS adapter=$ADAPTER runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/EVAL_OMNIVLLM_DONE-$RUNID" $REG || fail s3-marker   # DONE bawa n= + wer
say "DONE n=$N $RINGKAS"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
