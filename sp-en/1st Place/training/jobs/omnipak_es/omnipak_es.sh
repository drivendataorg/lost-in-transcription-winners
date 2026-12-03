#!/bin/bash
# OMNIPAK-ES (24 Sep 2026) — bangun model Omni UNTUK PAKET: merge adapter lengan B → FP8 → uji dev lewat JALUR PAKET (vLLM runtime juri) → B2.
# Perintah user: "kamu lanjut otonom … berusaha sekuat tenaga untuk menang" + "ukuran paket abaikan saja, kita perlu menguji halaman submisi".
# HIPOTESIS: adapter lengan B (omni_es 1658oB: inti 9,11; kolam Δk8 −0,48; bootstrap Δ −0,76 CI [−1,23, −0,31]) bertahan setelah merge + FP8_DYNAMIC
#   dan didekode vLLM 0.23 (runtime juri) — jv: FP8 vs bf16 identik 6 desimal di paket v13; vLLM ≈ HF. RAMALAN: FP8-vLLM 8,9–9,5.
# GERBANG PRA-DAFTAR (nilai_fp8.py): FP8-vLLM ≤ HF 9,11 + 0,40 · kosong ≤2 · loop-sisa ≤3 ⇒ LAYAK KEMAS. Gagal ⇒ jangan kemas.
# DOKCEK — SEMUA SALINAN jalur jv yang terbukti (lomba-transkripsi/v2/jobs):
#   merge = eval_omni_vllm_lora.sh blok MERGE (Qwen3OmniMoeForConditionalGeneration enable_audio_output=False → PeftModel.merge_and_unload →
#     save_pretrained 5GB shard; gerbang: 0 parameter lora_, semua kunci berawalan thinker.) + NORMALISASI berkas non-bobot dari model ASLI
#     (insiden jv 1800ev: tokenizer format 5.x gagal di 4.57.6). Merge adapter EXPERTS wajib di transformers 5.x (venv_omni 5.8.1 + peft ≥0,21 —
#     venv yang sama yang melatih adapter ini); di 4.57.6 tensor experts fused 3D tak ada (catatan jv 22 Sep).
#   FP8 = kemas/fp8_omni.py + fp8_smoke.py (llmcompressor 0.13.0, FP8_DYNAMIC tanpa kalibrasi, ignore audio_tower/visual/lm_head/gate MoE,
#     gerbang: quantization_config ada, expert ber-FP8, 0 kunci talker, ukuran < 75 %). CPU + RAM besar → tipe 2×RTX PRO (180 GB RAM; the original VM also had a 64 GB swap file).
#   venv_vllm = eval_fp8.sh (vllm==0.23.0 lalu transformers==4.57.6); MAX_JOBS kecil + FLASHINFER_NVCC_THREADS=1 (JIT FlashInfer OOM jv).
#   dekode dev = kemas/tahap_omni.py (SALINAN PERSIS — yang diuji adalah kode paket itu sendiri).
# 1 Okt — MODE W4A16 (env SKEMA=W4A16; bawaan FP8_DYNAMIC = perilaku lama PERSIS): HIPOTESIS (ditulis SEBELUM jalan): Omni int4 grup-128 RTN (±17,8 GB, vs FP8 33,6)
#   menjaga mutu (gerbang nilai_fp8 sama: ≤ HF + 0,40) ⇒ DUA model Omni (A + kodek k2) muat zip ≤62 GB bersama pak16 (A+k2 FP8 di U19a: dev −0,08 tipis).
#   Tahap ini HANYA membangun & menilai satu model per run (dev sendiri); vonis kolam (A-W4 3 tempo + k2-W4) menyusul di omnitta_es + cpu_es.
# Env: RUNID (wajib), SKEMA (FP8_DYNAMIC|W4A16), AD_RUN (20260923T1658oB), SOUP (daftar RUNID omni_es, opsional), ACUAN_RUN. Marker OMNIPAK_ES_DONE/FAIL-<RUNID>. RESUME: .complete per tahap. SMOKE: fp8 mungil + dekode 3 klip.
set -u -o pipefail
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; NAME=omnipak_es; S3=$LIT_STORE/lomba/es
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME/$RUNID
AD_RUN="${AD_RUN:-20260923T1658oB}"; MO=$LIT_DATA/models/qwen3_omni30b; AD="${AD_DIR:-$LIT_DATA/train/omni_lora_$AD_RUN/final}"   # 1 Okt: AD_DIR = adapter di luar pola omni_es (GRPO-Omni: $LIT_DATA/out/grpo_omni/<R>/omni_lora); tanpa env = perilaku lama
# 25 Sep: SOUP = daftar RUNID omni_es dipisah koma ⇒ MODEL SOUP (rata ΔW LoRA k adapter: lora_B ×1/k lalu merge BERURUTAN — eksak krn ΔW linear di B).
#   ACUAN_RUN = run yang hyp HF-nya jadi acuan gerbang nilai_fp8 (bawaan AD_RUN). Tanpa SOUP = perilaku lama persis.
SOUP="${SOUP:-}"; ACUAN_RUN="${ACUAN_RUN:-$AD_RUN}"; [ -n "$SOUP" ] && AD_RUN=soup_$(echo "$SOUP" | md5sum | cut -c1-8)
SKEMA="${SKEMA:-FP8_DYNAMIC}"; export SKEMA; TQ=$([ "$SKEMA" = W4A16 ] && echo w4 || echo fp8)
MG=$LIT_DATA/omni_merged_$AD_RUN; FP=$LIT_DATA/omni_${TQ}_$AD_RUN; VO=$LIT_DATA/venv_omni; VF=$LIT_DATA/venv_fp8; VL=$LIT_DATA/venv_vllm
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/OMNIPAK_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
export PYTORCH_ALLOC_CONF=expandable_segments:True
lit_s3 ls "$MARK/OMNIPAK_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
mkdir -p $OUT; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) skema=$SKEMA ad_run=$AD_RUN RAM $(free -g | awk '/Mem:/{print $2}')G"
[ -f $MO/.ok ] && [ -x $VO/bin/python ] || fail "volume-tak-lengkap (model/venv_omni)"; [ -n "$SOUP" ] || [ -f $AD/adapter_model.safetensors ] || fail "adapter-tak-ada $AD"
# 1 Okt (1120w4a FAIL disk 60<100): model gabungan PARSIAL (tanpa .complete; merge gagal) dibuang SEBELUM gerbang — sebelumnya baru dibuang saat merge mulai.
[ -d $MG ] && [ ! -f $MG/.complete ] && { echo "[$(date -u +%H:%M:%S)] BERSIH gabungan parsial $(basename $MG) $(du -sh $MG | cut -f1)"; rm -rf "${MG:?}"; }
AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); PERLU=$([ "$TQ" = w4 ] && echo 85 || echo 110); [ -f $MG/.complete ] && PERLU=50; [ -f $FP/.complete ] && PERLU=20   # 1 Okt: W4 = gabungan 60 + int4 18 + venv_fp8 5 (+ margin); venv_vllm dipasang SESUDAH gabungan dibuang
# 24 Sep (1530pk FAIL disk 72G<110G): model GABUNGAN bf16 milik run LAIN (omni_merged_<RUNID lain>, ±60 GB) = turunan yang bisa dibuat ulang dari adapter
#   (adapter & FP8-nya di B2) ⇒ dibuang HANYA bila disk kurang. FP8, adapter, model dasar, venv TIDAK disentuh. Tiap penghapusan dicatat di log.
# 1 Okt (volume spg-gromni): titik simpan GRPO-Omni resume.pt* (±4,6 GB tiap) dibuang HANYA bila disk kurang DAN salinannya terbukti ada di B2 (grpo_omni/<R>/ckpt).
if [ "$AV" -lt $PERLU ]; then for f in $LIT_DATA/out/grpo_omni/*/resume.pt*; do [ -f "$f" ] || continue; R_=$(basename $(dirname $f)); b=$(basename $f); n=$([ "$b" = resume.pt ] && echo resume_l100.pt || echo resume_l75.pt)
  lit_s3 ls "$S3/v2/grpo_omni/$R_/ckpt/$n" $REG >/dev/null 2>&1 && { say "BERSIH $b ($R_; salinan B2 ada)"; rm -f "$f"; }; done; AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); fi
# 1 Okt (W4 berurutan di satu volume): hasil W4 run LAIN ($LIT_DATA/omni_w4_<AD>, sudah diunggah & dihitung NB=NF sebelum DONE) dibuang bila disk kurang DAN marker DONE run pembuatnya ada.
if [ "$AV" -lt $PERLU ]; then for d in $LIT_DATA/omni_w4_*; do [ -d "$d" ] && [ "$d" != "$FP" ] || continue; m=$(cat $d/.runid 2>/dev/null); [ -n "$m" ] && lit_s3 ls "$MARK/OMNIPAK_ES_DONE-$m" $REG >/dev/null 2>&1 && { say "BERSIH $(basename $d) (DONE $m; salinan B2)"; rm -rf "${d:?}"; }; done; AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); fi
# 1 Okt (1100w4a FAIL disk 108<110): audio sintetis DS-x hasil ekstrak ($LIT_DATA/synaudio/<R>, sumber tar di B2 synaudio_siap_<R>.tar) dibuang bila masih kurang.
if [ "$AV" -lt $PERLU ]; then for d in $LIT_DATA/synaudio/*/; do R_=$(basename $d); lit_s3 ls "$S3/synaudio_siap_$R_.tar" $REG >/dev/null 2>&1 && { say "BERSIH synaudio/$R_ $(du -sh $d | cut -f1) (tar B2 ada)"; rm -rf "${d:?}"; }; done; AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); fi
if [ "$AV" -lt $PERLU ]; then for d in $LIT_DATA/omni_merged_*; do [ -d "$d" ] && [ "$d" != "$MG" ] || continue; say "BERSIH gabungan lama $(basename $d) $(du -sh $d | cut -f1) (disk ${AV}G<${PERLU}G)"; rm -rf "${d:?}"; done; AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); fi
# 25 Sep (1800sp FAIL disk 87G<110G di FIN-03): tahap-2 pembersihan, HANYA bila masih kurang — salinan FP8 unduhan sampel_es (omni_fp8_sampel_*,
#   sumbernya di B2). Checkpoint latih TIDAK disentuh (perintah user 25 Sep: simpan 2 checkpoint terakhir tiap run utk antisipasi korup). Dicatat per item.
if [ "$AV" -lt $PERLU ]; then for d in $LIT_DATA/omni_fp8_sampel_*; do [ -d "$d" ] && [ "$d" != "$FP" ] || continue; say "BERSIH ${d#"$LIT_DATA"/} $(du -sh $d | cut -f1) (disk ${AV}G<${PERLU}G)"; rm -rf "${d:?}"; done; AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); say "disk setelah bersih ${AV}G"; fi
[ "$AV" -ge $PERLU ] || fail=disk fail "disk $LIT_DATA ${AV}G<${PERLU}G (gabungan 60 + fp8 31 + venv)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
lit_need_pyh; lit_need uv; lit_need gcc g++ make   # release: checks only, installs nothing
say "swap $(free -g | awk '/Swap/{print $2}')G"   # release: the swap file of the original VM is not created
META=$(find $LIT_DATA/dev -name metadata.tsv -print -quit); [ -n "$META" ] && [ "$(ls $LIT_DATA/devwav/*.wav | wc -l)" = 155 ] || fail devset-tak-utuh
lit_s3 cp "$S3/v2/omni_es/$ACUAN_RUN/out/hyp_dev_omni_lora.tsv" $OUT/hyp_hf.tsv $REG --only-show-errors || fail acuan-hf
[ "$(grep -c . $OUT/hyp_hf.tsv)" = 155 ] || fail acuan-hf-baris
# DENYUT latar (24 Sep, insiden teksg 1733ad: pengawas MATI-BISU membunuh job SEHAT yang diam >30 mnt): tahap panjang (merge, FP8 ±30 mnt,
#   dekode) menulis ke berkas sendiri, bukan job.out → cetak ekor berkas kerja terbaru tiap 5 mnt.
( while sleep 300; do F=$(ls -t $OUT/*.txt 2>/dev/null | head -1); say "DENYUT $(basename "${F:-none}") $(tail -c 120 "${F:-/dev/null}" 2>/dev/null | tr -d '\n' | tail -c 90)"; done ) & HB=$!
cd $JOB
# ---- 0. SOUP: unduh adapter dari B2 & skalakan lora_B ×1/k (ΔW_i/k); DAFTAR = urutan merge ----
DAFTAR_AD=$AD
if [ -n "$SOUP" ]; then
  K=$(echo "$SOUP" | tr "," "\n" | grep -c .); DAFTAR_AD=""; say "SOUP k=$K: $SOUP"
  for R in $(echo "$SOUP" | tr "," " "); do
    D=$LIT_DATA/soup/$R; mkdir -p $D; lit_s3 cp "$S3/v2/omni_es/$R/omni_lora/adapter_config.json" $D/ $REG --only-show-errors || fail "soup-cfg $R"
    [ -s $D/adapter_model.safetensors ] || lit_s3 cp "$S3/v2/omni_es/$R/omni_lora/adapter_model.safetensors" $D/ $REG --only-show-errors || fail "soup-ad $R"
    DS=$LIT_DATA/soup/${R}_skala$K; mkdir -p $DS; cp $D/adapter_config.json $DS/
    $VO/bin/python - $D $DS $K <<'PY' >> $LOG 2>&1 || fail "soup-skala $R"
import sys, torch
from safetensors.torch import load_file, save_file
src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3]); t = load_file(f"{src}/adapter_model.safetensors")
nb = 0
for n in list(t):
    if "lora_B" in n: t[n] = (t[n].float() / k).to(t[n].dtype); nb += 1
assert nb > 0, "tak ada lora_B"; save_file(t, f"{dst}/adapter_model.safetensors", metadata={"format": "pt"}); print(f"SKALA {src}: {nb} lora_B /{k}", flush=True)
PY
    DAFTAR_AD="$DAFTAR_AD $DS"
  done
fi
# ---- 1. MERGE (venv_omni: transformers 5.8.1, peft ≥0,21 — venv yang melatih adapter) ----
if [ ! -f $MG/.complete ] && [ ! -f $FP/.complete ]; then   # 1 Okt: W4 lengkap ⇒ gabungan (sudah dibuang) tak dibuat ulang saat RESUME
  say "MERGE adapter $AD_RUN ($(echo $DAFTAR_AD | wc -w) adapter)"; rm -rf "${MG:?}"; mkdir -p $MG
  $VO/bin/python - "$MO" "$MG" $DAFTAR_AD <<'PY' >> $LOG 2>&1 || fail merge
import torch, sys, os, json, time
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from peft import PeftModel
from safetensors import safe_open
M, OUT = sys.argv[1:3]; ADS = sys.argv[3:]; t = time.time()
proc = Qwen3OmniMoeProcessor.from_pretrained(M)
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(M, dtype=torch.bfloat16, device_map='cuda', enable_audio_output=False, attn_implementation='sdpa')
for AD in ADS:   # 25 Sep: satu adapter = perilaku lama; SOUP = merge BERURUTAN adapter berskala 1/k (jumlah ΔW_i/k)
    with safe_open(os.path.join(AD, 'adapter_model.safetensors'), 'pt') as f: kunci = list(f.keys())
    assert any('lora_' in k for k in kunci), 'adapter tanpa lora_*'
    nx = sum(1 for k in kunci if 'experts' in k); print(f'adapter {AD}: {len(kunci)} tensor, {nx} di experts', flush=True)
    assert nx > 0, 'adapter lengan B WAJIB punya tensor experts'
    if any('.thinker.' in k for k in kunci[:50]): pm = PeftModel.from_pretrained(model, AD); model = pm.merge_and_unload(); tempat = 'model penuh'
    else: pm = PeftModel.from_pretrained(model.thinker, AD); model.thinker = pm.merge_and_unload(); tempat = 'thinker'
    print(f'MERGE: {len(kunci)} tensor adapter → {tempat}; {time.time()-t:.0f} dtk', flush=True)
assert not any('lora_' in n for n, _ in model.named_parameters()), 'masih ada parameter lora_ setelah merge'
model.save_pretrained(OUT, safe_serialization=True, max_shard_size='5GB'); proc.save_pretrained(OUT)
idx = json.load(open(os.path.join(OUT, 'model.safetensors.index.json'))); ks = list(idx['weight_map'].keys())
salah = [k for k in ks if not k.startswith('thinker.')]; print(f'MERGE simpan: {len(ks)} kunci, bukan-thinker {len(salah)} {salah[:3]}', flush=True)
assert ks and not salah, 'kunci tidak berawalan thinker. → vLLM tidak akan memuat'
print('MERGE selesai', round(time.time() - t), 'dtk', flush=True)
PY
  say "normalisasi berkas non-bobot $MG ← model asli"
  for f in $MO/*; do b=$(basename $f); case "$b" in *.safetensors|model.safetensors.index.json|.ok) ;; *) [ -f "$f" ] && cp -f "$f" $MG/$b ;; esac; done
  touch $MG/.complete
fi
say "gabungan $(du -sh $MG | cut -f1) · disk sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G"
# ---- 2. FP8 (llmcompressor 0.13.0; smoke mungil dulu) ----
if [ ! -f $FP/.complete ]; then
  [ -x $VF/bin/python ] && $VF/bin/python -c "import llmcompressor, compressed_tensors" 2>/dev/null || { rm -rf "${VF:?}"; lit_venv $VF && $VF/bin/pip install -q --upgrade pip && $VF/bin/pip install -q "llmcompressor==0.13.0" || fail pip-fp8; }
  $VF/bin/python -c "import transformers, torch, llmcompressor; print('VERSI-FP8', transformers.__version__, torch.__version__)" | tee -a $LOG
  say "SMOKE fp8 (model mungil)"; rm -rf "${LIT_DATA:?}"/fp8_smoke
  $VF/bin/python fp8_smoke.py $LIT_DATA/fp8_smoke > $OUT/fp8_smoke.txt 2>&1; tail -3 $OUT/fp8_smoke.txt | tee -a $LOG
  grep -q "SMOKE-FP8-OK" $OUT/fp8_smoke.txt || fail smoke-fp8; rm -rf "${LIT_DATA:?}"/fp8_smoke
  say "KUANTISASI $SKEMA mulai (CPU, ±20–40 mnt)"; rm -rf "${FP:?}"
  CUDA_VISIBLE_DEVICES="" $VF/bin/python fp8_omni.py $MG $FP > $OUT/fp8.txt 2>&1; tail -6 $OUT/fp8.txt | tee -a $LOG
  grep -q "FP8-OK" $OUT/fp8.txt || fail fp8-gerbang
  touch $FP/.complete; echo $RUNID > $FP/.runid
fi
[ -f $FP/.runid ] || echo $RUNID > $FP/.runid   # 1 Okt: run yang menilai & mengunggah (resume) = pemilik salinan B2
say "FP8 $(du -sh $FP | cut -f1)"
# 1 Okt (1125w4a FAIL smoke: indeks sumber tersalin ke keluaran W4): GERBANG indeks — tiap shard yang dirujuk indeks WAJIB ada; bila tidak, indeks dibangun ulang dari shard nyata.
python3 - $FP <<'PY' | tee -a $LOG || fail indeks-bobot
import glob, json, os, struct, sys
d = sys.argv[1]; ix = os.path.join(d, 'model.safetensors.index.json'); sh = sorted(os.path.basename(f) for f in glob.glob(os.path.join(d, '*.safetensors')))
assert sh, 'tak ada shard safetensors'
def kunci(f):
    with open(os.path.join(d, f), 'rb') as h: n = struct.unpack('<Q', h.read(8))[0]; m = json.loads(h.read(n))
    return [k for k in m if k != '__metadata__']
ok = os.path.exists(ix) and set(json.load(open(ix))['weight_map'].values()) <= set(sh)
if not ok:
    wm = {k: f for f in sh for k in kunci(f)}; tot = sum(os.path.getsize(os.path.join(d, f)) for f in sh)
    json.dump({'metadata': {'total_size': tot}, 'weight_map': wm}, open(ix, 'w'), indent=1)
    print(f'INDEKS dibangun ulang: {len(wm)} kunci di {len(sh)} shard')
else: print(f'INDEKS sah: {len(sh)} shard')
PY
# 1 Okt: mode W4 di volume 200 GB — gabungan bf16 (60 GB, bisa dibuat ulang dari adapter B2) dibuang sesudah kuantisasi lengkap ⇒ ruang venv_vllm + cache.
[ "$TQ" = w4 ] && [ -f $FP/.complete ] && [ -d $MG ] && { say "BERSIH gabungan $(basename $MG) (W4 lengkap)"; rm -rf "${MG:?}"; }
# ---- 3. dekode dev lewat JALUR PAKET (tahap_omni.py di vLLM 0.23 + transformers 4.57.6) ----
cek_vl(){ $VL/bin/python -c "import torch, transformers, vllm, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; assert vllm.__version__.startswith('0.23'), vllm.__version__" 2>/dev/null; }
if ! cek_vl; then
  say "pasang venv_vllm (vllm 0.23.0 + transformers 4.57.6 = versi juri)"; rm -rf "${VL:?}"
  lit_venv $VL && $VL/bin/pip install -q --upgrade pip && $VL/bin/pip install -q "vllm==0.23.0" && $VL/bin/pip install -q "transformers==4.57.6" soundfile librosa || fail pip-vllm
  cek_vl || fail deps-vllm-versi
fi
export PATH=$VL/bin:/usr/local/cuda/bin:$PATH   # 1920pk: ninja/nvcc utk JIT FlashInfer bila tetap dibutuhkan (pola jv: PATH venv_vllm)
export MAX_JOBS=4 FLASHINFER_NVCC_THREADS=1 VLLM_CACHE_ROOT=$LIT_DATA/cache/vllm FLASHINFER_WORKSPACE_BASE=$LIT_DATA/cache/flashinfer TORCHINDUCTOR_CACHE_DIR=$LIT_DATA/cache/inductor TRITON_CACHE_DIR=$LIT_DATA/cache/triton
mkdir -p $LIT_DATA/cache
# 24 Sep (ledger reproduksi, celah §8.1 REPRODUKSI-V9): pip freeze penuh diarsipkan di out/ (tersinkron B2), pola jv-id freeze-*.txt
for V in $VO $VF $VL; do if [ -x $V/bin/python ]; then $V/bin/python -m pip freeze > $OUT/freeze_$(basename $V).txt || fail freeze; fi; done
$VL/bin/python -c "from transformers import AutoProcessor, AutoConfig; c=AutoConfig.from_pretrained('$FP'); p=AutoProcessor.from_pretrained('$FP'); print('GERBANG FP8 dimuat 4.57.6:', type(p).__name__, c.architectures)" >> $LOG 2>&1 || fail fp8-prosesor-4576
ls $LIT_DATA/devwav/*.wav | sort > $OUT/wav.txt
python3 - $OUT $FP <<'PY' || fail spec
import json, sys
o = sys.argv[1]; u = [l.strip() for l in open(f'{o}/wav.txt') if l.strip()]
base = {'model': sys.argv[2], 'maxseq': 8, 'gpu_util': 0.85, 'maxlen': 8192, 'maxnew': 448, 'chunk': 64}
json.dump(dict(base, keluar=f'{o}/smoke.json', units=u[:3], chunk=3), open(f'{o}/spec_smoke.json', 'w'))
json.dump(dict(base, keluar=f'{o}/dev.json', units=u), open(f'{o}/spec_dev.json', 'w'))
PY
say "SMOKE dekode 3 klip (jalur paket)"
timeout 900 $VL/bin/python tahap_omni.py $OUT/spec_smoke.json > $OUT/smoke_dek.txt 2>&1 || { tail -30 $OUT/smoke_dek.txt; fail smoke-dekode-atau-menggantung; }
sleep 5; NG=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .); [ "$NG" = 0 ] || fail "gpu-tak-bebas-setelah-omni n=$NG (EngineCore yatim)"
say "GPU bebas setelah tahap_omni keluar (gerbang paket: tak ada EngineCore yatim)"
python3 -c "import json; h=json.load(open('$OUT/smoke.json')); assert len(h)==3 and sum(1 for x in h if x.strip())>=2, [len(x) for x in h]; print('SMOKE dekode OK')" | tee -a $LOG || fail smoke-isi
say "DEKODE dev 155 (jalur paket)"; t0=$(date +%s)
timeout 3600 $VL/bin/python tahap_omni.py $OUT/spec_dev.json > $OUT/dev_dek.txt 2>&1 || { tail -30 $OUT/dev_dek.txt; fail dekode-dev-atau-menggantung; }
sleep 5; [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" = 0 ] || fail gpu-tak-bebas-setelah-dev
grep -E "siap|selesai" $OUT/dev_dek.txt | tee -a $LOG; say "dekode dev $(( $(date +%s) - t0 )) dtk (termasuk muat)"
python3 - $OUT <<'PY' || fail tsv
import json, os, sys
o = sys.argv[1]; u = [l.strip() for l in open(f'{o}/wav.txt') if l.strip()]; h = json.load(open(f'{o}/dev.json'))
assert len(h) == len(u) == 155, (len(h), len(u))
with open(f'{o}/hyp_fp8.tsv', 'w', encoding='utf-8') as f:
    for p, x in zip(u, h): f.write(os.path.basename(p) + '\t' + x + '\n')
PY
$VL/bin/python nilai_fp8.py $OUT/hyp_hf.tsv $OUT/hyp_fp8.tsv "$META" $LIT_DATA/devwav > $OUT/nilai.txt 2>&1 || { cat $OUT/nilai.txt; fail nilai; }
cat $OUT/nilai.txt | tee -a $LOG
# ---- 4. arsip FP8 ke B2 (sumber kemas) — hanya bila LAYAK ----
if grep -q "LAYAK KEMAS" $OUT/nilai.txt && ! grep -q "TIDAK LAYAK" $OUT/nilai.txt; then
  say "unggah FP8 ke B2"; lit_s3 sync $FP "$OUTS3/omni_fp8" $REG --only-show-errors --exclude ".complete" || fail s3-fp8
  find $FP -type f ! -name .complete -printf '%s %P\n' | sort > $OUT/isi_fp8.txt; NF=$(grep -c . $OUT/isi_fp8.txt)
  NB=$(lit_s3 ls "$OUTS3/omni_fp8/" --recursive $REG | grep -c .); [ "$NB" = "$NF" ] || fail "s3-fp8-tak-utuh $NB!=$NF"
fi
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=155 $(grep VONIS $OUT/nilai.txt | cut -c1-120) $(grep 'Δ FP8' $OUT/nilai.txt) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt
lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/OMNIPAK_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=155"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
