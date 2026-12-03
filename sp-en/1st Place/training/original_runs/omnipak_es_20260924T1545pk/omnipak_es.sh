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
#     gerbang: quantization_config ada, expert ber-FP8, 0 kunci talker, ukuran < 75 %). CPU + RAM besar → tipe 2×RTX PRO (180 GB RAM) + swap.
#   venv_vllm = eval_fp8.sh (vllm==0.23.0 lalu transformers==4.57.6); MAX_JOBS kecil + FLASHINFER_NVCC_THREADS=1 + swap (JIT FlashInfer OOM jv).
#   dekode dev = kemas/tahap_omni.py (SALINAN PERSIS — yang diuji adalah kode paket itu sendiri).
# Env: RUNID (wajib), AD_RUN (20260923T1658oB). Marker OMNIPAK_ES_DONE/FAIL-<RUNID>. RESUME: .complete per tahap. SMOKE: fp8 mungil + dekode 3 klip.
set -u -o pipefail
RUNID="${RUNID:?RUNID wajib}"; NAME=omnipak_es; S3=s3://lomba-arsip-khafid-2026/lomba/es
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME/$RUNID
AD_RUN="${AD_RUN:-20260923T1658oB}"; MO=/data/models/qwen3_omni30b; AD=/data/train/omni_lora_$AD_RUN/final
MG=/data/omni_merged_$AD_RUN; FP=/data/omni_fp8_$AD_RUN; VO=/data/venv_omni; VF=/data/venv_fp8; VL=/data/venv_vllm
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/OMNIPAK_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive PYTORCH_ALLOC_CONF=expandable_segments:True
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/OMNIPAK_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || fail volume-kosong-bukan-spg-omni; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) ad_run=$AD_RUN RAM $(free -g | awk '/Mem:/{print $2}')G"
[ -f $MO/.ok ] && [ -f $AD/adapter_model.safetensors ] && [ -x $VO/bin/python ] || fail "volume-tak-lengkap (model/adapter/venv_omni)"
AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); PERLU=110; [ -f $MG/.complete ] && PERLU=50; [ -f $FP/.complete ] && PERLU=20
# 24 Sep (1530pk FAIL disk 72G<110G): model GABUNGAN bf16 milik run LAIN (omni_merged_<RUNID lain>, ±60 GB) = turunan yang bisa dibuat ulang dari adapter
#   (adapter & FP8-nya di B2) ⇒ dibuang HANYA bila disk kurang. FP8, adapter, model dasar, venv TIDAK disentuh. Tiap penghapusan dicatat di log.
if [ "$AV" -lt $PERLU ]; then for d in /data/omni_merged_*; do [ -d "$d" ] && [ "$d" != "$MG" ] || continue; say "BERSIH gabungan lama $(basename $d) $(du -sh $d | cut -f1) (disk ${AV}G<${PERLU}G)"; rm -rf "$d"; done; AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); fi
[ "$AV" -ge $PERLU ] || fail=disk fail "disk /data ${AV}G<${PERLU}G (gabungan 60 + fp8 31 + venv)"
nvidia-smi conf-compute -srs 1 2>/dev/null || true   # obat casmi26 utk GPU .CC; tak berefek di GPU biasa
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y python3-venv python3-dev build-essential >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done; [ $ok = 1 ] || fail deps-apt
[ -f /data/swap64 ] || { fallocate -l 64G /data/swap64 && chmod 600 /data/swap64 && mkswap -q /data/swap64; } || fail swap
swapon /data/swap64 2>/dev/null; say "swap $(free -g | awk '/Swap/{print $2}')G"
META=$(find /data/dev -name metadata.tsv -print -quit); [ -n "$META" ] && [ "$(ls /data/devwav/*.wav | wc -l)" = 155 ] || fail devset-tak-utuh
aws s3 cp "$S3/v2/omni_es/$AD_RUN/out/hyp_dev_omni_lora.tsv" $OUT/hyp_hf.tsv $REG --only-show-errors || fail acuan-hf
[ "$(grep -c . $OUT/hyp_hf.tsv)" = 155 ] || fail acuan-hf-baris
# DENYUT latar (24 Sep, insiden teksg 1733ad: pengawas MATI-BISU membunuh job SEHAT yang diam >30 mnt): tahap panjang (merge, FP8 ±30 mnt,
#   dekode) menulis ke berkas sendiri, bukan job.out → cetak ekor berkas kerja terbaru tiap 5 mnt.
( while sleep 300; do F=$(ls -t $OUT/*.txt 2>/dev/null | head -1); say "DENYUT $(basename "${F:-none}") $(tail -c 120 "${F:-/dev/null}" 2>/dev/null | tr -d '\n' | tail -c 90)"; done ) & HB=$!
cd $JOB
# ---- 1. MERGE (venv_omni: transformers 5.8.1, peft ≥0,21 — venv yang melatih adapter) ----
if [ ! -f $MG/.complete ]; then
  say "MERGE adapter $AD_RUN"; rm -rf $MG; mkdir -p $MG
  $VO/bin/python - "$MO" "$AD" "$MG" <<'PY' >> $LOG 2>&1 || fail merge
import torch, sys, os, json, time
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from peft import PeftModel
from safetensors import safe_open
M, AD, OUT = sys.argv[1:4]; t = time.time()
proc = Qwen3OmniMoeProcessor.from_pretrained(M)
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(M, dtype=torch.bfloat16, device_map='cuda', enable_audio_output=False, attn_implementation='sdpa')
with safe_open(os.path.join(AD, 'adapter_model.safetensors'), 'pt') as f: kunci = list(f.keys())
assert any('lora_' in k for k in kunci), 'adapter tanpa lora_*'
nx = sum(1 for k in kunci if 'experts' in k); print(f'adapter: {len(kunci)} tensor, {nx} di experts', flush=True)
assert nx > 0, 'adapter lengan B WAJIB punya tensor experts'
if any('.thinker.' in k for k in kunci[:50]): pm = PeftModel.from_pretrained(model, AD); model = pm.merge_and_unload(); tempat = 'model penuh'
else: pm = PeftModel.from_pretrained(model.thinker, AD); model.thinker = pm.merge_and_unload(); tempat = 'thinker'
print(f'MERGE: {len(kunci)} tensor adapter → {tempat}; muat+gabung {time.time()-t:.0f} dtk', flush=True)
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
say "gabungan $(du -sh $MG | cut -f1) · disk sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G"
# ---- 2. FP8 (llmcompressor 0.13.0; smoke mungil dulu) ----
if [ ! -f $FP/.complete ]; then
  [ -x $VF/bin/python ] && $VF/bin/python -c "import llmcompressor, compressed_tensors" 2>/dev/null || { rm -rf $VF; python3 -m venv $VF && $VF/bin/pip install -q --upgrade pip && $VF/bin/pip install -q "llmcompressor==0.13.0" || fail pip-fp8; }
  $VF/bin/python -c "import transformers, torch, llmcompressor; print('VERSI-FP8', transformers.__version__, torch.__version__)" | tee -a $LOG
  say "SMOKE fp8 (model mungil)"; rm -rf /data/fp8_smoke
  $VF/bin/python fp8_smoke.py /data/fp8_smoke > $OUT/fp8_smoke.txt 2>&1; tail -3 $OUT/fp8_smoke.txt | tee -a $LOG
  grep -q "SMOKE-FP8-OK" $OUT/fp8_smoke.txt || fail smoke-fp8; rm -rf /data/fp8_smoke
  say "FP8 mulai (CPU, ±20–40 mnt)"; rm -rf $FP
  CUDA_VISIBLE_DEVICES="" $VF/bin/python fp8_omni.py $MG $FP > $OUT/fp8.txt 2>&1; tail -6 $OUT/fp8.txt | tee -a $LOG
  grep -q "FP8-OK" $OUT/fp8.txt || fail fp8-gerbang
  touch $FP/.complete
fi
say "FP8 $(du -sh $FP | cut -f1)"
# ---- 3. dekode dev lewat JALUR PAKET (tahap_omni.py di vLLM 0.23 + transformers 4.57.6) ----
cek_vl(){ $VL/bin/python -c "import torch, transformers, vllm, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; assert vllm.__version__.startswith('0.23'), vllm.__version__" 2>/dev/null; }
if ! cek_vl; then
  say "pasang venv_vllm (vllm 0.23.0 + transformers 4.57.6 = versi juri)"; rm -rf $VL
  python3 -m venv $VL && $VL/bin/pip install -q --upgrade pip && $VL/bin/pip install -q "vllm==0.23.0" && $VL/bin/pip install -q "transformers==4.57.6" soundfile librosa || fail pip-vllm
  cek_vl || fail deps-vllm-versi
fi
export PATH=$VL/bin:/usr/local/cuda/bin:$PATH   # 1920pk: ninja/nvcc utk JIT FlashInfer bila tetap dibutuhkan (pola jv: PATH venv_vllm)
export MAX_JOBS=4 FLASHINFER_NVCC_THREADS=1 VLLM_CACHE_ROOT=/data/cache/vllm FLASHINFER_WORKSPACE_BASE=/data/cache/flashinfer TORCHINDUCTOR_CACHE_DIR=/data/cache/inductor TRITON_CACHE_DIR=/data/cache/triton
mkdir -p /data/cache
# 24 Sep (ledger reproduksi, celah §8.1 REPRODUKSI-V9): pip freeze penuh diarsipkan di out/ (tersinkron B2), pola jv-id freeze-*.txt
for V in $VO $VF $VL; do if [ -x $V/bin/python ]; then $V/bin/python -m pip freeze > $OUT/freeze_$(basename $V).txt || fail freeze; fi; done
$VL/bin/python -c "from transformers import AutoProcessor, AutoConfig; c=AutoConfig.from_pretrained('$FP'); p=AutoProcessor.from_pretrained('$FP'); print('GERBANG FP8 dimuat 4.57.6:', type(p).__name__, c.architectures)" >> $LOG 2>&1 || fail fp8-prosesor-4576
ls /data/devwav/*.wav | sort > $OUT/wav.txt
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
$VL/bin/python nilai_fp8.py $OUT/hyp_hf.tsv $OUT/hyp_fp8.tsv "$META" /data/devwav > $OUT/nilai.txt 2>&1 || { cat $OUT/nilai.txt; fail nilai; }
cat $OUT/nilai.txt | tee -a $LOG
# ---- 4. arsip FP8 ke B2 (sumber kemas) — hanya bila LAYAK ----
if grep -q "LAYAK KEMAS" $OUT/nilai.txt && ! grep -q "TIDAK LAYAK" $OUT/nilai.txt; then
  say "unggah FP8 ke B2"; aws s3 sync $FP "$OUTS3/omni_fp8" $REG --only-show-errors --exclude ".complete" || fail s3-fp8
  find $FP -type f ! -name .complete -printf '%s %P\n' | sort > $OUT/isi_fp8.txt; NF=$(grep -c . $OUT/isi_fp8.txt)
  NB=$(aws s3 ls "$OUTS3/omni_fp8/" --recursive $REG | grep -c .); [ "$NB" = "$NF" ] || fail "s3-fp8-tak-utuh $NB!=$NF"
fi
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=155 $(grep VONIS $OUT/nilai.txt | cut -c1-120) $(grep 'Δ FP8' $OUT/nilai.txt) runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
aws s3 cp /tmp/done.txt "$MARK/OMNIPAK_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=155"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
