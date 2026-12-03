#!/bin/bash
# PROBE-OMNI7B (15 Sep 2026 00:25 WIB, perintah user "ok uji dan bandingkan dengan qwen3omni") — ukur omniASR_LLM_7B_v2 ZERO-SHOT di dev 372
#   LiT jv-id, jalur dekode zip kita (segmen ≤28 dtk + penjaga loop + K3/K4), dua lang-id (jav_Latn 623, ind_Latn 601). Ini keluarga model yang
#   BELUM PERNAH diukur di 7B (hanya 3B: 0,2699) dan sebelumnya salah dianggap mustahil di runtime (fairseq2) — port HF membuktikan sebaliknya.
# HIPOTESIS (sebelum terbang): 7B jav ≤ 0,25 → keluarga layak di-FT decoder utk jv-id; > 0,30 → ditutup. Pembanding Qwen3-Omni: zero-shot 0,2182 · LoRA run-2 0,2312 mentah / 0,1739 penjaga.
# DOKCEK: port bobot fairseq2→HF teruji di track Nahuatl (fidelitas logit 6/6 identik, 2 Sep; aset $LIT_STORE/lomba/nah/hf_omni7b);
#   lang-id dari paket omnilingual_asr 0.2.0 `languges_lookup_table.parquet` (index+1) diverifikasi PERSIS thd info.json model (azz 104/nhw 1073/nhi 1069);
#   konversi dev = resep d1_prep.py (ffmpeg -ac 1 -ar 16000 -sample_fmt s16); penjaga loop = salinan main.py v10 (RUN=6).
# RESUME: hyp.jsonl per klip di $OUT (unduh ulang bila ada) → skip-done; marker PROBE_OMNI7B_DONE-<RUNID> → berhenti tanpa kerja.
# Env: RUNID (wajib), LIMIT (0). Marker PROBE_OMNI7B_DONE/FAIL-<RUNID>.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; LIMIT="${LIMIT:-0}"; NAME=probe_omni7b; S3=$LIT_STORE/lomba/v2; S3N=$LIT_STORE/lomba
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out/probe7b; MODEL=$LIT_DATA/omni7b; PY=$LIT_DATA/venv_probe/bin/python
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/PROBE_OMNI7B_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; exit 1; }
mkdir -p $OUT $LIT_DATA/wav/dev $LIT_DATA/manifest
# 15 Sep 00:25: percobaan 2 gagal gerbang disk 56G<60G padahal kebutuhan nyata ±25G (model 15,6 + venv 8 + dev 1) → ambang 35G
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 35 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<35G (model 15,6G + venv + dev)"
lit_s3 ls "$MARK/PROBE_OMNI7B_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done: marker DONE sudah ada"; exit 0; }
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; lit_need ffmpeg; lit_need_pyh   # system packages are checked, not installed
if [ ! -f $LIT_DATA/venv_probe/.ok ]; then
  lit_venv $LIT_DATA/venv_probe && $LIT_DATA/venv_probe/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_probe/bin/pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 && \
  $LIT_DATA/venv_probe/bin/pip install -q "transformers==4.57.6" safetensors sentencepiece soundfile numpy || fail pip
  touch $LIT_DATA/venv_probe/.ok
fi
export HF_HOME=$LIT_DATA/hf; export TOKENIZERS_PARALLELISM=false
nvidia-smi -L || fail deps-gpu; $PY -c "import torch, transformers, soundfile, sentencepiece; assert torch.cuda.is_available(); print('deps OK', transformers.__version__)" || fail deps-cuda
# --- dev 372: unduh devset + konversi (resep d1_prep.py) ---
if [ ! -f $LIT_DATA/manifest/dev_all.jsonl ]; then
  lit_s3 cp "$S3N/devset.tar.gz" $LIT_DATA/devset.tar.gz $REG --only-show-errors || fail s3-devset
  rm -rf "${LIT_DATA:?}"/raw_devset; mkdir -p $LIT_DATA/raw_devset; tar -xzf $LIT_DATA/devset.tar.gz -C $LIT_DATA/raw_devset || fail untar-devset
  lit_s3 cp "$S3/d1_prep/20260914T1800d1/out/dev_all.jsonl" $LIT_DATA/manifest/dev_all.jsonl $REG --only-show-errors || fail s3-manifest
fi
NCLIP=$(ls $LIT_DATA/raw_devset/indonesian_dev/clips 2>/dev/null | wc -l); [ "$NCLIP" = 372 ] || fail "devset ${NCLIP}≠372"
say "konversi dev → wav 16k mono (ffmpeg)"
$PY - <<'PY' || fail konversi
import json, os, subprocess
D = os.environ['LIT_DATA']
rows = [json.loads(l) for l in open(f'{D}/manifest/dev_all.jsonl') if l.strip()]
src = {os.path.splitext(f)[0]: os.path.join(f'{D}/raw_devset/indonesian_dev/clips', f) for f in os.listdir(f'{D}/raw_devset/indonesian_dev/clips')}
n = 0
for r in rows:
    k = os.path.splitext(os.path.basename(r['audio']))[0]
    dst = f'{D}/wav/dev/{k}.wav'
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        continue
    assert k in src, f'klip {k} tak ada di devset'
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src[k], '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', dst], check=True)
    n += 1
print('konversi baru', n, 'dari', len(rows))
assert all(os.path.exists(f'{D}/wav/dev/{os.path.splitext(os.path.basename(r["audio"]))[0]}.wav') for r in rows), 'ada wav dev hilang'
PY
# --- model port (15,6 GB) + tokenizer ---
say "unduh model omniASR_LLM_7B_v2 (port HF) dari B2"
lit_s3 sync "$S3N/nah/hf_omni7b/" $MODEL/ $REG --only-show-errors --exclude "*" --include "*.safetensors" --include "omni_config.json" || fail s3-model
cp $JOB/probe/omniASR_tokenizer_written_v2.model $MODEL/ || fail tokenizer
NST=$(ls $MODEL/*.safetensors | wc -l); [ "$NST" -eq 4 ] || fail "model $NST shard ≠4"
$PY -c "import json; c=json.load(open('$MODEL/omni_config.json')); assert c['lang_ids']['azz_Latn']==104 and c['lang_ids']['nhw_Latn']==1073, c['lang_ids']; print('konfig OK, vocab', c['vocab'])" || fail konfig
rm -f $LIT_DATA/devset.tar.gz
# --- SMOKE: 2 klip, kedua lang, cek keluaran ---
say SMOKE; rm -rf "${OUT:?}"/smoke
$PY $JOB/probe/probe_omni7b.py --model $MODEL --dev $LIT_DATA/manifest/dev_all.jsonl --out $OUT/smoke --limit 2 2>&1 | tail -5 || fail smoke
$PY -c "
import json; h=json.load(open('$OUT/smoke/eval_omni7b.json')); assert h['n']==2, h['n']; v=h['varian']
assert all(0<=v[k]['wer']<=2 for k in v), v; print('smoke OK', {k:v[k]['wer'] for k in v})" || fail smoke-gerbang
say "FULL dev 372 (langs jav,ind)"
LIM=""; [ "$LIMIT" != 0 ] && LIM="--limit $LIMIT"
$PY $JOB/probe/probe_omni7b.py --model $MODEL --dev $LIT_DATA/manifest/dev_all.jsonl --out $OUT/full $LIM 2>&1 | tail -8 || fail full
[ -f $OUT/full/eval_omni7b.json ] || fail full-json
W=$($PY -c "
import json; h=json.load(open('$OUT/full/eval_omni7b.json')); v=h['varian']
print(' '.join(f'{k}={v[k][\"wer\"]:.4f}' for k in sorted(v)), 'n='+str(h['n']), 'N_kata='+str(h['N_kata']), 'per_tag='+json.dumps(h['per_tag']))")
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-sync
N=$($PY -c "import json;print(json.load(open('$OUT/full/eval_omni7b.json'))['n'])")
echo "n=$N $W runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt
lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/PROBE_OMNI7B_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N $W"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
