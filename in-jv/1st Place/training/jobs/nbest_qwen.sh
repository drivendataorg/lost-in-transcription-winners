#!/bin/bash
# NBEST-QWEN (15 Sep 2026 17:30 WIB; tuas MBR gabungan) — panen kandidat Qwen3-ASR-1.7B t1 NODEV (20260909T0910t1/final_foldnodev = model dev-bersih di balik
#   rakitan v10 0,1665) di dev 372 dgn 40_nbest.py: (a) beam-4 + 4 sampel T0,7 (lp 1,2 = zip v10) — kandidat MURAH utk runtime; (b) beam-16 (pembanding
#   nbest_semua & laju). Tujuan: MBR kolam Omni (greedy+8 sampel) + top-k beam-4 Qwen ≤0,1620 dgn kandidat yang BENAR-BENAR bisa dihasilkan dlm 2 jam juri.
# HIPOTESIS (tertulis sebelum terbang): top-2/4 beam-4 ≈ top-2/4 beam-16 (0,1621–0,1633 di 69_mbr_plus) → |Δ| ≤0,3; laju beam-4 batch 8 ≤1,0 dtk/klip (beam-16 batch 4 = 2,12 di A100 juri).
# DOKCEK: 40_nbest.py (dipakai h1_nbest 27 Agu; prompt = qwen_asr _infer_asr_transformers; --lp, --samples); venv_train = resep t0_varian0.sh (torch 2.11 cu128 +
#   qwen-asr 0.0.6 + transformers 4.57.6); dev wav = blok probe_omni7b.sh; manifest uji_pemilih/dev_all.jsonl (audio $LIT_DATA/wav/dev/<id>.wav).
# Env: RUNID (wajib), CKPT_S3 (t1 nodev), LP (1.2). Marker NBEST_QWEN_DONE/FAIL-<RUNID> (DONE bawa n= + laju). RESUME: jsonl per klip (40_nbest skip-done) + marker.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; LP="${LP:-1.2}"
CKPT_S3="${CKPT_S3:-$LIT_STORE/lomba/v2/t1_teks/20260909T0910t1/final_foldnodev}"
NAME=nbest_qwen; S3=$LIT_STORE/lomba/v2; S3N=$LIT_STORE/lomba
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out/nbest_qwen_$RUNID; M=$LIT_DATA/models/t1_nodev
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/NBEST_QWEN_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $LIT_DATA/out ] && lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; exit 1; }
mkdir -p $OUT $LIT_DATA/out $LIT_DATA/wav/dev $LIT_DATA/manifest $LIT_DATA/models
lit_s3 ls "$MARK/NBEST_QWEN_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done: marker DONE sudah ada"; exit 0; }
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 30 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<30G (model 3,8 + venv 8 + dev 1)"
say "volume $LIT_DATA, sisa ${AVAIL}G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; lit_need ffmpeg; lit_need_pyh   # system packages are checked, not installed
nvidia-smi -L || fail deps-gpu
if [ ! -f $LIT_DATA/venv_train/.ok ]; then
  lit_venv $LIT_DATA/venv_train && $LIT_DATA/venv_train/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_train/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $LIT_DATA/venv_train/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" "datasets" "accelerate" "librosa" "soundfile" "numpy" "huggingface_hub" || fail pip
  touch $LIT_DATA/venv_train/.ok
fi
export PATH=$LIT_DATA/venv_train/bin:$PATH; export HF_HOME=$LIT_DATA/hf; export TOKENIZERS_PARALLELISM=false
python -c "import torch, qwen_asr, transformers, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6'; print('deps ok', torch.__version__)" || fail deps-cuda
python -m pip freeze > $OUT/freeze.txt
# --- model t1 nodev dari B2 ---
if [ ! -f $M/.ok ]; then lit_s3 sync "$CKPT_S3" $M $REG --only-show-errors || fail s3-model; [ -f $M/config.json ] || fail model-config; touch $M/.ok; fi
python -c "import json,os; c=json.load(open('$M/config.json')); print('model', c.get('architectures'), 'shard', len([f for f in os.listdir('$M') if f.endswith('.safetensors')]))" || fail model-utuh
# --- dev 372 (blok probe_omni7b.sh / nbest_omni_vllm.sh) ---
if [ ! -f $LIT_DATA/manifest/dev_all.jsonl ]; then
  lit_s3 cp "$S3N/devset.tar.gz" $LIT_DATA/devset.tar.gz $REG --only-show-errors || fail s3-devset
  rm -rf "${LIT_DATA:?}"/raw_devset; mkdir -p $LIT_DATA/raw_devset; tar -xzf $LIT_DATA/devset.tar.gz -C $LIT_DATA/raw_devset || fail untar-devset
  lit_s3 cp "$S3/uji_pemilih/dev_all.jsonl" $LIT_DATA/manifest/dev_all.jsonl $REG --only-show-errors || fail s3-manifest
fi
NCLIP=$(ls $LIT_DATA/raw_devset/indonesian_dev/clips 2>/dev/null | wc -l); [ "$NCLIP" = 372 ] || fail "devset ${NCLIP}≠372"
python - <<'PY' || fail konversi
import json, os, subprocess
D = os.environ['LIT_DATA']
rows = [json.loads(l) for l in open(f'{D}/manifest/dev_all.jsonl') if l.strip()]
src = {os.path.splitext(f)[0]: os.path.join(f'{D}/raw_devset/indonesian_dev/clips', f) for f in os.listdir(f'{D}/raw_devset/indonesian_dev/clips')}
n = 0
for r in rows:
    dst = r['audio']; k = os.path.splitext(os.path.basename(dst))[0]; assert dst.startswith(f'{D}/wav/dev/'), dst
    if os.path.exists(dst) and os.path.getsize(dst) > 1000: continue
    assert k in src, f'klip {k} tak ada di devset'
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src[k], '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', dst], check=True); n += 1
import soundfile as sf
for r in rows[:5]: y, sr = sf.read(r['audio']); assert sr == 16000 and len(y) > 16000, r['audio']
print('konversi baru', n, 'dari', len(rows), '; 5 sampel dibuka OK')
PY
rm -f $LIT_DATA/devset.tar.gz
# --- 15 Sep 19:20: CKPT_LIST="nama=s3uri,..." → HANYA beam-4 (lp) utk tiap model tambahan (anggota sistem Qwen independen utk MBR gabungan v12);
#     model di-sync ke $LIT_DATA/models/<nama>, keluaran nbest_beam4_<nama>.jsonl, SMOKE 3 klip per model, lalu DONE. Tanpa CKPT_LIST = perilaku lama persis.
if [ -n "${CKPT_LIST:-}" ]; then
  IFS=',' read -ra CL <<< "$CKPT_LIST"; RING=""
  for ent in "${CL[@]}"; do
    NM=${ent%%=*}; URI=${ent#*=}; MD=$LIT_DATA/models/$NM
    if [ ! -f $MD/.ok ]; then lit_s3 sync "$URI" $MD $REG --only-show-errors --exclude "training_args.bin" || fail "s3-model-$NM"; [ -f $MD/config.json ] && [ -f $MD/model.safetensors ] || fail "model-$NM-tak-utuh"; touch $MD/.ok; fi
    say "SMOKE $NM"; rm -f $OUT/smoke_$NM.jsonl
    python $JOB/latih/40_nbest.py --ckpt $MD --manifest $LIT_DATA/manifest/dev_all.jsonl --out $OUT/smoke_$NM.jsonl --beams 4 --samples 0 --lp "$LP" --limit 3 --batch 3 >> $LOG 2>&1 || fail "smoke-$NM"
    python -c "import json; d=[json.loads(l) for l in open('$OUT/smoke_$NM.jsonl')]; assert len(d)==3 and all(x['cands'][0]['text'] for x in d), d[0]; print('smoke $NM OK')" || fail "smoke-isi-$NM"
    say "FULL beam-4 $NM"; T0=$(date +%s)
    python $JOB/latih/40_nbest.py --ckpt $MD --manifest $LIT_DATA/manifest/dev_all.jsonl --out $OUT/nbest_beam4_$NM.jsonl --beams 4 --samples 0 --lp "$LP" --batch 8 >> $LOG 2>&1 || fail "full-$NM"
    NC=$(wc -l < $OUT/nbest_beam4_$NM.jsonl); [ "$NC" -ge 372 ] || fail "hasil $NM hanya $NC klip"; RING="$RING $NM=$(( $(date +%s) - T0 ))s"
    lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors
  done
  kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
  echo "n=372 multi$RING lp=$LP runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/NBEST_QWEN_DONE-$RUNID" $REG || fail s3-marker
  say "DONE n=372 multi$RING"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
fi
# --- SMOKE 3 klip lalu FULL: (a) beam-4 + 4 sampel, (b) beam-16 ---
say SMOKE; rm -f $OUT/smoke.jsonl
python $JOB/latih/40_nbest.py --ckpt $M --manifest $LIT_DATA/manifest/dev_all.jsonl --out $OUT/smoke.jsonl --beams 4 --samples 2 --lp "$LP" --limit 3 --batch 3 >> $LOG 2>&1 || fail smoke-rc
python -c "
import json; d=[json.loads(l) for l in open('$OUT/smoke.jsonl')]; assert len(d)==3, len(d); assert all(len(x['cands'])>=2 and x['cands'][0]['text'] for x in d), d[0]; print('smoke OK', [len(x['cands']) for x in d])" || fail smoke-isi
say "FULL (a) beam-4 + 4 sampel lp=$LP batch 8"; T0=$(date +%s)
python $JOB/latih/40_nbest.py --ckpt $M --manifest $LIT_DATA/manifest/dev_all.jsonl --out $OUT/nbest_beam4_samp4.jsonl --beams 4 --samples 4 --lp "$LP" --batch 8 >> $LOG 2>&1 || fail full-a
TA=$(( $(date +%s) - T0 )); NA=$(wc -l < $OUT/nbest_beam4_samp4.jsonl); [ "$NA" -ge 372 ] || fail "hasil (a) hanya $NA klip"
say "FULL (b) beam-16 lp=$LP batch 4"; T0=$(date +%s)
python $JOB/latih/40_nbest.py --ckpt $M --manifest $LIT_DATA/manifest/dev_all.jsonl --out $OUT/nbest_beam16.jsonl --beams 16 --samples 0 --lp "$LP" --batch 4 >> $LOG 2>&1 || fail full-b
TB=$(( $(date +%s) - T0 )); NB=$(wc -l < $OUT/nbest_beam16.jsonl); [ "$NB" -ge 372 ] || fail "hasil (b) hanya $NB klip"
say "FULL (c) beam-4 saja lp=$LP batch 8 (laju murni beam-4)"; T0=$(date +%s)
python $JOB/latih/40_nbest.py --ckpt $M --manifest $LIT_DATA/manifest/dev_all.jsonl --out $OUT/nbest_beam4.jsonl --beams 4 --samples 0 --lp "$LP" --batch 8 >> $LOG 2>&1 || fail full-c
TC=$(( $(date +%s) - T0 )); NC=$(wc -l < $OUT/nbest_beam4.jsonl); [ "$NC" -ge 372 ] || fail "hasil (c) hanya $NC klip"
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$NA sec_beam4samp4=$TA sec_beam16=$TB sec_beam4=$TC per_klip_beam4=$(python -c "print(round($TC/372,3))") lp=$LP runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt
lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/NBEST_QWEN_DONE-$RUNID" $REG || fail s3-marker
say "DONE $(cat $LIT_DATA/tmp/done.txt)"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
