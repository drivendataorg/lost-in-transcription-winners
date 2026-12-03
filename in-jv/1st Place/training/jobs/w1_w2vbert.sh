#!/bin/bash
# W1 — CTC fine-tune encoder self-supervised (facebook/w2v-bert-2.0, MIT, 600M, 4,5 jt jam/143 bahasa) pada KOMPOSISI DATA FONDASI-D (satu variabel: arsitektur).
# 10 Sep 2026 (izin user: "selama menjanjikan layak dikejar"). HIPOTESIS tertulis (sebelum jalan): encoder Qwen3-ASR (AuT, keluarga Whisper, 30 bahasa tanpa
#  Jawa) bukan pijakan terbaik; paper: Bangla 86 j w2v-BERT 14,4 vs Whisper-L 28,9 (2507.01931); XLS-R SLR35 17,95 → 6,38 + KenLM (2401.06832).
#  GERBANG (dev 372, WER resmi): greedy/+LM ≤ 0,2082 = pijakan baru; 0,21–0,25 = layak ROVER lintas-arsitektur; > 0,25 = tutup. Harapan jujur: 0,20–0,30.
# Env: RUNID (wajib), MODEL (default facebook/w2v-bert-2.0), EPOCHS (5), LR (5e-5), BS (4), GRAD_ACC (8), LIMIT (uji), EXTRA_JSONL (default "jatengsin3 u0b"),
#  BATASI_IDS (raw/cv_id_v5_ids.txt), NGRAM (5). Marker: W1_W2VBERT_DONE/FAIL-<RUNID>. Keluaran: out/eval.json, hyp_*.tsv, vocab.json, final/ (model+processor).
# DOKCEK (10 Sep): kenlm lmplz dibangun dari sumber (cmake, libboost, eigen3; ~3 mnt); pyctcdecode 0.5.0 + kenlm 0.3.0 = versi di runtime resmi lomba;
#  Wav2Vec2BertForCTC ada di transformers 4.37+ (runtime 4.57.6) → hasil bisa dikirim. Manifest = train_nodev (tanpa dev) + BATASI cv_id + EXTRA jatengsin3/u0b
#  yang wav-nya sudah diekstrak run t0 sebelumnya di volume ini (gerbang: wav ada, sampel 200 dibuka).
# RESUME: 60_ctc_w2vbert.py melanjutkan dari checkpoint-* terakhir yang utuh (trainer_state + safetensors); kenlm/vocab dilewati bila sudah ada; eval diulang (murah).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; MODEL="${MODEL:-facebook/w2v-bert-2.0}"; EPOCHS="${EPOCHS:-5}"; LR="${LR:-5e-5}"; BS="${BS:-4}"; GRAD_ACC="${GRAD_ACC:-8}"
LIMIT="${LIMIT:-0}"; EXTRA_JSONL="${EXTRA_JSONL:-jatengsin3 u0b}"; BATASI_IDS="${BATASI_IDS:-raw/cv_id_v5_ids.txt}"; NGRAM="${NGRAM:-5}"
NAME=w1_w2vbert; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out_w1; TR=$LIT_DATA/train/w1_$RUNID
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/W1_W2VBERT_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }

mkdir -p $OUT $TR $LIT_DATA/lm; df -h $LIT_DATA | tail -1
for d in $LIT_DATA/train/*/; do [ -f "$d/final/.complete" ] && rm -rf "${d:?}"/checkpoint-* ; done 2>/dev/null
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 20 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<20G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out_w1 "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G"; sleep 120; done ) &
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; lit_need gcc g++ make cmake ffmpeg git; lit_need_pkg libboost-all-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev; lit_need_pyh   # system packages are checked, not installed
# 10 Sep 20:00: venv_train warisan di data3 RUSAK (metadata torch korup -> is_torch_available False -> "GenerationMixin ... Did you mean GenerationMode";
# reinstall transformers terbukti tak menolong, FAIL 12:53Z & 12:59Z). Vonis: buang venv rusak, W1 pakai venv sendiri TANPA qwen-asr.
rm -rf "${LIT_DATA:?}"/venv_train
du -xd1 $LIT_DATA 2>/dev/null | sort -h | tail -8
if [ ! -f $LIT_DATA/venv_w1/.ok ]; then
  rm -rf "${LIT_DATA:?}"/venv_w1
  lit_venv $LIT_DATA/venv_w1 && $LIT_DATA/venv_w1/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_w1/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $LIT_DATA/venv_w1/bin/pip install -q "transformers==4.57.6" "datasets" "accelerate>=0.26.0" "librosa" "soundfile" "numpy" "huggingface_hub" "jiwer" "pyctcdecode==0.5.0" "kenlm==0.3.0" || fail pip
  touch $LIT_DATA/venv_w1/.ok
fi
export PATH=$LIT_DATA/venv_w1/bin:$PATH; export HF_HOME=$LIT_DATA/hf; export PYTHONUNBUFFERED=1   # 10 Sep: stdout pipa ke tee ditahan bufer 8KB -> log loss buta ±80 mnt
python -c "import importlib.metadata as m; m.version('torch'); m.version('transformers')" || fail deps-metadata
nvidia-smi -L || fail deps-gpu; python -c "import torch, transformers, pyctcdecode, kenlm; from transformers import Wav2Vec2BertForCTC; assert torch.cuda.is_available(); print('transformers', transformers.__version__)" || fail deps-cuda
# --- kenlm lmplz ---
if [ ! -x $LIT_DATA/lm/bin/lmplz ]; then
  say "build kenlm"; rm -rf "${LIT_DATA:?}"/lm/src; git clone -q --depth 1 https://github.com/kpu/kenlm $LIT_DATA/lm/src || fail git-kenlm
  mkdir -p $LIT_DATA/lm/src/build && cd $LIT_DATA/lm/src/build && cmake .. -DCMAKE_BUILD_TYPE=Release >/dev/null 2>&1 && make -j"$(nproc)" lmplz build_binary >/dev/null 2>&1 || fail build-kenlm
  mkdir -p $LIT_DATA/lm/bin && cp bin/lmplz bin/build_binary $LIT_DATA/lm/bin/; cd $JOB
fi
# --- manifest: komposisi fondasi-D (nodev + BATASI cv_id + EXTRA), gerbang wav ---
[ -f $LIT_DATA/manifest/train_full.jsonl ] && [ -f $LIT_DATA/manifest/dev_all.jsonl ] || fail "manifest-tidak-ada (d1_prep)"
lit_s3 cp "$S3/$BATASI_IDS" $LIT_DATA/manifest/batasi_ids_w1.txt $REG --only-show-errors || fail batasi-unduh
for EX in $EXTRA_JSONL; do [ -f $LIT_DATA/manifest/${EX}_train.jsonl ] || lit_s3 cp "$S3/raw/${EX}_train.jsonl" $LIT_DATA/manifest/${EX}_train.jsonl $REG --only-show-errors || fail "extra-jsonl-$EX"; done
python3 - "$EXTRA_JSONL" <<'PY' || fail manifest-gabung
import json, sys, os, random, collections
D=os.environ['LIT_DATA']
ids={l.strip() for l in open(f'{D}/manifest/batasi_ids_w1.txt') if l.strip()}
rows=[json.loads(l) for l in open(f'{D}/manifest/train_full.jsonl',encoding='utf-8') if l.strip()]
rows=[r for r in rows if r.get('sumber')!='dev']; rows=[r for r in rows if r.get('sumber')!='cv_id' or r['id'] in ids]
for ex in sys.argv[1].split():
    e=[json.loads(l) for l in open(f'{D}/manifest/{ex}_train.jsonl',encoding='utf-8') if l.strip()]
    assert not any(r.get('sumber')=='dev' for r in e); rows+=e
c=collections.Counter(r['sumber'] for r in rows); print('komposisi', dict(c), 'total', len(rows), flush=True)
random.seed(20260827); sam=random.sample(rows, 200); hilang=[r['audio'] for r in sam if not os.path.exists(r['audio'])]
assert not hilang, ('wav hilang', len(hilang), hilang[:3])
assert 40000 <= len(rows) <= 44000, len(rows)
open(f'{D}/manifest/train_w1.jsonl','w',encoding='utf-8').writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
PY
# --- LM teks: korpus t1 (209 rb) + ref latih, dinormalisasi resmi (kapital dipertahankan), tanpa dev ---
if [ ! -f $LIT_DATA/lm/jv_${NGRAM}g.bin ]; then
  say "LM teks"; python3 - <<'PY' || fail lm-teks
import json, os, sys
D=os.environ['LIT_DATA']; J=os.environ['LIT_TOOLS']
sys.path.insert(0,J+'/latih'); from lib_teks import normalize_text
n=0
with open(D+'/lm/teks.txt','w',encoding='utf-8') as f:
    for p in (J+'/manifest/teks_korpus.jsonl',D+'/manifest/train_w1.jsonl'):
        for l in open(p,encoding='utf-8'):
            if not l.strip(): continue
            d=json.loads(l); t=normalize_text(d.get('ref') or d.get('text') or '')
            if t.strip(): f.write(t.strip()+'\n'); n+=1
print('baris LM', n, flush=True); assert n>200000
PY
  $LIT_DATA/lm/bin/lmplz -o $NGRAM --discount_fallback < $LIT_DATA/lm/teks.txt > $LIT_DATA/lm/jv_${NGRAM}g.arpa 2>$LIT_DATA/tmp/lmplz.log || { tail -5 $LIT_DATA/tmp/lmplz.log; fail lmplz; }
  $LIT_DATA/lm/bin/build_binary $LIT_DATA/lm/jv_${NGRAM}g.arpa $LIT_DATA/lm/jv_${NGRAM}g.bin >/dev/null 2>&1 || fail build-binary
fi
ls -la $LIT_DATA/lm/jv_${NGRAM}g.bin | awk '{print "LM bin", $5, "B"}'
# --- SMOKE: 64 baris, 6 langkah, eval 8 klip (+LM) ---
say SMOKE; rm -rf "${LIT_DATA:?}"/train/w1_smoke "${OUT:?}"/smoke; mkdir -p $OUT/smoke
python $JOB/latih/60_ctc_w2vbert.py train --model "$MODEL" --train $LIT_DATA/manifest/train_w1.jsonl --dev $LIT_DATA/manifest/dev_all.jsonl --out $LIT_DATA/train/w1_smoke \
  --limit 64 --max_steps 6 --bs 2 --grad_acc 1 --save_steps 3 --log_steps 1 --workers 2 --lm $LIT_DATA/lm/jv_${NGRAM}g.bin --alphas 0.5 || fail smoke
[ -f $LIT_DATA/train/w1_smoke/eval.json ] || fail smoke-eval; python3 -c "import json; d=json.load(open('$LIT_DATA/train/w1_smoke/eval.json'))['hasil']; assert all(0<v<=1.2 for v in d.values()), d; print('smoke ok', d)" || fail smoke-nilai
cp $LIT_DATA/train/w1_smoke/eval.json $OUT/smoke/eval.json; rm -rf "${LIT_DATA:?}"/train/w1_smoke
# --- FULL (resume) ---
# WIPE_TRAIN=1: buang direktori latih (checkpoint teracuni NaN tidak boleh di-resume)
[ "${WIPE_TRAIN:-0}" = 1 ] && rm -rf "${TR:?}"
say FULL; [ "$LIMIT" != 0 ] && LIM="--limit $LIMIT" || LIM=""
python $JOB/latih/60_ctc_w2vbert.py train --model "$MODEL" --train $LIT_DATA/manifest/train_w1.jsonl --dev $LIT_DATA/manifest/dev_all.jsonl --out $TR \
  --epochs $EPOCHS --lr $LR --bs $BS --grad_acc $GRAD_ACC --save_total_limit 1 --lm $LIT_DATA/lm/jv_${NGRAM}g.bin --alphas 0.3,0.5,0.8 $LIM 2>&1 | tee -a $OUT/train.log; [ "${PIPESTATUS[0]}" = 0 ] || fail full
[ -f $TR/final/.complete ] || fail final
cp $TR/eval.json $TR/hyp_*.tsv $TR/vocab.json $TR/train_info.json $OUT/ 2>/dev/null
G=$(python3 -c "import json; d=json.load(open('$OUT/eval.json'))['hasil']; print(f\"greedy={d['greedy']:.4f} \"+' '.join(f'{k}={v:.4f}' for k,v in d.items() if k!='greedy'))")
lit_s3 sync $TR/final "$OUTS3/final" $REG --only-show-errors || fail s3-final
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out_w1 "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=372 $G runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/W1_W2VBERT_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=372 $G"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
