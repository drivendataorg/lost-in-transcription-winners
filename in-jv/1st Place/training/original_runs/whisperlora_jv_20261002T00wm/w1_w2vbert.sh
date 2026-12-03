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
set -u
RUNID="${RUNID:?RUNID wajib}"; MODEL="${MODEL:-facebook/w2v-bert-2.0}"; EPOCHS="${EPOCHS:-5}"; LR="${LR:-5e-5}"; BS="${BS:-4}"; GRAD_ACC="${GRAD_ACC:-8}"
LIMIT="${LIMIT:-0}"; EXTRA_JSONL="${EXTRA_JSONL:-jatengsin3 u0b}"; BATASI_IDS="${BATASI_IDS:-raw/cv_id_v5_ids.txt}"; NGRAM="${NGRAM:-5}"
NAME=w1_w2vbert; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out_w1; TR=/data/train/w1_$RUNID
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/W1_W2VBERT_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
if [ -e /dev/disk/by-id/google-data ]; then DEV=/dev/disk/by-id/google-data; else
  ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done; fi
[ -n "$DEV" ] || fail no-data-disk; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT $TR /data/lm; df -h /data | tail -1
for d in /data/train/*/; do [ -f "$d/final/.complete" ] && rm -rf "$d"/checkpoint-* ; done 2>/dev/null
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 20 ] || fail=disk fail "disk /data ${AVAIL}G<20G"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out_w1 "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G"; sleep 120; done ) &
SYNC=$!
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -qq update >/dev/null 2>&1
apt-get -qq install -y python3-dev python3-venv build-essential cmake libboost-all-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev ffmpeg git >/dev/null 2>&1 || fail apt
# 10 Sep 20:00: venv_train warisan di data3 RUSAK (metadata torch korup -> is_torch_available False -> "GenerationMixin ... Did you mean GenerationMode";
# reinstall transformers terbukti tak menolong, FAIL 12:53Z & 12:59Z). Vonis: buang venv rusak, W1 pakai venv sendiri TANPA qwen-asr.
rm -rf /data/venv_train
du -xd1 /data 2>/dev/null | sort -h | tail -8
if [ ! -f /data/venv_w1/.ok ]; then
  rm -rf /data/venv_w1
  python3 -m venv /data/venv_w1 && /data/venv_w1/bin/pip install -q --upgrade pip && \
  /data/venv_w1/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  /data/venv_w1/bin/pip install -q "transformers==4.57.6" "datasets" "accelerate>=0.26.0" "librosa" "soundfile" "numpy" "huggingface_hub" "jiwer" "pyctcdecode==0.5.0" "kenlm==0.3.0" || fail pip
  touch /data/venv_w1/.ok
fi
export PATH=/data/venv_w1/bin:$PATH; export HF_HOME=/data/hf; export PYTHONUNBUFFERED=1   # 10 Sep: stdout pipa ke tee ditahan bufer 8KB -> log loss buta ±80 mnt
python -c "import importlib.metadata as m; m.version('torch'); m.version('transformers')" || fail deps-metadata
nvidia-smi -L || fail deps-gpu; python -c "import torch, transformers, pyctcdecode, kenlm; from transformers import Wav2Vec2BertForCTC; assert torch.cuda.is_available(); print('transformers', transformers.__version__)" || fail deps-cuda
# --- kenlm lmplz ---
if [ ! -x /data/lm/bin/lmplz ]; then
  say "build kenlm"; rm -rf /data/lm/src; git clone -q --depth 1 https://github.com/kpu/kenlm /data/lm/src || fail git-kenlm
  mkdir -p /data/lm/src/build && cd /data/lm/src/build && cmake .. -DCMAKE_BUILD_TYPE=Release >/dev/null 2>&1 && make -j"$(nproc)" lmplz build_binary >/dev/null 2>&1 || fail build-kenlm
  mkdir -p /data/lm/bin && cp bin/lmplz bin/build_binary /data/lm/bin/; cd /root/job
fi
# --- manifest: komposisi fondasi-D (nodev + BATASI cv_id + EXTRA), gerbang wav ---
[ -f /data/manifest/train_full.jsonl ] && [ -f /data/manifest/dev_all.jsonl ] || fail "manifest-tidak-ada (d1_prep)"
aws s3 cp "$S3/$BATASI_IDS" /data/manifest/batasi_ids_w1.txt $REG --only-show-errors || fail batasi-unduh
for EX in $EXTRA_JSONL; do [ -f /data/manifest/${EX}_train.jsonl ] || aws s3 cp "$S3/raw/${EX}_train.jsonl" /data/manifest/${EX}_train.jsonl $REG --only-show-errors || fail "extra-jsonl-$EX"; done
python3 - "$EXTRA_JSONL" <<'PY' || fail manifest-gabung
import json, sys, os, random, collections
ids={l.strip() for l in open('/data/manifest/batasi_ids_w1.txt') if l.strip()}
rows=[json.loads(l) for l in open('/data/manifest/train_full.jsonl',encoding='utf-8') if l.strip()]
rows=[r for r in rows if r.get('sumber')!='dev']; rows=[r for r in rows if r.get('sumber')!='cv_id' or r['id'] in ids]
for ex in sys.argv[1].split():
    e=[json.loads(l) for l in open(f'/data/manifest/{ex}_train.jsonl',encoding='utf-8') if l.strip()]
    assert not any(r.get('sumber')=='dev' for r in e); rows+=e
c=collections.Counter(r['sumber'] for r in rows); print('komposisi', dict(c), 'total', len(rows), flush=True)
random.seed(20260827); sam=random.sample(rows, 200); hilang=[r['audio'] for r in sam if not os.path.exists(r['audio'])]
assert not hilang, ('wav hilang', len(hilang), hilang[:3])
assert 40000 <= len(rows) <= 44000, len(rows)
open('/data/manifest/train_w1.jsonl','w',encoding='utf-8').writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
PY
# --- LM teks: korpus t1 (209 rb) + ref latih, dinormalisasi resmi (kapital dipertahankan), tanpa dev ---
if [ ! -f /data/lm/jv_${NGRAM}g.bin ]; then
  say "LM teks"; python3 - <<'PY' || fail lm-teks
import json, sys
sys.path.insert(0,'/root/job/latih'); from lib_teks import normalize_text
n=0
with open('/data/lm/teks.txt','w',encoding='utf-8') as f:
    for p in ('/root/job/manifest/teks_korpus.jsonl','/data/manifest/train_w1.jsonl'):
        for l in open(p,encoding='utf-8'):
            if not l.strip(): continue
            d=json.loads(l); t=normalize_text(d.get('ref') or d.get('text') or '')
            if t.strip(): f.write(t.strip()+'\n'); n+=1
print('baris LM', n, flush=True); assert n>200000
PY
  /data/lm/bin/lmplz -o $NGRAM --discount_fallback < /data/lm/teks.txt > /data/lm/jv_${NGRAM}g.arpa 2>/tmp/lmplz.log || { tail -5 /tmp/lmplz.log; fail lmplz; }
  /data/lm/bin/build_binary /data/lm/jv_${NGRAM}g.arpa /data/lm/jv_${NGRAM}g.bin >/dev/null 2>&1 || fail build-binary
fi
ls -la /data/lm/jv_${NGRAM}g.bin | awk '{print "LM bin", $5, "B"}'
# --- SMOKE: 64 baris, 6 langkah, eval 8 klip (+LM) ---
say SMOKE; rm -rf /data/train/w1_smoke $OUT/smoke; mkdir -p $OUT/smoke
python /root/job/latih/60_ctc_w2vbert.py train --model "$MODEL" --train /data/manifest/train_w1.jsonl --dev /data/manifest/dev_all.jsonl --out /data/train/w1_smoke \
  --limit 64 --max_steps 6 --bs 2 --grad_acc 1 --save_steps 3 --log_steps 1 --workers 2 --lm /data/lm/jv_${NGRAM}g.bin --alphas 0.5 || fail smoke
[ -f /data/train/w1_smoke/eval.json ] || fail smoke-eval; python3 -c "import json; d=json.load(open('/data/train/w1_smoke/eval.json'))['hasil']; assert all(0<v<=1.2 for v in d.values()), d; print('smoke ok', d)" || fail smoke-nilai
cp /data/train/w1_smoke/eval.json $OUT/smoke/eval.json; rm -rf /data/train/w1_smoke
# --- FULL (resume) ---
# WIPE_TRAIN=1: buang direktori latih (checkpoint teracuni NaN tidak boleh di-resume)
[ "${WIPE_TRAIN:-0}" = 1 ] && rm -rf $TR
say FULL; [ "$LIMIT" != 0 ] && LIM="--limit $LIMIT" || LIM=""
python /root/job/latih/60_ctc_w2vbert.py train --model "$MODEL" --train /data/manifest/train_w1.jsonl --dev /data/manifest/dev_all.jsonl --out $TR \
  --epochs $EPOCHS --lr $LR --bs $BS --grad_acc $GRAD_ACC --save_total_limit 1 --lm /data/lm/jv_${NGRAM}g.bin --alphas 0.3,0.5,0.8 $LIM 2>&1 | tee -a $OUT/train.log; [ "${PIPESTATUS[0]}" = 0 ] || fail full
[ -f $TR/final/.complete ] || fail final
cp $TR/eval.json $TR/hyp_*.tsv $TR/vocab.json $TR/train_info.json $OUT/ 2>/dev/null
G=$(python3 -c "import json; d=json.load(open('$OUT/eval.json'))['hasil']; print(f\"greedy={d['greedy']:.4f} \"+' '.join(f'{k}={v:.4f}' for k,v in d.items() if k!='greedy'))")
aws s3 sync $TR/final "$OUTS3/final" $REG --only-show-errors || fail s3-final
kill $SYNC 2>/dev/null; aws s3 sync /data/out_w1 "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=372 $G runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/W1_W2VBERT_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=372 $G"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
