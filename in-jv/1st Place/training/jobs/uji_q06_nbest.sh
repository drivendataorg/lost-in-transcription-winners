#!/bin/bash
# UJI-Q06 — panen n-best dev dari Qwen3-ASR-0.6B ZERO-SHOT (belum pernah disentuh; jurnal 28 Agu).
# Tujuan: mengukur KOMPLEMENTERITAS kolam (bukan WER-nya sendiri). Kolam kita sekarang hanya 16 beam
# dari SATU model + hipotesis W1; bukti malam 13 Sep: oracle pilih-satu 0,1552 > sasaran dev 0,152,
# jadi sasaran papan <=0,21 MUSTAHIL lewat pemilih — kolam wajib lebih kaya. Anggota ke-2 harus
# BENAR-BENAR berbeda pra-latih; 0.6B adalah versi kecil dari keluarga yang sama (probe murah, $1).
# Env: RUNID (wajib). Marker UJI_Q06_DONE/FAIL-<RUNID>. Perkiraan 15-25 menit RTXPRO.
#
# DOKCEK (13 Sep 2026, dibaca dari sumber sebelum menulis berkas ini, bukan dari ringkasan):
#  - jobs/latih/40_nbest.py: CLI `--ckpt --manifest --out --lang --beams --samples --temp --limit --max_new
#    --batch --lp --segmen`; keluaran jsonl {id, cands:[{text, score, kind}]}; RESUME-SADAR ("resumable,
#    DENYUT tiap 16 klip"); model dimuat lewat Qwen3ASRModel.from_pretrained(ckpt) → path LOKAL diterima.
#  - uji_pemilih/dev_all.jsonl: 372 baris, kunci antara lain {id, audio, ref, duration, sumber}; audio =
#    $LIT_DATA/wav/dev/<id>.wav.
#  - Struktur cek disk / marker / DENYUT-DISK / exit 0 disalin dari jobs/uji_rover_qwen.sh
#    (terbukti terbang 13 Sep 00:45), termasuk konvensi penanda `fail=disk` yang dicari praterbang.
#  - Model 0.6B diunduh lewat huggingface_hub.snapshot_download ke $LIT_DATA/models/q06 (bukan di zip).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:-ujiQ061}"; LIMIT="${LIMIT:-0}"; BEAMS="${BEAMS:-16}"
NAME=uji_q06_nbest; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out/uji_q06
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
MID="${MID:-Qwen/Qwen3-ASR-0.6B}"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/UJI_Q06_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }

mkdir -p $OUT; AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 15 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<15G"
say "disk sisa ${AVAIL}G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say deps; [ -f $LIT_DATA/venv_train/.ok ] || fail venv-train-tidak-ada
export PATH=$LIT_DATA/venv_train/bin:$PATH; export HF_HOME=$LIT_DATA/hf
python -c "import torch; from qwen_asr import Qwen3ASRModel; assert torch.cuda.is_available()" || fail deps-cuda
say "dev_all.jsonl + wav dev"
lit_s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev
MD=$(ls -d $LIT_DATA/wav/dev 2>/dev/null | head -1); [ -n "$MD" ] || fail wav-dev-tidak-ada
say "model $MID"
Q6=$LIT_DATA/models/q06
if [ ! -f $Q6/config.json ]; then mkdir -p $Q6; python - <<PY || fail unduh-q06
from huggingface_hub import snapshot_download
snapshot_download("$MID", local_dir="$Q6")
PY
fi
say "SMOKE 3 klip"; NQ=$(grep -c . $OUT/dev_all.jsonl); say "dev $NQ klip"
python $JOB/latih/40_nbest.py --ckpt $Q6 --manifest $OUT/dev_all.jsonl --out $OUT/nbest_q06_smoke.jsonl --beams 2 --samples 0 --limit 3 >> $LOG 2>&1 || fail smoke
NS=$(grep -c . $OUT/nbest_q06_smoke.jsonl); [ "$NS" -ge 3 ] || fail "smoke hanya $NS baris"
python -c "
import json
r=[json.loads(l) for l in open('$OUT/nbest_q06_smoke.jsonl')]
assert all(x.get('cands') for x in r), 'smoke: tak ada kandidat'
print('smoke OK', [len(x['cands']) for x in r])
" >> $LOG 2>&1 || fail smoke-isi
say "FULL beams=$BEAMS"
[ "$LIMIT" != 0 ] && LIM="--limit $LIMIT" || LIM=""
N0=$( [ -f $OUT/nbest_q06.jsonl ] && grep -c . $OUT/nbest_q06.jsonl || echo 0 )
if [ "$N0" -ge 300 ]; then
  say "skip-done: hasil lengkap sudah ada ($N0 baris) — dekode dilewati (resume lintas instance)"
else
  say "resume: mulai dari $N0 baris yang sudah ada"
  python $JOB/latih/40_nbest.py --ckpt $Q6 --manifest $OUT/dev_all.jsonl --out $OUT/nbest_q06.jsonl --beams "$BEAMS" --samples 0 $LIM >> $LOG 2>&1 || fail full
fi
N=$(grep -c . $OUT/nbest_q06.jsonl); [ "$N" -ge 300 ] || fail "hasil hanya $N baris"
python -c "
import json
r=[json.loads(l) for l in open('$OUT/nbest_q06.jsonl')]
print('klip', len(r), 'kandidat rata2', round(sum(len(x['cands']) for x in r)/len(r),1))
" >> $LOG 2>&1
kill $SYNC 2>/dev/null
lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$N runid=$RUNID model=$MID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/UJI_Q06_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
