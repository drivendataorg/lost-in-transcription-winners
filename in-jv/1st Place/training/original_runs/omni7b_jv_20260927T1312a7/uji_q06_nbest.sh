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
#    /data/wav/dev/<id>.wav.
#  - Struktur cek disk / mount / marker / DENYUT-DISK / poweroff disalin dari jobs/uji_rover_qwen.sh
#    (terbukti terbang 13 Sep 00:45), termasuk konvensi penanda `fail=disk` yang dicari praterbang.
#  - Model 0.6B diunduh lewat huggingface_hub.snapshot_download ke /data/models/q06 (bukan di zip).
set -u
RUNID="${RUNID:-ujiQ061}"; LIMIT="${LIMIT:-0}"; BEAMS="${BEAMS:-16}"
NAME=uji_q06_nbest; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out/uji_q06
MID="${MID:-Qwen/Qwen3-ASR-0.6B}"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/UJI_Q06_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
if [ -e /dev/disk/by-id/google-data ]; then DEV=/dev/disk/by-id/google-data; else
  ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done; fi
[ -n "$DEV" ] || fail no-data-disk; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT; AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 15 ] || fail=disk fail "disk /data ${AVAIL}G<15G"
say "disk sisa ${AVAIL}G"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
say deps; [ -f /data/venv_train/.ok ] || fail venv-train-tidak-ada
export PATH=/data/venv_train/bin:$PATH; export HF_HOME=/data/hf
python -c "import torch; from qwen_asr import Qwen3ASRModel; assert torch.cuda.is_available()" || fail deps-cuda
say "dev_all.jsonl + wav dev"
aws s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev
MD=$(ls -d /data/wav/dev 2>/dev/null | head -1); [ -n "$MD" ] || fail wav-dev-tidak-ada
say "model $MID"
Q6=/data/models/q06
if [ ! -f $Q6/config.json ]; then mkdir -p $Q6; python - <<PY || fail unduh-q06
from huggingface_hub import snapshot_download
snapshot_download("$MID", local_dir="$Q6")
PY
fi
say "SMOKE 3 klip"; NQ=$(grep -c . $OUT/dev_all.jsonl); say "dev $NQ klip"
python /root/job/latih/40_nbest.py --ckpt $Q6 --manifest $OUT/dev_all.jsonl --out $OUT/nbest_q06_smoke.jsonl --beams 2 --samples 0 --limit 3 >> $LOG 2>&1 || fail smoke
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
  python /root/job/latih/40_nbest.py --ckpt $Q6 --manifest $OUT/dev_all.jsonl --out $OUT/nbest_q06.jsonl --beams "$BEAMS" --samples 0 $LIM >> $LOG 2>&1 || fail full
fi
N=$(grep -c . $OUT/nbest_q06.jsonl); [ "$N" -ge 300 ] || fail "hasil hanya $N baris"
python -c "
import json
r=[json.loads(l) for l in open('$OUT/nbest_q06.jsonl')]
print('klip', len(r), 'kandidat rata2', round(sum(len(x['cands']) for x in r)/len(r),1))
" >> $LOG 2>&1
kill $SYNC 2>/dev/null
aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$N runid=$RUNID model=$MID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/UJI_Q06_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
