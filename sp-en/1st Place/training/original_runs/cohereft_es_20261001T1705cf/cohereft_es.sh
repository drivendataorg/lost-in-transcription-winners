#!/bin/bash
# COHEREFT-ES (1 Okt ±16:20 WIB; user "cari model beda keluarga, uji beberapa") — Cohere Transcribe 03-2026 (2B AED, Apache-2.0) FINE-TUNE PENUH di Bangor non-VAL + DS-3
#   (data = resep Whisper-FT v12: bangun_whisper.py jendela 2–28 dtk + sintetis 1130sb) → dekode dev155 + lengan k4/k8/k18 (pemotong paket ≤28 dtk) per checkpoint CEK.
# HIPOTESIS (SEBELUM latih): ZS 1450z3 dev +pasca 27,53 (A 34,94 · B 16,26) ⇒ FT sendiri ≤ 13 (pola Whisper ZS ±29 → FT ±10–11); > 15 ⇒ resep gagal, tutup.
#   Vonis kolam = harness/ganti_whisperft.py blok K6 (pra-daftar JURNAL 14:50: bobot silang {0,06·0,10·0,14}, gerbang biasa) — job ini HANYA hyp.
# DOKCEK: latih_cohere.py (baru; prompt dari processor NATIVE, loss hanya target, gerbang loss awal < 4, smoke 2 langkah dulu) · dekode_zs3.py = probe 1450z3 (lulus) + --mp ·
#   bangun_whisper.py/ujaran.tsv = SALINAN whisperft_es (v12) · bangun_unit*.py = SALINAN zsbaru3_es · bobot = mirror evewashere (sha256 model.safetensors DIGERBANG = resmi CohereLabs).
#   venv torch 2.11 cu128 + transformers 5.8.1 (Cohere native; FA2 ditolak model ⇒ sdpa, dilaporkan ke user 1 Okt).
# Env: RUNID, LANGKAH (600), SIMPAN (200), CEK ("400,600"), SYN_RUNS (20260924T1130sb), LR (1e-5). RESUME: latih lanjut dari langkah_* + optim.pt; dekode skip-done per id.
# Marker COHEREFT_ES_DONE (n=) / COHEREFT_ES_FAIL (alasan=).
set -u -o pipefail
RUNID="${RUNID:?RUNID wajib}"; NAME=cohereft_es; S3=s3://lomba-arsip-khafid-2026/lomba/es; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME/$RUNID; W=/data/coh; VC=/data/venv_coh; MD=/data/models/cohere; P8=$S3/v2/panjang8_es
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
LANGKAH="${LANGKAH:-600}"; SIMPAN="${SIMPAN:-200}"; CEK="${CEK:-400,600}"; LR="${LR:-1e-5}"; SHA_RESMI=987bd3e141c7bfdb5a78f5db11397ee7737308357e6cc0a3f36a4979b158137a
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/COHEREFT_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/data/hf PYTORCH_ALLOC_CONF=expandable_segments:True
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/COHEREFT_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
source $JOB/lib_job.sh || fail lib-job
lj_mount
mkdir -p $OUT $W; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) langkah=$LANGKAH simpan=$SIMPAN cek=$CEK lr=$LR"
lj_disk_gate 100 "venv 10 + model 4 + bobot 3×8 (fp32) + optim 2×16 + miami 3 + jendela 3 + DS-3 2 + lengan 3"
AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AV" -ge 100 ] || fail=disk fail "disk /data ${AV}G<100G"
nvidia-smi conf-compute -srs 1 2>/dev/null || true
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
say deps; lj_deps_dasar
[ -f $VC/.ok ] || { rm -rf $VC; python3 -m venv $VC && $VC/bin/pip install -q --upgrade pip && lj_torch_fa2 $VC && \
  $VC/bin/pip install -q "transformers==5.8.1" protobuf sentencepiece accelerate soundfile librosa numpy "huggingface_hub[hf_transfer]" && touch $VC/.ok; } || fail deps-pip
# 1 Okt (1630cf: FA2 ImportError — wheel tak terpasang di venv ini): pasang wheel FA2 prebuilt (aturan user); model boleh tetap menolak ⇒ sdpa dilaporkan
$VC/bin/python -c "import flash_attn" 2>/dev/null || $VC/bin/pip install -q --no-deps "$FA_WHL" einops || fail fa2-wheel
$VC/bin/python -c "import torch, transformers; from transformers import CohereAsrForConditionalGeneration; assert torch.cuda.is_available(); print('deps', torch.__version__, transformers.__version__)" | tee -a $LOG || fail deps-impor
$VC/bin/python -m pip freeze > $OUT/freeze_venv_coh.txt
[ -f $MD/.ok ] || { $VC/bin/python -c "from huggingface_hub import snapshot_download as s; s('evewashere/cohere-transcribe-03-2026-ungated', local_dir='$MD', ignore_patterns=['assets/*','demo/*'])" >> $LOG 2>&1 && touch $MD/.ok; } || fail unduh-model
[ "$(sha256sum $MD/model.safetensors | cut -c1-64)" = "$SHA_RESMI" ] || fail sha-bobot-beda-resmi
say "bobot = resmi (sha256 cocok)"
say data
[ -f /data/miami/.ok ] || { aws s3 cp $S3L/miami/miami.tar.gz /data/miami.tar.gz $REG --only-show-errors && mkdir -p /data/miami && tar -xzf /data/miami.tar.gz -C /data/miami && rm -f /data/miami.tar.gz && touch /data/miami/.ok; } || fail data-miami
[ -f $W/wdata/.ok ] || { $VC/bin/python $JOB/bangun_whisper.py --ujaran $JOB/ujaran.tsv --audio /data/miami --out $W/wdata > $OUT/data.txt 2>&1 && touch $W/wdata/.ok; } || { tail -5 $OUT/data.txt; fail bangun-data; }
grep SELESAI $OUT/data.txt | tee -a $LOG; TB=$W/wdata/train_whisper.jsonl; [ "$(grep -c . $TB)" -ge 3000 ] || fail data-bangor-kurang
DATA=$TB
for SR in $(echo ${SYN_RUNS:-20260924T1130sb} | tr ',' ' '); do
  ST1=$S3/synaudio_siap_$SR.tar
  if [ ! -f /data/synaudio/$SR/.ok ]; then
    SZ=$(aws s3 ls "$ST1" $REG | awk '{print $3}'); [ -n "$SZ" ] && [ "$SZ" -gt 100000000 ] || fail "syn-tar-b2 $SR sz=${SZ:-kosong}"
    lj_unduh_besar "$ST1" /data/syn.tar "$SZ" "$REG" || fail "unduh-syn $SR"; mkdir -p /data/synaudio && tar -xf /data/syn.tar -C /data/synaudio || fail "syn-ekstrak $SR"; rm -f /data/syn.tar
    touch /data/synaudio/$SR/.ok
  fi
  SM=/data/synaudio/$SR/train_synaudio_qc.jsonl; [ "$(grep -c . $SM)" -ge 1500 ] || fail "syn-manifest-kurang $SR"
  $VC/bin/python - $SM $W/syn_$SR.jsonl $SR <<'PY' | tee -a $LOG || fail "syn-konversi $SR"
import json, os, sys
n = hil = pj = 0
with open(sys.argv[2], 'w', encoding='utf-8') as fo:
    for r in map(json.loads, open(sys.argv[1], encoding='utf-8')):
        if not (os.path.exists(r['audio']) and os.path.getsize(r['audio']) > 0): hil += 1; continue
        if r.get('duration', 99) > 29.5: pj += 1; continue
        ref = (r.get('ref') or r['text'].split('<asr_text>')[-1]).strip()
        if ref: fo.write(json.dumps({'audio': r['audio'], 'ref': ref, 'tag': 'syn', 'duration': r['duration']}, ensure_ascii=False) + '\n'); n += 1
print(f'sintetis {sys.argv[3]} n={n} · wav hilang {hil} · >29,5 dtk {pj}'); sys.exit(1 if hil or n < 1200 else 0)
PY
  DATA=$DATA,$W/syn_$SR.jsonl
done
[ -f /data/dev/.ok ] || { aws s3 cp "$S3/enspa_dev.tar.gz" /data/enspa_dev.tar.gz $REG --only-show-errors && mkdir -p /data/dev && tar -xzf /data/enspa_dev.tar.gz -C /data/dev && rm -f /data/enspa_dev.tar.gz && touch /data/dev/.ok; } || fail unduh-devset
KL=$(dirname "$(find /data/dev -name '*.mp3' | head -1)"); [ "$(ls $KL/*.mp3 | wc -l)" = 155 ] || fail devset-bukan-155
mkdir -p /data/devwav; for f in $KL/*.mp3; do b=$(basename $f .mp3); [ -f /data/devwav/$b.wav ] || ffmpeg -nostdin -loglevel error -y -i $f -ac 1 -ar 16000 /data/devwav/$b.wav || fail "wav $b"; done
[ "$(ls /data/devwav/*.wav | wc -l)" = 155 ] || fail devwav-bukan-155
mkdir -p $W/man
aws s3 cp $P8/20260923T1429fs4/out/manifest.jsonl $W/man/man_k4.jsonl $REG --only-show-errors || fail man-k4
aws s3 cp $P8/20260922T1855fs/out/manifest.jsonl $W/man/man_k8.jsonl $REG --only-show-errors || fail man-k8
aws s3 cp $P8/20260922T2100k18/out/manifest.jsonl $W/man/man_k18.jsonl $REG --only-show-errors || fail man-k18
[ -f $W/lengan/peta.json ] || $VC/bin/python $JOB/bangun_unit.py --wav /data/devwav --man $W/man --out $W/lengan --model tanpa-model --potong 28 > $OUT/bangun_lengan.txt 2>&1 || { tail -5 $OUT/bangun_lengan.txt; fail bangun-lengan; }
$VC/bin/python - $W <<'PY' | tee -a $LOG || fail daftar-dekode
import json, os, sys
w = sys.argv[1]; peta = json.load(open(os.path.join(w, 'lengan', 'peta.json')))
dev = sorted(f[:-4] for f in os.listdir('/data/devwav') if f.endswith('.wav')); assert len(dev) == 155
open(os.path.join(w, 'dev.jsonl'), 'w').write(''.join(json.dumps({'id': i, 'audio': f'/data/devwav/{i}.wav'}) + '\n' for i in dev))
for ln in ('k4', 'k8', 'k18'):
    rows = []
    for i, us in sorted(peta[ln]['utuh'].items()):
        assert len(us) == 1, (ln, i); rows.append({'id': i, 'audio': us[0]})
    open(os.path.join(w, f'{ln}.jsonl'), 'w').write(''.join(json.dumps(r) + '\n' for r in rows)); print(f'daftar {ln}: {len(rows)} klip utuh')
print('daftar dev: 155 klip')
PY
say "SMOKE latih (2 langkah)"; rm -rf $W/smoke
$VC/bin/python $JOB/latih_cohere.py --model $MD --data $DATA --out $W/smoke --langkah 2 --simpan 2 --bs 4 --ga 1 --smoke --lr $LR > $OUT/smoke_latih.txt 2>&1 || { tail -15 $OUT/smoke_latih.txt | cut -c1-300; fail smoke-latih; }
grep -E "prompt|ATENSI|kunci|loss|SELESAI" $OUT/smoke_latih.txt | tee -a $LOG; rm -rf $W/smoke
say "LATIH $LANGKAH langkah"
$VC/bin/python $JOB/latih_cohere.py --model $MD --data $DATA --out $W/ft --langkah $LANGKAH --simpan $SIMPAN --lr $LR > $OUT/latih.txt 2>&1 || { tail -15 $OUT/latih.txt | cut -c1-300; fail latih; }
grep -aE "SELESAI|loss langkah pertama" $OUT/latih.txt | tee -a $LOG
for c in $(echo $CEK | tr ',' ' '); do
  CK=$W/ft/langkah_$c; [ -f $CK/config.json ] || fail "checkpoint-$c-tak-ada"
  for f in dev k4 k8 k18; do
    say "DEKODE cft$c $f"
    timeout 3600 $VC/bin/python $JOB/dekode_zs3.py --model cohere_es --mp $CK --daftar $W/$f.jsonl --keluar $OUT/${f}_cft$c.jsonl > $OUT/dekode_cft${c}_$f.txt 2>&1 || { tail -15 $OUT/dekode_cft${c}_$f.txt | cut -c1-300; fail "dekode-cft$c-$f"; }
    grep -E "SELESAI" $OUT/dekode_cft${c}_$f.txt | tee -a $LOG
    [ "$(grep -c . $OUT/${f}_cft$c.jsonl)" = "$(grep -c . $W/$f.jsonl)" ] || fail "cft$c-$f-kurang"
    aws s3 cp $OUT/${f}_cft$c.jsonl "$OUTS3/out/" $REG --only-show-errors
  done
done
say "unggah 2 checkpoint terakhir (aturan simpan 2) ke B2"
for d in $(ls -d $W/ft/langkah_* | sort -t_ -k2 -n | tail -2); do aws s3 sync $d "$OUTS3/ckpt/$(basename $d)/" $REG --only-show-errors --exclude optim.pt || fail s3-ckpt; done
N=0; for f in $OUT/*_cft*.jsonl; do N=$((N + $(grep -c . $f))); done
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$N cek=$CEK runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/COHEREFT_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
