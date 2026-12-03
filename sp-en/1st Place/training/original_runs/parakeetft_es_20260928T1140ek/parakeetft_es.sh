#!/bin/bash
# PARAKEET-FT ES (28 Sep; perintah user "ok gas, pakai tuas terbesar lalu buat agar maksimal") — keluarga ke-4 TRANSDUSER yang KUAT.
# DASAR BUKTI: (1) tuas papan terbesar kita = keluarga arsitektur baru (v4b→v5 −0,0125 Whisper · v5→v6 −0,0060 VibeVoice; transfer dev→papan 1,4–1,8×);
#   (2) keluarga yg LEMAH tak menolong di kolam jenuh (Parakeet ZS 26,07 +0,04 · VibeVoice-LoRA +0,11), tapi Whisper ZS 29 → FT 8,93 memberi v12
#   −0,18 dev / −0,43 k8 ⇒ yang bernilai = arsitektur BEDA yang di-FT sampai KUAT. Parakeet-FT belum pernah dicoba; transduser tak berhalusinasi/menerjemahkan.
# HIPOTESIS (ditulis 28 Sep SEBELUM latih): Parakeet-FT sendiri di dev ≤ 14 (ZS 26,07); sbg keluarga ke-4 (bobot 0,12) di kolam v12 dev 7,79 → ≤ 7,69.
# GERBANG PAKAI (pra-daftar 6, dinilai CPU di harness/tambah_parakeet.py): checkpoint c* = WER Parakeet SENDIRI terendah di dev; keluarga Parakeet bobot 0,12
#   (keluarga lain ×0,88) ⇒ PAKAI bila Δ dev ≤ −0,10 DAN lipatan A < 0 DAN B < 0 DAN k4, k8, k18 masing-masing ≤ 0 DAN rerata ketiga lengan ≤ −0,10.
#   Parakeet-FT sendiri > 20 di dev ⇒ resep gagal (bukan tuas ditutup). Kemasan (TorchScript, runtime tanpa NeMo) dikerjakan HANYA bila gerbang lolos.
# DATA: jendela Bangor non-VAL 2–28 dtk = bangun_whisper.py (SALINAN whisperft_es, teruji) + DS-3 (1130sb) — sama persis dgn Whisper-FT ⇒ dev & VAL bersih.
# DOKCEK: venv = nemo_es (torch 2.7.1 cu128 + nemo_toolkit[asr] 2.4.0, terbukti 23 Sep 1031nm); dekode_parakeet.py = SALINAN dekode_nemo.py (+restore_from .nemo);
#   bangun_unit.py = SALINAN (lengan panjang dari manifest B2, gerbang durasi ±0,05 dtk); latih = Lightning Trainer + setup_training_data/optimization NeMo.
#   Atensi FastConformer rel-pos milik NeMo: FA2 tak tersedia utk arsitektur ini (diberitahukan ke user).
# Env: RUNID (wajib), LANGKAH (500), CEK ("250,500"), LR (5e-5), SYN (1); mode EKSPOR=<c,…> + EKSPOR_DARI=<RUNID> (ekspor + uji kesetaraan runtime). Marker PARAKEETFT_ES_DONE (n=) / PARAKEETFT_ES_FAIL (alasan=).
# RESUME/skip-done: venv/data bertanda .ok; checkpoint .nemo yang sudah ada tak dilatih ulang; dekode skip-done per baris.
set -u -o pipefail
RUNID="${RUNID:?RUNID wajib}"; NAME=parakeetft_es; S3=s3://lomba-arsip-khafid-2026/lomba/es; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME/$RUNID; W=/data/pft
LANGKAH="${LANGKAH:-500}"; CEK="${CEK:-250,500}"; LR="${LR:-5e-5}"; SYN="${SYN:-1}"
V=/data/venv_nemo; P8=$S3/v2/panjang8_es; PARK=nvidia/parakeet-tdt-0.6b-v3
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/PARAKEETFT_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/data/hf PYTORCH_ALLOC_CONF=expandable_segments:True
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/PARAKEETFT_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
source $JOB/lib_job.sh || fail lib-job
lj_mount
mkdir -p $OUT $W; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) langkah=$LANGKAH cek=$CEK lr=$LR syn=$SYN"
# 28 Sep (1135ek FAIL disk 37<40 di volume yang SUDAH berisi): kebutuhan dihitung dari yang BELUM ada (aturan lj_disk_gate)
PERLU=40; [ -f $V/.ok ] && PERLU=$((PERLU-12)); [ -f /data/miami/.ok ] && PERLU=$((PERLU-3)); [ -f $W/wdata/.ok ] && PERLU=$((PERLU-3))
[ -f /data/synaudio/20260924T1130sb/.ok ] && PERLU=$((PERLU-2)); [ -n "${EKSPOR:-}" ] && PERLU=$((PERLU-5+10))   # ekspor: tanpa ckpt latih baru; + venv_rt 8 + ekspor 2×2,5
lj_disk_gate $PERLU "sisa kebutuhan (venv 12 · model 2,5 · miami 3 · jendela 3 · DS-3 2 · ckpt 5 · lengan 3 · ekspor/venv_rt 10) dikurangi yang sudah ada"
AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AV" -ge $PERLU ] || fail=disk fail "disk /data ${AV}G<${PERLU}G"
nvidia-smi conf-compute -srs 1 2>/dev/null || true
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
say deps; lj_deps_dasar
apt-get -qq install -y libsndfile1 >/dev/null 2>&1 || fail apt-libsndfile   # = nemo_es (terbukti)
[ -f $V/.ok ] || { rm -rf $V; python3 -m venv $V && $V/bin/pip install -q --upgrade pip setuptools wheel && \
  $V/bin/pip install -q "torch==2.7.1" "torchaudio==2.7.1" --index-url https://download.pytorch.org/whl/cu128 && \
  $V/bin/pip install -q "nemo_toolkit[asr]==2.4.0" "huggingface_hub[hf_transfer]" soundfile librosa && touch $V/.ok; } || fail deps-pip
# 28 Sep (1024pk FAIL smoke-latih): numba 0.67 (terbaru, terpasang otomatis) tak cocok dgn kernel loss TDT NeMo 2.4 ("Signature mismatch" di gpu_rnnt) ⇒ kunci 0.61.2
$V/bin/python -c "import numba; assert numba.__version__=='0.61.2'" 2>/dev/null || $V/bin/pip install -q "numba==0.61.2" || fail deps-numba
$V/bin/python -c "import torch, lightning; from nemo.collections.asr.models import ASRModel; assert torch.cuda.is_available(); import nemo, numba; assert numba.__version__=='0.61.2'; print('deps', numba.__version__, torch.__version__, nemo.__version__, lightning.__version__)" >> $LOG 2>&1 || fail deps-impor
$V/bin/python -m pip freeze > $OUT/freeze_venv_nemo.txt
# --- data latih: Bangor non-VAL jendela ≤29,5 dtk (+ DS-3) ---
say data
[ -f /data/miami/.ok ] || { aws s3 cp $S3L/miami/miami.tar.gz /data/miami.tar.gz $REG --only-show-errors && mkdir -p /data/miami && tar -xzf /data/miami.tar.gz -C /data/miami && rm -f /data/miami.tar.gz && touch /data/miami/.ok; } || fail data-miami
[ -f $W/wdata/.ok ] || { $V/bin/python $JOB/bangun_whisper.py --ujaran $JOB/ujaran.tsv --audio /data/miami --out $W/wdata > $OUT/data.txt 2>&1 && touch $W/wdata/.ok; } || { tail -5 $OUT/data.txt; fail bangun-data; }
grep SELESAI $OUT/data.txt | tee -a $LOG; TB=$W/wdata/train_whisper.jsonl; [ "$(grep -c . $TB)" -ge 3000 ] || fail data-bangor-kurang
DATA=$TB
if [ "$SYN" = 1 ]; then
  SR=20260924T1130sb; ST1=$S3/synaudio_siap_$SR.tar
  if [ ! -f /data/synaudio/$SR/.ok ]; then
    SZ=$(aws s3 ls "$ST1" $REG | awk '{print $3}'); [ -n "$SZ" ] && [ "$SZ" -gt 100000000 ] || fail "syn-tar-b2 sz=${SZ:-kosong}"
    lj_unduh_besar "$ST1" /data/syn.tar "$SZ" "$REG" || fail unduh-syn; mkdir -p /data/synaudio && tar -xf /data/syn.tar -C /data/synaudio || fail syn-ekstrak; rm -f /data/syn.tar
    touch /data/synaudio/$SR/.ok
  fi
  SM=/data/synaudio/$SR/train_synaudio_qc.jsonl; [ "$(grep -c . $SM)" -ge 1500 ] || fail syn-manifest-kurang
  $V/bin/python - $SM $W/syn.jsonl <<'PY' | tee -a $LOG || fail syn-konversi
import json, os, sys
n = hil = pj = 0
with open(sys.argv[2], 'w', encoding='utf-8') as fo:
    for r in map(json.loads, open(sys.argv[1], encoding='utf-8')):
        if not (os.path.exists(r['audio']) and os.path.getsize(r['audio']) > 0): hil += 1; continue
        if r.get('duration', 99) > 29.5: pj += 1; continue
        ref = (r.get('ref') or r['text'].split('<asr_text>')[-1]).strip()
        if ref: fo.write(json.dumps({'audio': r['audio'], 'ref': ref, 'tag': 'syn', 'duration': r['duration']}, ensure_ascii=False) + '\n'); n += 1
print(f'sintetis DS-3 utk Parakeet n={n} · wav hilang {hil} · >29,5 dtk {pj}'); sys.exit(1 if hil or n < 1200 else 0)
PY
  DATA=$DATA,$W/syn.jsonl
fi
# --- dev wav 16k + lengan panjang (utuh) dari manifest B2 --- (SALINAN whisperft_es)
[ -f /data/dev/.ok ] || { aws s3 cp "$S3/enspa_dev.tar.gz" /data/enspa_dev.tar.gz $REG --only-show-errors && mkdir -p /data/dev && tar -xzf /data/enspa_dev.tar.gz -C /data/dev && rm -f /data/enspa_dev.tar.gz && touch /data/dev/.ok; } || fail unduh-devset
KL=$(dirname "$(find /data/dev -name '*.mp3' | head -1)"); [ "$(ls $KL/*.mp3 | wc -l)" = 155 ] || fail "devset-klip-bukan-155"
mkdir -p /data/devwav; for f in $KL/*.mp3; do b=$(basename $f .mp3); [ -f /data/devwav/$b.wav ] || ffmpeg -nostdin -loglevel error -y -i $f -ac 1 -ar 16000 /data/devwav/$b.wav || fail "wav $b"; done
[ "$(ls /data/devwav/*.wav | wc -l)" = 155 ] || fail devwav-bukan-155
mkdir -p $W/man
aws s3 cp $P8/20260923T1429fs4/out/manifest.jsonl $W/man/man_k4.jsonl $REG --only-show-errors || fail man-k4
aws s3 cp $P8/20260922T1855fs/out/manifest.jsonl $W/man/man_k8.jsonl $REG --only-show-errors || fail man-k8
aws s3 cp $P8/20260922T2100k18/out/manifest.jsonl $W/man/man_k18.jsonl $REG --only-show-errors || fail man-k18
[ -f $W/lengan/peta.json ] || { $V/bin/python $JOB/bangun_unit.py --wav /data/devwav --man $W/man --out $W/lengan --model tanpa-omni --potong 28 > $OUT/bangun_lengan.txt 2>&1; } || { tail -5 $OUT/bangun_lengan.txt; fail bangun-lengan; }
$V/bin/python - $W <<'PY' | tee -a $LOG || fail daftar-dekode
import json, os, sys
w = sys.argv[1]; peta = json.load(open(os.path.join(w, 'lengan', 'peta.json')))
dev = sorted(f[:-4] for f in os.listdir('/data/devwav') if f.endswith('.wav')); assert len(dev) == 155
open(os.path.join(w, 'dev.jsonl'), 'w').write(''.join(json.dumps({'id': i, 'audio': f'/data/devwav/{i}.wav'}) + '\n' for i in dev))
for ln, v in peta.items():
    rows = []
    for i, us in sorted(v['utuh'].items()):
        assert len(us) == 1, (ln, i); rows.append({'id': i, 'audio': us[0]})
    open(os.path.join(w, f'{ln}.jsonl'), 'w').write(''.join(json.dumps(r) + '\n' for r in rows)); print(f'daftar {ln}: {len(rows)} klip utuh')
print('daftar dev: 155 klip')
PY
# 28 Sep: EKSPOR="<c1,c2>" + EKSPOR_DARI=<RUNID sumber> ⇒ TANPA latih: checkpoint .nemo & hyp NeMo dari B2 run sumber → ekspor_parakeet.py (venv NeMo)
#   → uji_setara.py di venv SETARA RUNTIME (torch 2.11 cu128 + transformers 4.57.6 = pola whisperft_es) dev155 + k18 → dir ekspor ke B2 (ekspor_<c>/).
if [ -n "${EKSPOR:-}" ]; then
  SRC=$S3/v2/$NAME/${EKSPOR_DARI:?EKSPOR_DARI wajib}; VR=/data/venv_rt
  [ -f $VR/.ok ] || { rm -rf $VR; python3 -m venv $VR && $VR/bin/pip install -q --upgrade pip && $VR/bin/pip install -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
    $VR/bin/pip install -q "transformers==4.57.6" safetensors soundfile librosa numpy && touch $VR/.ok; } || fail deps-venv-rt
  $VR/bin/python -c "import torch, transformers; from transformers.models.parakeet.modeling_parakeet import ParakeetEncoder; assert torch.cuda.is_available() and transformers.__version__=='4.57.6'" || fail deps-cek-rt
  $VR/bin/python -m pip freeze > $OUT/freeze_venv_rt.txt
  cp /root/job/parakeet_rt.py $OUT/ 2>/dev/null || fail parakeet-rt-tak-ada
  for c in $(echo $EKSPOR | tr ',' ' '); do
    [ -s $W/ek/langkah_$c.nemo ] || { mkdir -p $W/ek && aws s3 cp $SRC/ckpt/langkah_$c.nemo $W/ek/langkah_$c.nemo $REG --only-show-errors; } || fail "s3-ckpt-$c"
    for f in dev k4 k8 k18; do aws s3 cp $SRC/out/${f}_ft$c.jsonl $W/ek/nemo_${f}_ft$c.jsonl $REG --only-show-errors || fail "s3-hyp-$f-$c"; done
    timeout 1800 $V/bin/python $JOB/ekspor_parakeet.py --nemo $W/ek/langkah_$c.nemo --out $W/ek/ekspor_$c > $OUT/ekspor_$c.txt 2>&1 || { tail -20 $OUT/ekspor_$c.txt; fail "ekspor-$c"; }
    grep -E "^encoder|^preprocessor|EKSPOR-OK" $OUT/ekspor_$c.txt | cut -c1-400 | tee -a $LOG
    for f in dev k4 k8 k18; do
      timeout 3600 $VR/bin/python $JOB/uji_setara.py --ekspor $W/ek/ekspor_$c --daftar $W/$f.jsonl --nemo $W/ek/nemo_${f}_ft$c.jsonl --nama ${f}_ft$c --kemas $JOB --keluar $OUT/${f}_rt$c.jsonl > $OUT/setara_${f}_$c.txt 2>&1 || { tail -20 $OUT/setara_${f}_$c.txt; fail "setara-$f-$c"; }
      grep -E "SETARA|transformers" $OUT/setara_${f}_$c.txt | tee -a $LOG
    done
    aws s3 sync $W/ek/ekspor_$c "$OUTS3/ekspor_$c/" $REG --only-show-errors || fail "s3-ekspor-$c"
  done
  kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
  echo "DONE n=$(grep -h '^SETARA' $OUT/setara_*.txt | grep -c LULUS) ekspor=$EKSPOR dari=$EKSPOR_DARI $(grep -h '^SETARA' $OUT/setara_*.txt | tr '\n' ' ' | cut -c1-300) runid=$RUNID" > /tmp/done.txt
  aws s3 cp /tmp/done.txt "$MARK/PARAKEETFT_ES_DONE-$RUNID" $REG || fail s3-marker
  say "DONE ekspor"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 0
fi
dekode(){   # $1 model (.nemo / HF id), $2 tag — dev (batch 8) + 3 lengan utuh (batch 1; klip s/d ±6 mnt, atensi penuh)
  $V/bin/python $JOB/dekode_parakeet.py --model $1 --dev $W/dev.jsonl --out $OUT/dev_$2.jsonl --batch 8 >> $OUT/dekode_$2.txt 2>&1 || return 1
  [ "$(grep -c . $OUT/dev_$2.jsonl)" = 155 ] || return 1
  for ln in k4 k8 k18; do
    $V/bin/python $JOB/dekode_parakeet.py --model $1 --dev $W/$ln.jsonl --out $OUT/${ln}_$2.jsonl --batch 1 >> $OUT/dekode_$2.txt 2>&1 || return 1
    [ "$(grep -c . $OUT/${ln}_$2.jsonl)" = "$(grep -c . $W/$ln.jsonl)" ] || return 1
  done
}
# --- SMOKE: latih 2 langkah → simpan .nemo → dekode 3 klip dev (seluruh rantai sebelum latih penuh) ---
say SMOKE
head -8 $TB > $W/smoke.jsonl
timeout 1800 $V/bin/python $JOB/latih_parakeet.py --data $W/smoke.jsonl --out $W/smoke --langkah 2 --cek 2 --bs 2 --ga 1 --warmup 1 --lr $LR --smoke > $OUT/smoke_latih.txt 2>&1 || { tail -30 $OUT/smoke_latih.txt; fail smoke-latih; }
grep -E "loss langkah pertama|param|SELESAI" $OUT/smoke_latih.txt | tee -a $LOG
head -3 $W/dev.jsonl > $W/smoke_dev.jsonl
timeout 900 $V/bin/python $JOB/dekode_parakeet.py --model $W/smoke/langkah_2.nemo --dev $W/smoke_dev.jsonl --out $W/smoke_hyp.jsonl --batch 3 > $OUT/smoke_dekode.txt 2>&1 || { tail -20 $OUT/smoke_dekode.txt; fail smoke-dekode; }
[ "$(grep -c . $W/smoke_hyp.jsonl)" = 3 ] || fail smoke-dekode-bukan-3
rm -rf $W/smoke $W/smoke_hyp.jsonl
# --- ZS pembanding (dev + lengan; cepat) ---
say "DEKODE zs"; dekode $PARK zs || { tail -20 $OUT/dekode_zs.txt; fail dekode-zs; }
# --- LATIH penuh ---
LAST=$(echo $CEK | tr ',' '\n' | tail -1)
if [ ! -s $W/lora/langkah_$LAST.nemo ]; then
  say "LATIH langkah=$LANGKAH data=$DATA"
  timeout 14400 $V/bin/python $JOB/latih_parakeet.py --data $DATA --out $W/lora --langkah $LANGKAH --cek $CEK --lr $LR > $OUT/latih.txt 2>&1 || { tail -30 $OUT/latih.txt; fail latih; }
fi
grep -E "data latih|model |loss langkah pertama|SIMPAN|SELESAI" $OUT/latih.txt | tee -a $LOG
for s in $(echo $CEK | tr ',' ' '); do aws s3 cp $W/lora/langkah_$s.nemo "$OUTS3/ckpt/langkah_$s.nemo" $REG --only-show-errors || fail "s3-ckpt-$s"; done
# --- DEKODE tiap checkpoint ---
for s in $(echo $CEK | tr ',' ' '); do say "DEKODE ft$s"; dekode $W/lora/langkah_$s.nemo ft$s || { tail -20 $OUT/dekode_ft$s.txt; fail "dekode-ft$s"; }; done
N=0; for f in $OUT/*_zs.jsonl $OUT/*_ft*.jsonl; do N=$((N + $(grep -c . $f))); done
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$N cek=$CEK langkah=$LANGKAH lr=$LR syn=$SYN runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/PARAKEETFT_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
