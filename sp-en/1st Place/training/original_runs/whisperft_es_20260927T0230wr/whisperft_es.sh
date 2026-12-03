#!/bin/bash
# WHISPER-FT ES (27 Sep) — Whisper large-v3 + LoRA di Bangor non-VAL (+ DS-3 sintetis) → CT2 float16 → dekode dev155 + lengan audio panjang k4/k8/k18
#   dgn parameter PERSIS paket (faster-whisper 1.2.1, beam 5, condition_on_previous_text False, vad False; lang 'es' & auto) → hyp TSV ke B2.
#   Vonis (CPU, sesudah job): harness/ganti_whisperft.py — anggota Whisper ZS v11 diganti Whisper-FT di kolam v11 (gerbang pra-daftar di docstring).
# HIPOTESIS (ditulis 27 Sep sebelum latih): Whisper-FT sendiri di dev ≤ 12 WER (ZS lv3 29–39; pesaing publik 8,6–8,7 dgn resep serupa);
#   di kolam v11, ganti Whisper ZS → FT menurunkan dev bersih ≥ 0,15 poin tanpa merusak lengan panjang. Bila Whisper-FT sendiri > 15 → resep gagal.
# DOKCEK: bangun_whisper.py = logika pemotong bangun_qwen.py (r3, teruji) dgn target 2–28 dtk (uji kering VPS: 3.747 jendela · 17,8 j · 0 stempel salah);
#   dekode_whisper.py = SALINAN jobs/whisper_es (angka ZS terukur); bangun_unit.py = SALINAN jobs/omnipanjang_es (lengan panjang dari manifest B2);
#   venv CT2 = pola whisper_es (cublas/cudnn cu12 + LD_LIBRARY_PATH); FA2 wheel prebuilt (aturan user); latih venv torch 2.11 cu128 + transformers 4.57.6.
# Env: RUNID (wajib), LANGKAH (450), SIMPAN (150), SYN (1 = + DS-3 1130sb), CEK ("300,450" checkpoint yg didekode); opsional HP="--lr X --r Y …"
#   (resep bawaan = resep SENDIRI di latih_whisper.py, 27 Sep; 0100wf = varian awal pembanding: HP="--r 64 --alpha 64 --enc_dari 16 --lr 1e-4 --ga 3 --warmup 50").
# RESUME/skip-done: venv/model/data bertanda .ok; latih lanjut dari adapter+optimizer terakhir; CT2 dilewati bila ada; dekode skip-done per baris.
# Marker WHISPERFT_ES_DONE (n=) / WHISPERFT_ES_FAIL (alasan=).
set -u -o pipefail
RUNID="${RUNID:?RUNID wajib}"; NAME=whisperft_es; S3=s3://lomba-arsip-khafid-2026/lomba/es; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME/$RUNID; W=/data/wft
LANGKAH="${LANGKAH:-450}"; SIMPAN="${SIMPAN:-150}"; SYN="${SYN:-1}"; CEK="${CEK:-300,450}"; HP="${HP:-}"
VT=/data/venv_wlatih; VW=/data/venv_whisper; MD=/data/models/whisper-large-v3; P8=$S3/v2/panjang8_es
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/WHISPERFT_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/data/hf
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/WHISPERFT_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
source $JOB/lib_job.sh || fail lib-job
lj_mount
mkdir -p $OUT $W; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) langkah=$LANGKAH simpan=$SIMPAN syn=$SYN cek=$CEK hp=[$HP]"
lj_disk_gate 45 "venv 12 + model 6 + miami 3 + jendela 3 + DS-3 2 + CT2/HF 2×6 + lengan 3"
AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AV" -ge 45 ] || fail=disk fail "disk /data ${AV}G<45G"
nvidia-smi conf-compute -srs 1 2>/dev/null || true
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
say deps; lj_deps_dasar
[ -f $VT/.ok ] || { rm -rf $VT; python3 -m venv $VT && $VT/bin/pip install -q --upgrade pip && $VT/bin/pip install -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VT/bin/pip install -q "transformers==4.57.6" "peft==0.17.1" accelerate einops soundfile numpy "huggingface_hub[hf_transfer]" "ctranslate2==4.8.2" && $VT/bin/pip install -q --no-deps "$FA_WHL" && touch $VT/.ok; } || fail deps-venv-latih
$VT/bin/python -c "import torch, transformers, peft, flash_attn, ctranslate2, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6'" || fail deps-cek-latih
[ -f $VW/.ok2 ] || { rm -rf $VW; python3 -m venv $VW && $VW/bin/pip install -q --upgrade pip && $VW/bin/pip install -q "faster-whisper==1.2.1" "ctranslate2==4.8.2" "nvidia-cublas-cu12" "nvidia-cudnn-cu12" && touch $VW/.ok2; } || fail deps-venv-whisper
NVLIB=$(ls -d $VW/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | paste -sd:); [ -n "$NVLIB" ] || fail nvlib-kosong
ls $VW/lib/python*/site-packages/nvidia/cublas/lib/libcublas.so.12 >/dev/null 2>&1 || fail nvlib-cublas12-tak-ada
$VT/bin/python -m pip freeze > $OUT/freeze_venv_wlatih.txt; $VW/bin/python -m pip freeze > $OUT/freeze_venv_whisper.txt
[ -f $MD/.ok ] || { $VT/bin/python -c "from huggingface_hub import snapshot_download as s; s('openai/whisper-large-v3', local_dir='$MD', allow_patterns=['*.json','*.safetensors','*.txt','*.tiktoken'])" >> $LOG 2>&1 && touch $MD/.ok; } || fail unduh-model
# --- data latih: Bangor non-VAL jendela ≤29,5 dtk (+ DS-3) ---
say data
[ -f /data/miami/.ok ] || { aws s3 cp $S3L/miami/miami.tar.gz /data/miami.tar.gz $REG --only-show-errors && mkdir -p /data/miami && tar -xzf /data/miami.tar.gz -C /data/miami && rm -f /data/miami.tar.gz && touch /data/miami/.ok; } || fail data-miami
[ -f $W/wdata/.ok ] || { $VT/bin/python $JOB/bangun_whisper.py --ujaran $JOB/ujaran.tsv --audio /data/miami --out $W/wdata > $OUT/data.txt 2>&1 && touch $W/wdata/.ok; } || { tail -5 $OUT/data.txt; fail bangun-data; }
grep SELESAI $OUT/data.txt | tee -a $LOG; TB=$W/wdata/train_whisper.jsonl; [ "$(grep -c . $TB)" -ge 3000 ] || fail data-bangor-kurang
DATA=$TB
if [ "$SYN" = 1 ]; then
  ST1=$S3/synaudio_siap_20260924T1130sb.tar
  if [ ! -f /data/synaudio/20260924T1130sb/.ok ]; then
    SZ=$(aws s3 ls "$ST1" $REG | awk '{print $3}'); [ -n "$SZ" ] && [ "$SZ" -gt 100000000 ] || fail "syn-tar-b2 sz=${SZ:-kosong}"
    lj_unduh_besar "$ST1" /data/syn.tar "$SZ" "$REG" || fail unduh-syn; mkdir -p /data/synaudio && tar -xf /data/syn.tar -C /data/synaudio || fail syn-ekstrak; rm -f /data/syn.tar
    touch /data/synaudio/20260924T1130sb/.ok
  fi
  SM=/data/synaudio/20260924T1130sb/train_synaudio_qc.jsonl; [ "$(grep -c . $SM)" -ge 2000 ] || fail syn-manifest-kurang
  # skema sft_es: text = 'language X<asr_text>'+teks (ref opsional) ⇒ ref = bagian sesudah <asr_text>; hanya ≤29,5 dtk; wav wajib >0 bita
  $VT/bin/python - $SM $W/syn_whisper.jsonl <<'PY' | tee -a $LOG || fail syn-konversi
import json, os, sys
n = hil = pj = 0
with open(sys.argv[2], 'w', encoding='utf-8') as fo:
    for r in map(json.loads, open(sys.argv[1], encoding='utf-8')):
        if not (os.path.exists(r['audio']) and os.path.getsize(r['audio']) > 0): hil += 1; continue
        if r.get('duration', 99) > 29.5: pj += 1; continue
        ref = (r.get('ref') or r['text'].split('<asr_text>')[-1]).strip()
        if ref: fo.write(json.dumps({'audio': r['audio'], 'ref': ref, 'tag': 'ds3', 'duration': r['duration']}, ensure_ascii=False) + '\n'); n += 1
print(f'DS-3 utk Whisper n={n} · wav hilang {hil} · >29,5 dtk {pj}'); sys.exit(1 if hil or n < 1500 else 0)
PY
  DATA=$TB,$W/syn_whisper.jsonl
fi
# --- dev wav 16k + lengan panjang (utuh) dari manifest B2 ---
[ -f /data/dev/.ok ] || { aws s3 cp "$S3/enspa_dev.tar.gz" /data/enspa_dev.tar.gz $REG --only-show-errors && mkdir -p /data/dev && tar -xzf /data/enspa_dev.tar.gz -C /data/dev && rm -f /data/enspa_dev.tar.gz && touch /data/dev/.ok; } || fail unduh-devset
KL=$(dirname "$(find /data/dev -name '*.mp3' | head -1)"); [ "$(ls $KL/*.mp3 | wc -l)" = 155 ] || fail "devset-klip-bukan-155"
mkdir -p /data/devwav; for f in $KL/*.mp3; do b=$(basename $f .mp3); [ -f /data/devwav/$b.wav ] || ffmpeg -nostdin -loglevel error -y -i $f -ac 1 -ar 16000 /data/devwav/$b.wav || fail "wav $b"; done
[ "$(ls /data/devwav/*.wav | wc -l)" = 155 ] || fail devwav-bukan-155
mkdir -p $W/man
aws s3 cp $P8/20260923T1429fs4/out/manifest.jsonl $W/man/man_k4.jsonl $REG --only-show-errors || fail man-k4
aws s3 cp $P8/20260922T1855fs/out/manifest.jsonl $W/man/man_k8.jsonl $REG --only-show-errors || fail man-k8
aws s3 cp $P8/20260922T2100k18/out/manifest.jsonl $W/man/man_k18.jsonl $REG --only-show-errors || fail man-k18
[ -f $W/lengan/peta.json ] || { $VT/bin/python $JOB/bangun_unit.py --wav /data/devwav --man $W/man --out $W/lengan --model tanpa-omni --potong 28 > $OUT/bangun_lengan.txt 2>&1; } || { tail -5 $OUT/bangun_lengan.txt; fail bangun-lengan; }
# faster-whisper membaca nama berkas → direktori per lengan berisi <id>.wav (symlink ke unit UTUH) = kunci sama dgn wh_es.tsv panjang8
$VT/bin/python - $W/lengan <<'PY' | tee -a $LOG || fail lengan-symlink
import json, os, sys
d = sys.argv[1]; peta = json.load(open(os.path.join(d, 'peta.json')))
for ln, v in peta.items():
    o = os.path.join(d, 'wav_' + ln); os.makedirs(o, exist_ok=True)
    for i, us in v['utuh'].items():
        assert len(us) == 1, (ln, i); t = os.path.join(o, i + '.wav')
        if not os.path.exists(t): os.symlink(us[0], t)
    print(f'lengan {ln}: n={len(v["utuh"])} klip utuh')
PY
export LD_LIBRARY_PATH="$NVLIB:${LD_LIBRARY_PATH:-}"
dekode(){   # $1 dir CT2, $2 tag keluaran — dev + 3 lengan × (es, auto); skip-done per baris di dekode_whisper.py
  for lg in es auto; do
    $VW/bin/python $JOB/dekode_whisper.py --model $1 --wav /data/devwav --out $OUT/dev_$2_$lg.tsv --lang $lg --beam 5 --compute float16 >> $OUT/dekode_$2.txt 2>&1 || return 1
    for ln in k4 k8 k18; do $VW/bin/python $JOB/dekode_whisper.py --model $1 --wav $W/lengan/wav_$ln --out $OUT/${ln}_$2_$lg.tsv --lang $lg --beam 5 --compute float16 >> $OUT/dekode_$2.txt 2>&1 || return 1; done
  done
}
# --- SMOKE: latih 2 langkah (4 contoh) → gabung → CT2 → dekode 3 klip dev (seluruh rantai sebelum latih penuh) ---
say SMOKE
head -8 $TB > $W/smoke.jsonl
timeout 1800 $VT/bin/python $JOB/latih_whisper.py --model $MD --data $W/smoke.jsonl --out $W/smoke --langkah 2 --simpan 2 $HP --bs 2 --ga 1 --warmup 1 --smoke > $OUT/smoke_latih.txt 2>&1 || { tail -20 $OUT/smoke_latih.txt; fail smoke-latih; }
grep -E "loss langkah pertama|param latih" $OUT/smoke_latih.txt | tee -a $LOG
timeout 1800 $VT/bin/python $JOB/gabung_ct2.py --model $MD --adapter $W/smoke/langkah_2 --out $W/smoke_ct2 > $OUT/smoke_ct2.txt 2>&1 || { tail -20 $OUT/smoke_ct2.txt; fail smoke-ct2; }
timeout 900 $VW/bin/python $JOB/dekode_whisper.py --model $W/smoke_ct2 --wav /data/devwav --out $W/smoke.tsv --lang es --beam 5 --compute float16 --limit 3 > $OUT/smoke_dekode.txt 2>&1 || { tail -20 $OUT/smoke_dekode.txt; fail smoke-dekode; }
[ "$(grep -c . $W/smoke.tsv)" = 3 ] || fail smoke-dekode-bukan-3
rm -rf $W/smoke $W/smoke_ct2 $W/smoke_ct2_hf $W/smoke.tsv
# --- LATIH penuh ---
say "LATIH langkah=$LANGKAH data=$DATA"
timeout 14400 $VT/bin/python $JOB/latih_whisper.py --model $MD --data $DATA --out $W/lora --langkah $LANGKAH --simpan $SIMPAN $HP > $OUT/latih.txt 2>&1 || { tail -20 $OUT/latih.txt; fail latih; }
grep -E "data latih|param latih|loss langkah pertama|SELESAI" $OUT/latih.txt | tee -a $LOG
for s in $(echo $CEK | tr ',' ' '); do aws s3 sync $W/lora/langkah_$s "$OUTS3/adapter_$s/" $REG --only-show-errors --exclude "optim.pt" || fail "s3-adapter-$s"; done
# --- CT2 + DEKODE tiap checkpoint ---
say DEKODE
for s in $(echo $CEK | tr ',' ' '); do
  [ -d $W/lora/langkah_$s ] || fail "checkpoint-$s-tak-ada"
  timeout 3600 $VT/bin/python $JOB/gabung_ct2.py --model $MD --adapter $W/lora/langkah_$s --out $W/ct2_$s > $OUT/ct2_$s.txt 2>&1 || { tail -20 $OUT/ct2_$s.txt; fail "ct2-$s"; }
  dekode $W/ct2_$s ft$s || { tail -20 $OUT/dekode_ft$s.txt; fail "dekode-$s"; }
  aws s3 sync $W/ct2_$s "$OUTS3/ct2_$s/" $REG --only-show-errors || fail "s3-ct2-$s"
done
# gerbang hitung: tiap berkas hyp lengkap
N=0; for f in $OUT/dev_ft*_*.tsv $OUT/k*_ft*_*.tsv; do N=$((N + $(grep -c . $f))); done
[ "$(grep -c . $OUT/dev_ft$(echo $CEK | cut -d, -f1)_es.tsv)" = 155 ] || fail dev-hyp-bukan-155
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$N cek=$CEK langkah=$LANGKAH syn=$SYN runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/WHISPERFT_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
