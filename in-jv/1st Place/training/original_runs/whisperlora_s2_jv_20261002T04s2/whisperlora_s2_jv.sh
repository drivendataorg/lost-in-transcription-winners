#!/bin/bash
# WHISPERLORA-S2-JV (2 Okt 2026 04:0x WIB; jv turun ke #2, user "wajib merebut peringkat 1"; pra-registrasi RENCANA-V2 02 Oct 04:0x) — TAHAP-2 dev PER FOLD utk
#   Whisper-LoRA wl1600 (20261002T00wm adapter_1600). Vonis WL 03:01: untung akustik (sub-lain −0,12, hapusan −0,06) habis oleh VARIAN EJAAN +0,09 (konvensi data latih inti B)
#   → s2 di dev menyelaraskan konvensi, persis peran s2 bagi inti Omni. Resep = TAHAP2 track-spanglish whisperft_es.sh (27 Sep): mulai dari adapter, dev fold LAWAN ×3 + data latih
#   sejumlah sama (di sini: podcast inti B = data latih percakapan), lr 3e-5, 30 langkah, bs 16×ga 2, warmup 5. Model A = latih dev C5 → nilai C2 (78 klip); B = latih C2 → nilai C5 (294);
#   full = semua dev (aset paket). Dump PERSIS tahap C paket (kemas/143_whisper_paket.py; pembanding ZS 00wm 371/372 identik).
# DOKCEK: whisperft_es.sh blok TAHAP2_B2 (t2_A/B/full, gerbang tumpang-tindih 0) · latih_whisper.py --init_adapter (TAHAP-2) · lipat dev = 'lipat' inti3 eval 06qe (C2 78 · C5 294).
# Env: RUNID. Marker WHISPERLORA_S2_JV_DONE (n=) / WHISPERLORA_S2_JV_FAIL (alasan=). RESUME: .ok per tahap, latih/CT2/dump skip-done.
set -u -o pipefail
RUNID="${RUNID:?RUNID wajib}"; NAME=whisperlora_s2_jv; S3=s3://lomba-arsip-khafid-2026/lomba/v2; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out; W=/data/wlj2
AD_S3="$S3/whisperlora_jv/20261002T00wm/adapter_1600"
VT=/data/venv_wlatih; VW=/data/venv_whisper; MD=/data/models/whisper-large-v3; MAN=/data/manifest/omni_latih_B.jsonl
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/WHISPERLORA_S2_JV_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/data/hf PYTHONUNBUFFERED=1
source $JOB/lib_job.sh
lj_mount
mkdir -p $OUT $W /data/manifest /data/models /data/wav
aws s3 ls "$MARK/WHISPERLORA_S2_JV_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
lj_disk_gate 40 "venv 12 + model 3 + podcast 4 + CT2 3×3 + cache"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID adapter=$AD_S3"
lj_deps_dasar || fail deps-dasar
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU"); [ "${NGPU:-0}" -ge 1 ] || fail deps-gpu; [ "$NGPU" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $LOG
# --- venv (= whisperlora_jv.sh, av dipin 18.1.0) ---
[ -f $VT/.ok ] || { rm -rf $VT; python3 -m venv $VT && $VT/bin/pip install -q --upgrade pip && $VT/bin/pip install -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VT/bin/pip install -q "transformers==4.57.6" "peft==0.17.1" accelerate einops soundfile numpy librosa "huggingface_hub[hf_transfer]" "ctranslate2==4.8.2" && $VT/bin/pip install -q --no-deps "$FA_WHL" && touch $VT/.ok; } || fail deps-venv-latih
$VT/bin/python -c "import torch, transformers, peft, flash_attn, ctranslate2, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6'; print('deps latih ok', torch.__version__, 'fa2', flash_attn.__version__)" >> $LOG 2>&1 || fail deps-cek-latih
[ -f $VW/.ok3 ] || { rm -rf $VW; python3 -m venv $VW && $VW/bin/pip install -q --upgrade pip && $VW/bin/pip install -q "faster-whisper==1.2.1" "ctranslate2==4.8.2" "av==18.1.0" "nvidia-cublas-cu12" "nvidia-cudnn-cu12" librosa soundfile numpy && touch $VW/.ok3; } || fail deps-venv-whisper
$VW/bin/python -c "import av, faster_whisper; assert av.__version__ == '18.1.0', av.__version__; print('deps whisper ok av', av.__version__)" >> $LOG 2>&1 || fail deps-cek-whisper
NVLIB=$(ls -d $VW/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | paste -sd:); [ -n "$NVLIB" ] || fail nvlib-kosong
[ -f $MD/.ok ] || { $VT/bin/python -c "from huggingface_hub import snapshot_download as s; s('openai/whisper-large-v3', local_dir='$MD', allow_patterns=['*.json','*.safetensors','*.txt','*.tiktoken'])" >> $LOG 2>&1 && touch $MD/.ok; } || fail unduh-model
[ -s $W/a1600/adapter_config.json ] || { mkdir -p $W/a1600 && aws s3 sync "$AD_S3/" $W/a1600/ $REG --only-show-errors; } || fail s3-adapter; [ -s $W/a1600/adapter_config.json ] || fail adapter-tanpa-config
# --- dev mp3 + wav 16k (wav = jalur 143: librosa → sf.write float32 → <id>.mp3.wav) ---
if [ ! -d /data/dev/indonesian_dev/clips ]; then
  aws s3 cp "$S3L/devset.tar.gz" /data/devset.tar.gz $REG --only-show-errors || fail s3-devset
  mkdir -p /data/dev && tar -xzf /data/devset.tar.gz -C /data/dev || fail untar-devset; rm -f /data/devset.tar.gz
fi
[ "$(ls /data/dev/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
C=/data/dev/indonesian_dev/clips; K=$JOB/kemas; export LD_LIBRARY_PATH="$NVLIB:${LD_LIBRARY_PATH:-}"
# --- data latih pencampur: podcast inti B (blok EXTRA omni7b_jv.sh) + manifest ---
if [ ! -f /data/wav/.podcast.ok ]; then
  aws s3 cp "$S3/raw/podcast_wav.tar" /data/podcast_wav.tar $REG --only-show-errors || fail extra-s3-podcast
  rm -rf /data/x_pod /data/wav/podcast; mkdir -p /data/x_pod; tar -xf /data/podcast_wav.tar -C /data/x_pod || fail extra-untar-podcast
  mv /data/x_pod/wav_podcast /data/wav/podcast || fail extra-mv-podcast; rm -rf /data/podcast_wav.tar /data/x_pod; touch /data/wav/.podcast.ok
fi
[ -f $MAN ] || aws s3 cp "$S3/arsip_volume/lit-v2-intiF1/fullft/omni_latih.jsonl" $MAN $REG --only-show-errors || fail s3-manifest-latih
# --- data TAHAP-2 per fold (gerbang: tumpang-tindih dev latih vs dev nilai = 0) ---
$VT/bin/python - $JOB $C $MAN $W <<'PYD' >> $LOG 2>&1 || fail tahap2-data
import json, os, random, sys
import numpy as np, soundfile as sf, librosa
job, clips, man, w = sys.argv[1:5]
dev = [json.loads(l) for l in open(f'{job}/kemas/dev_all_t2.jsonl', encoding='utf-8')]
assert len(dev) == 372 and {d['lipat'] for d in dev} == {'2', '5'}, 'dev_all_t2 tak utuh'
os.makedirs('/data/devwav', exist_ok=True)
def wav(i):
    p = f'/data/devwav/{i}.mp3.wav'
    if not os.path.exists(p):
        y, _ = librosa.load(f'{clips}/{i}.mp3', sr=16000, mono=True); sf.write(p + '.tmp.wav', y.astype(np.float32), 16000); os.replace(p + '.tmp.wav', p)
    return p
pod = [r for r in map(json.loads, open(man, encoding='utf-8')) if r['sumber'] == 'podcast' and int(r['duration']) <= 29900]
assert len(pod) > 5000 and all(os.path.exists(r['audio']) for r in pod[:50]), 'podcast hilang'
def rows_dev(ds):
    out = []
    for d in ds:
        dur = d['duration'] / 1000.0
        if dur > 29.9: continue
        out.append({'audio': wav(d['id']), 'ref': d['ref'].strip(), 'duration': dur, 'seg': [[0.0, dur, d['ref'].strip()]], 'tag': 'dev', 'id': d['id']})
    return out
for d in dev: wav(d['id'])   # semua wav dev (dipakai dump juga)
for F, latih in (('A', '5'), ('B', '2'), ('full', None)):
    rd = rows_dev([d for d in dev if latih is None or d['lipat'] == latih])
    if F != 'full':
        nilai = {d['id'] for d in dev if d['lipat'] != latih}; assert not ({r['id'] for r in rd} & nilai), f'tumpang-tindih {F}'
    rnd = random.Random(20261002 + len(F)); pr = [{'audio': r['audio'], 'ref': r['ref'].strip(), 'duration': int(r['duration']) / 1000.0, 'seg': [[0.0, int(r['duration']) / 1000.0, r['ref'].strip()]], 'tag': 'podcast'} for r in rnd.sample(pod, len(rd) * 3)]
    campur = rd * 3 + pr; rnd.shuffle(campur)
    with open(f'{w}/t2_{F}.jsonl', 'w', encoding='utf-8') as fo:
        for x in campur: fo.write(json.dumps(x, ensure_ascii=False) + '\n')
    print(f'TAHAP-2 data {F}: dev {len(rd)} klip ≤29,9 dtk (×3) + podcast {len(pr)} = {len(campur)} · tumpang nilai 0')
PYD
# --- SMOKE: 2 langkah dari adapter → gabung → CT2 → dump 3 klip ---
if [ ! -f $W/.smoke.ok ]; then
  say SMOKE; head -8 $W/t2_B.jsonl > $W/smoke.jsonl
  timeout 1800 $VT/bin/python $JOB/wlj/latih_whisper.py --model $MD --data $W/smoke.jsonl --out $W/smoke --init_adapter $W/a1600 --langkah 2 --simpan 2 --bs 2 --ga 1 --warmup 1 --lr 3e-5 --smoke > $OUT/smoke_latih.txt 2>&1 || { tail -20 $OUT/smoke_latih.txt; fail smoke-latih; }
  grep -E "loss langkah pertama|TAHAP-2" $OUT/smoke_latih.txt | tee -a $LOG
  timeout 1800 $VT/bin/python $JOB/wlj/gabung_ct2.py --model $MD --adapter $W/smoke/langkah_2 --out $W/smoke_ct2 > $OUT/smoke_ct2.txt 2>&1 || { tail -20 $OUT/smoke_ct2.txt; fail smoke-ct2; }
  timeout 900 $VW/bin/python $K/143_whisper_paket.py --clips $C --ids $K/ids_dev_all.txt --model $W/smoke_ct2 --wav /data/devwav --out $W/smoke_dump --lib $K --nama smoke --limit 3 > $OUT/smoke_dump.txt 2>&1 || { tail -20 $OUT/smoke_dump.txt; fail smoke-dump; }
  [ "$(grep -c . $W/smoke_dump/smoke.jsonl)" = 3 ] || fail smoke-dump-bukan-3
  rm -rf $W/smoke $W/smoke_ct2 $W/smoke_ct2_hf $W/smoke_dump; touch $W/.smoke.ok
fi
# --- LATIH TAHAP-2 A/B/full (resep es: 30 langkah, lr 3e-5, bs 16×2, warmup 5) + CT2 ---
for F in A B full; do
  if [ ! -s $W/ct2_t2$F/model.bin ]; then
    say "LATIH t2 $F"
    timeout 3600 $VT/bin/python $JOB/wlj/latih_whisper.py --model $MD --data $W/t2_$F.jsonl --out $W/t2_$F --init_adapter $W/a1600 --langkah 30 --simpan 30 --warmup 5 --lr 3e-5 --bs 16 --ga 2 > $OUT/latih_t2_$F.txt 2>&1 || { tail -20 $OUT/latih_t2_$F.txt; fail "latih-t2-$F"; }
    grep -E "TAHAP-2|data latih|loss langkah pertama|SELESAI" $OUT/latih_t2_$F.txt | tee -a $LOG
    timeout 3600 $VT/bin/python $JOB/wlj/gabung_ct2.py --model $MD --adapter $W/t2_$F/langkah_30 --out $W/ct2_t2$F > $OUT/ct2_t2$F.txt 2>&1 || { tail -20 $OUT/ct2_t2$F.txt; fail "ct2-t2-$F"; }
  fi
done
# --- DUMP: model A → klip C2 · model B → klip C5 (held-out per fold) · full → 372 (info, tercemar) ---
$VT/bin/python -c "
import json; D=[json.loads(l) for l in open('$K/dev_all_t2.jsonl')]
open('$W/ids_C2.txt','w').write(''.join(d['id']+'\n' for d in D if d['lipat']=='2')); open('$W/ids_C5.txt','w').write(''.join(d['id']+'\n' for d in D if d['lipat']=='5'))" || fail ids-fold
dump(){ # $1 ct2 $2 ids $3 nama
  timeout 3600 $VW/bin/python $K/143_whisper_paket.py --clips $C --ids $2 --model $1 --wav /data/devwav --out $OUT/dump --lib $K --nama $3 >> $OUT/dump_$3.txt 2>&1 || { tail -15 $OUT/dump_$3.txt; return 1; }
  grep SELESAI $OUT/dump_$3.txt | tail -1 | tee -a $LOG
}
[ -s $OUT/dump/wls2A_C2.jsonl ] || dump $W/ct2_t2A $W/ids_C2.txt wls2A_C2 || fail dump-A
[ -s $OUT/dump/wls2B_C5.jsonl ] || dump $W/ct2_t2B $W/ids_C5.txt wls2B_C5 || fail dump-B
[ -s $OUT/dump/wls2full.jsonl ] || dump $W/ct2_t2full $K/ids_dev_all.txt wls2full || fail dump-full
$VT/bin/python - $OUT/dump $K/ids_dev_all.txt <<'PYM' | tee -a $LOG || fail gabung-fold
import json, sys
d, ids = sys.argv[1], [l.strip() for l in open(sys.argv[2]) if l.strip()]
U = {}
for f in ('wls2A_C2', 'wls2B_C5'):
    for l in open(f'{d}/{f}.jsonl', encoding='utf-8'): r = json.loads(l); assert r['id'] not in U, r['id']; U[r['id']] = r['u']
assert set(U) == set(ids), (len(U), len(ids))
with open(f'{d}/wls2.jsonl', 'w', encoding='utf-8') as fo:
    for i in ids: fo.write(json.dumps({'id': i, 'u': U[i]}, ensure_ascii=False) + '\n')
print(f'GABUNG per fold wls2.jsonl: {len(ids)} klip · unit {sum(len(U[i]) for i in ids)}')
PYM
[ "$(grep -c . $OUT/dump/wls2.jsonl)" = 372 ] || fail wls2-bukan-372
aws s3 sync $W/ct2_t2full "$OUTS3/ct2_t2full/" $REG --only-show-errors || fail s3-ct2-full
for F in A B full; do aws s3 sync $W/t2_$F/langkah_30 "$OUTS3/adapter_t2$F/" $REG --only-show-errors --exclude optim.pt || fail "s3-adapter-$F"; done
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
for f in $OUT/dump/wls2.jsonl $OUT/dump/wls2full.jsonl; do
  L=$(sha256sum $f | cut -d' ' -f1); R=$(aws s3 cp "$OUTS3/out/dump/$(basename $f)" - $REG | sha256sum | cut -d' ' -f1); [ "$L" = "$R" ] || fail "sha-$(basename $f)"
done
echo "DONE n=372 wls2 + wls2full sha=ok runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/WHISPERLORA_S2_JV_DONE-$RUNID" $REG || fail s3-marker
say "DONE"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
