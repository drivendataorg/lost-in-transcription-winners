#!/bin/bash
# WHISPERLORA-JV (2 Okt 2026 00:0x WIB; tuas WL, user "jalan"; pra-registrasi RENCANA-V2 02 Oct 00:0x) — Whisper large-v3 + LoRA RESEP ES (v12, track-spanglish
#   whisperft_es 27 Sep: es Whisper 29 → 8,93, anggota dev −0,18 / k8 −0,43) di manifest inti B jv (52.025 baris, ±120 j, TANPA dev) → CT2 float16 → dump dev 372
#   PERSIS tahap C paket Q (kemas/143_whisper_paket.py) utk ckpt 800 & 1600 + PEMBANDING ZS (Systran faster-whisper-large-v3 = aset paket Q) → {id,u} ke B2.
# HIPOTESIS (sebelum latih): Whisper-FT jv lama (W7b turbo full-FT) hanya 23,36 sendirian ≈ ZS 23,84 → tak pernah ada Whisper KUAT di kolam jv; resep es
#   menurunkan Whisper sendirian ke ≤ 18 (tengah 16–18) di dev 372. > 21 → resep gagal di jv (tutup tanpa 128).
# DOKCEK: data = blok d1_prep.sh (ambil+d1_prep.py, 27 Agu–29 Sep teruji) + blok EXTRA omni7b_jv.sh (27 Sep teruji) + manifest omni_latih.jsonl (B2 arsip intiF1);
#   venv/latih/CT2 = whisperft_es.sh (torch 2.11 cu128 · transformers 4.57.6 · peft 0.17.1 · ctranslate2 4.8.2 · FA2 wheel prebuilt; faster-whisper 1.2.1 = image juri);
#   latih = wlj/latih_whisper.py (salinan es, 2 perubahan jv tertulis di kepalanya); gabung = wlj/gabung_ct2.py (salinan es apa adanya).
# Env: RUNID [LANGKAH=1600] [SIMPAN=400] [CEK=800,1600]. RESUME: .ok per tahap; latih lanjut dari adapter+optimizer terakhir; CT2 & dump skip-done.
# Marker WHISPERLORA_JV_DONE (n=) / WHISPERLORA_JV_FAIL (alasan=).
set -u -o pipefail
RUNID="${RUNID:?RUNID wajib}"; NAME=whisperlora_jv; S3=s3://lomba-arsip-khafid-2026/lomba/v2; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out; W=/data/wlj   # OUT = /data/out seluruhnya (gerbang praterbang: sync SELURUH out/)
LANGKAH="${LANGKAH:-1600}"; SIMPAN="${SIMPAN:-400}"; CEK="${CEK:-800,1600}"
VT=/data/venv_wlatih; VW=/data/venv_whisper; MD=/data/models/whisper-large-v3; MZ=/data/models/fw-large-v3-zs; MAN=/data/manifest/omni_latih_B.jsonl
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/WHISPERLORA_JV_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/data/hf PYTHONUNBUFFERED=1
source $JOB/lib_job.sh
lj_mount
mkdir -p $OUT $W /data/raw /data/manifest /data/models
aws s3 ls "$MARK/WHISPERLORA_JV_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
lj_disk_gate 120 "raw ±45 + wav ±25 + EXTRA ±20 + venv 12 + model 3+3 + CT2 2×3 + cache"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID langkah=$LANGKAH simpan=$SIMPAN cek=$CEK"
lj_deps_dasar || fail deps-dasar
apt-get -qq install -y pigz >/dev/null 2>&1 || fail apt-pigz
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libopus || fail deps-libopus
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU"); [ "${NGPU:-0}" -ge 1 ] || fail deps-gpu; [ "$NGPU" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $LOG
# --- venv (whisperft_es.sh persis) ---
[ -f $VT/.ok ] || { rm -rf $VT; python3 -m venv $VT && $VT/bin/pip install -q --upgrade pip && $VT/bin/pip install -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VT/bin/pip install -q "transformers==4.57.6" "peft==0.17.1" accelerate einops soundfile numpy librosa "huggingface_hub[hf_transfer]" "ctranslate2==4.8.2" && $VT/bin/pip install -q --no-deps "$FA_WHL" && touch $VT/.ok; } || fail deps-venv-latih
$VT/bin/python -c "import torch, transformers, peft, flash_attn, ctranslate2, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6'; print('deps latih ok', torch.__version__, 'fa2', flash_attn.__version__)" >> $LOG 2>&1 || fail deps-cek-latih
# 2 Okt 00:0x (run 00wl FAIL dump-zs: pip memasang av 19.0.0 → faster-whisper 1.2.1 "open() got an unexpected keyword argument metadata_errors"): av DIPIN = uv.lock runtime resmi (av 18.1.0)
[ -f $VW/.ok3 ] || { rm -rf $VW; python3 -m venv $VW && $VW/bin/pip install -q --upgrade pip && $VW/bin/pip install -q "faster-whisper==1.2.1" "ctranslate2==4.8.2" "av==18.1.0" "nvidia-cublas-cu12" "nvidia-cudnn-cu12" librosa soundfile numpy && touch $VW/.ok3; } || fail deps-venv-whisper
$VW/bin/python -c "import av, faster_whisper; assert av.__version__ == '18.1.0', av.__version__; print('deps whisper ok av', av.__version__)" >> $LOG 2>&1 || fail deps-cek-whisper
NVLIB=$(ls -d $VW/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | paste -sd:); [ -n "$NVLIB" ] || fail nvlib-kosong
$VT/bin/python -m pip freeze > $OUT/freeze_venv_wlatih.txt; $VW/bin/python -m pip freeze > $OUT/freeze_venv_whisper.txt
[ -f $MD/.ok ] || { $VT/bin/python -c "from huggingface_hub import snapshot_download as s; s('openai/whisper-large-v3', local_dir='$MD', allow_patterns=['*.json','*.safetensors','*.txt','*.tiktoken'])" >> $LOG 2>&1 && touch $MD/.ok; } || fail unduh-model
[ -f $MZ/.ok ] || { $VT/bin/python -c "from huggingface_hub import snapshot_download as s; s('Systran/faster-whisper-large-v3', local_dir='$MZ')" >> $LOG 2>&1 && [ -s $MZ/model.bin ] && touch $MZ/.ok; } || fail unduh-zs
# --- dev 372 mp3 (whisper_unit.sh persis) ---
if [ ! -d /data/dev/indonesian_dev/clips ]; then
  aws s3 cp "$S3L/devset.tar.gz" /data/devset.tar.gz $REG --only-show-errors || fail s3-devset
  mkdir -p /data/dev && tar -xzf /data/devset.tar.gz -C /data/dev || fail untar-devset; rm -f /data/devset.tar.gz
fi
[ "$(ls /data/dev/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
C=/data/dev/indonesian_dev/clips; K=$JOB/kemas; export LD_LIBRARY_PATH="$NVLIB:${LD_LIBRARY_PATH:-}"
dump(){ # $1 dir CT2, $2 nama, [$3 limit]
  timeout 3600 $VW/bin/python $K/143_whisper_paket.py --clips $C --ids $K/ids_dev_all.txt --model $1 --wav /data/devwav --out $OUT/dump --lib $K --nama $2 ${3:+--limit $3} >> $OUT/dump_$2.txt 2>&1 || { tail -15 $OUT/dump_$2.txt; return 1; }
  grep SELESAI $OUT/dump_$2.txt | tail -1 | tee -a $LOG
}
# --- PEMBANDING ZS lebih dulu (jalur dump = paket?): dump ZS 372 → dibandingkan wzs_u (k1 image juri) di VPS ---
[ -s $OUT/dump/wzs_ulang.jsonl ] || dump $MZ wzs_ulang || fail dump-zs
[ "$(grep -c . $OUT/dump/wzs_ulang.jsonl)" = 372 ] || fail dump-zs-bukan-372
# --- data latih: blok d1_prep.sh (ambil + d1_prep.py) ---
if [ ! -f /data/manifest/train_full.jsonl ]; then
  ambil(){ # nama url_s3 [sha16]
    [ -f /data/raw/.$1.ok ] && { say "$1 sudah ada"; return 0; }
    say "ambil $1"; aws s3 cp "$2" /data/raw/$1.arsip $REG --only-show-errors || fail "s3-$1"
    if [ -n "${3:-}" ]; then echo "$(sha256sum /data/raw/$1.arsip | cut -c1-16)" | grep -q "$3" || fail "sha-$1"; fi
    mkdir -p /data/raw/$1; case "$2" in *.tar.gz|*.tgz) tar -I pigz -xf /data/raw/$1.arsip -C /data/raw/$1 || fail "untar-$1";; *.tar) tar -xf /data/raw/$1.arsip -C /data/raw/$1 || fail "untar-$1";; esac
    rm -f /data/raw/$1.arsip; touch /data/raw/.$1.ok; say "$1 selesai: $(find /data/raw/$1 -type f | wc -l) berkas"
  }
  ambil devset "$S3L/devset.tar.gz" effcb1b34991e3ba
  ambil jember_latih "$S3L/latih_paket.tar.gz"
  ambil jember_val "$S3L/val_paket.tar.gz"
  ambil cv_jv "$S3/raw/cv_jv_spontan_4.tar.gz"
  ambil slr41 "$S3/raw/slr41.tar"
  ambil cv_id "$S3/raw/cv_id_26.tar.gz"
  ambil slr35 "$S3L/prep_jbr/data_jawa.tar"
  say "d1_prep FULL"; $VT/bin/python $JOB/d1_prep.py --manifest $JOB/manifest --raw /data/raw --out /data --jobs $(nproc) > $OUT/d1_prep.txt 2>&1 || { tail -8 $OUT/d1_prep.txt; fail d1-prep; }
  N=$(grep -c . /data/manifest/train_full.jsonl); [ "$N" -ge 20000 ] || fail "d1-count n=$N"; rm -rf /data/raw; say "d1_prep DONE n=$N"
fi
# --- EXTRA podcast/jatengsin3/u0b (blok omni7b_jv.sh persis) ---
for EX in podcast jatengsin3 u0b; do
  for coba in 1 2; do
    if [ ! -f /data/rawx/.${EX}.ok ]; then
      mkdir -p /data/rawx; aws s3 cp "$S3/raw/${EX}_wav.tar" /data/rawx/${EX}_wav.tar $REG --only-show-errors || fail "extra-s3-$EX"
      say "EXTRA $EX: tar $(stat -c %s /data/rawx/${EX}_wav.tar) bita"
      rm -rf /data/rawx/x_$EX /data/wav/$EX; mkdir -p /data/rawx/x_$EX
      tar -xf /data/rawx/${EX}_wav.tar -C /data/rawx/x_$EX || fail "extra-untar-$EX"
      mv /data/rawx/x_$EX/wav_$EX /data/wav/$EX || fail "extra-mv-$EX"
      rm -rf /data/rawx/${EX}_wav.tar /data/rawx/x_$EX
    fi
    NF=$(ls /data/wav/$EX | wc -l); NZ=$(find /data/wav/$EX -maxdepth 1 -name '*.wav' -size 0 | wc -l)
    if [ "$NZ" -eq 0 ] && [ "$NF" -ge 1000 ] && $VT/bin/python -c "
import soundfile as sf, glob, random; fs=sorted(glob.glob('/data/wav/$EX/*.wav')); random.seed(0)
for p in random.sample(fs, 3): i=sf.info(p); assert i.samplerate==16000 and i.frames>0, p
print('EXTRA $EX utuh: sampel 3 OK')" >> $LOG 2>&1; then touch /data/rawx/.${EX}.ok; break; fi
    say "EXTRA $EX TIDAK UTUH: $NZ dari $NF berkas 0 bita / sampel gagal (percobaan $coba)"; rm -f /data/rawx/.${EX}.ok
    [ "$coba" -eq 2 ] && fail "extra-kosong-$EX"
  done
done
[ -f $MAN ] || aws s3 cp "$S3/arsip_volume/lit-v2-intiF1/fullft/omni_latih.jsonl" $MAN $REG --only-show-errors || fail s3-manifest-latih
# manifest inti B → baris Whisper {audio, ref, duration dtk, seg [[0, dur, ref]]} (≤29,9 dtk; dev dilarang; wav wajib ada)
$VT/bin/python - $MAN $W/train_whisper.jsonl <<'PYM' >> $LOG 2>&1 || fail manifest-latih
import json, os, sys, collections
R = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
assert len(R) == 52025, len(R); assert not any(r['sumber'] == 'dev' for r in R), 'dev di manifest latih'
hilang = [r['audio'] for r in R if not os.path.exists(r['audio'])]; assert not hilang, f'wav latih hilang {len(hilang)} {hilang[:3]}'
n = pj = 0; jam = collections.Counter()
with open(sys.argv[2], 'w', encoding='utf-8') as fo:
    for r in R:
        d = int(r['duration']) / 1000.0; ref = r['ref'].strip()
        if d > 29.9: pj += 1; continue
        assert ref, r['id']
        fo.write(json.dumps({'audio': r['audio'], 'ref': ref, 'duration': d, 'seg': [[0.0, d, ref]], 'sumber': r['sumber']}, ensure_ascii=False) + '\n'); n += 1; jam[r['sumber']] += d / 3600
print(f'manifest Whisper n={n} · >29,9 dtk dibuang {pj} · jam {sum(jam.values()):.1f} · ' + ' '.join(f'{k} {v:.1f}' for k, v in jam.most_common()))
PYM
TB=$W/train_whisper.jsonl; [ "$(grep -c . $TB)" -ge 51000 ] || fail data-whisper-kurang
# --- SMOKE: latih 2 langkah (4 contoh) → gabung → CT2 → dump 3 klip dev ---
if [ ! -f $W/.smoke.ok ]; then
  say SMOKE; head -8 $TB > $W/smoke.jsonl
  timeout 1800 $VT/bin/python $JOB/wlj/latih_whisper.py --model $MD --data $W/smoke.jsonl --out $W/smoke --langkah 2 --simpan 2 --bs 2 --ga 1 --warmup 1 --smoke > $OUT/smoke_latih.txt 2>&1 || { tail -20 $OUT/smoke_latih.txt; fail smoke-latih; }
  grep -E "loss langkah pertama|param latih" $OUT/smoke_latih.txt | tee -a $LOG
  timeout 1800 $VT/bin/python $JOB/wlj/gabung_ct2.py --model $MD --adapter $W/smoke/langkah_2 --out $W/smoke_ct2 > $OUT/smoke_ct2.txt 2>&1 || { tail -20 $OUT/smoke_ct2.txt; fail smoke-ct2; }
  timeout 900 $VW/bin/python $K/143_whisper_paket.py --clips $C --ids $K/ids_dev_all.txt --model $W/smoke_ct2 --wav /data/devwav --out $W/smoke_dump --lib $K --nama smoke --limit 3 > $OUT/smoke_dump.txt 2>&1 || { tail -20 $OUT/smoke_dump.txt; fail smoke-dump; }
  [ "$(grep -c . $W/smoke_dump/smoke.jsonl)" = 3 ] || fail smoke-dump-bukan-3
  rm -rf $W/smoke $W/smoke_ct2 $W/smoke_ct2_hf $W/smoke_dump; touch $W/.smoke.ok
fi
# --- LATIH penuh ---
say "LATIH langkah=$LANGKAH data=$TB"
timeout 21600 $VT/bin/python $JOB/wlj/latih_whisper.py --model $MD --data $TB --out $W/lora --langkah $LANGKAH --simpan $SIMPAN 2>&1 | tee -a $OUT/latih.txt | grep --line-buffered -E "DENYUT langkah [0-9]*00/|SIMPAN|RESUME|data latih|loss langkah pertama" | stdbuf -oL cut -c1-200 >> $LOG
[ "${PIPESTATUS[0]}" = 0 ] || { tail -20 $OUT/latih.txt; fail latih; }
grep -E "SELESAI" $OUT/latih.txt | tail -1 | tee -a $LOG
for s in $(echo $CEK | tr ',' ' '); do aws s3 sync $W/lora/langkah_$s "$OUTS3/adapter_$s/" $REG --only-show-errors --exclude "optim.pt" || fail "s3-adapter-$s"; done
# --- CT2 + DUMP tiap checkpoint (jalur paket) ---
for s in $(echo $CEK | tr ',' ' '); do
  [ -d $W/lora/langkah_$s ] || fail "checkpoint-$s-tak-ada"
  timeout 3600 $VT/bin/python $JOB/wlj/gabung_ct2.py --model $MD --adapter $W/lora/langkah_$s --out $W/ct2_$s > $OUT/ct2_$s.txt 2>&1 || { tail -20 $OUT/ct2_$s.txt; fail "ct2-$s"; }
  [ -s $OUT/dump/wl$s.jsonl ] || dump $W/ct2_$s wl$s || fail "dump-$s"
  [ "$(grep -c . $OUT/dump/wl$s.jsonl)" = 372 ] || fail "dump-$s-bukan-372"
  aws s3 sync $W/ct2_$s "$OUTS3/ct2_$s/" $REG --only-show-errors || fail "s3-ct2-$s"
done
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
for f in $OUT/dump/wzs_ulang.jsonl $(for s in $(echo $CEK | tr ',' ' '); do echo $OUT/dump/wl$s.jsonl; done); do
  L=$(sha256sum $f | cut -d' ' -f1); R=$(aws s3 cp "$OUTS3/out/dump/$(basename $f)" - $REG | sha256sum | cut -d' ' -f1); [ "$L" = "$R" ] || fail "sha-$(basename $f)"
done
echo "DONE n=372x$(( $(echo $CEK | tr ',' '\n' | wc -l) + 1 )) cek=$CEK langkah=$LANGKAH sha=ok runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/WHISPERLORA_JV_DONE-$RUNID" $REG || fail s3-marker
say "DONE"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
