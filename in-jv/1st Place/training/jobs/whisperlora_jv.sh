#!/bin/bash
# WHISPERLORA-JV (2 Okt 2026 00:0x WIB; tuas WL, user "jalan"; pra-registrasi RENCANA-V2 02 Oct 00:0x) — Whisper large-v3 + LoRA RESEP ES (v12, track-spanglish
#   whisperft_es 27 Sep: es Whisper 29 → 8,93, anggota dev −0,18 / k8 −0,43) di manifest inti B jv (52.025 baris, ±120 j, TANPA dev) → CT2 float16 → dump dev 372
#   PERSIS tahap C paket Q (kemas/143_whisper_paket.py) utk ckpt 800 & 1600 + PEMBANDING ZS (Systran faster-whisper-large-v3 = aset paket Q) → {id,u} ke B2.
# HIPOTESIS (sebelum latih): Whisper-FT jv lama (W7b turbo full-FT) hanya 23,36 sendirian ≈ ZS 23,84 → tak pernah ada Whisper KUAT di kolam jv; resep es
#   menurunkan Whisper sendirian ke ≤ 18 (tengah 16–18) di dev 372. > 21 → resep gagal di jv (tutup tanpa 128).
# DOKCEK: data = blok d1_prep.sh (ambil+d1_prep.py, 27 Agu–29 Sep teruji) + blok EXTRA omni7b_jv.sh (27 Sep teruji) + manifest omni_latih.jsonl (B2 arsip intiF1);
#   venv/latih/CT2 = whisperft_es.sh (torch 2.11 cu128 · transformers 4.57.6 · peft 0.17.1 · ctranslate2 4.8.2 · FA2 wheel prebuilt; faster-whisper 1.2.1 = image juri);
#   latih = wlj/latih_whisper.py (salinan es, 2 perubahan jv tertulis di kepalanya); gabung = wlj/gabung_ct2.py (salinan es apa adanya).
# Env: RUNID [LANGKAH=1600] [SIMPAN=400] [CEK=800,1600] [TAG_BARIS=1: token id/jw per baris (2 Okt WT) + dump jw] [BS/GA: batch mikro × akumulasi; 2 Okt 14:2x OOM 13wt2 di H100 langkah 90–100 → BS=8 GA=4 = batch efektif 32 sama]. RESUME: .ok per tahap; latih lanjut dari adapter+optimizer terakhir; CT2 & dump skip-done.
# Marker WHISPERLORA_JV_DONE (n=) / WHISPERLORA_JV_FAIL (alasan=).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u -o pipefail
RUNID="${RUNID:?RUNID wajib}"; NAME=whisperlora_jv; S3=$LIT_STORE/lomba/v2; S3L=$LIT_STORE/lomba
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out; W=$LIT_DATA/wlj   # OUT = $LIT_DATA/out seluruhnya (gerbang praterbang: sync SELURUH out/)
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
LANGKAH="${LANGKAH:-1600}"; SIMPAN="${SIMPAN:-400}"; CEK="${CEK:-800,1600}"
VT=$LIT_DATA/venv_wlatih; VW=$LIT_DATA/venv_whisper; MD=$LIT_DATA/models/whisper-large-v3; MZ=$LIT_DATA/models/fw-large-v3-zs; MAN=$LIT_DATA/manifest/omni_latih_B.jsonl
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/WHISPERLORA_JV_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=$LIT_DATA/hf PYTHONUNBUFFERED=1
source $JOB/lib_job.sh
mkdir -p $OUT $W $LIT_DATA/raw $LIT_DATA/manifest $LIT_DATA/models
lit_s3 ls "$MARK/WHISPERLORA_JV_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
lj_disk_gate 120 "raw ±45 + wav ±25 + EXTRA ±20 + venv 12 + model 3+3 + CT2 2×3 + cache"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
say "BOOT runid=$RUNID langkah=$LANGKAH simpan=$SIMPAN cek=$CEK"
lj_deps_dasar || fail deps-dasar
lit_need pigz   # system packages are checked, not installed
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libopus || fail deps-libopus
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU"); [ "${NGPU:-0}" -ge 1 ] || fail deps-gpu; [ "$NGPU" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $LOG
# --- venv (whisperft_es.sh persis) ---
[ -f $VT/.ok ] || { rm -rf "${VT:?}"; lit_venv $VT && $VT/bin/pip install -q --upgrade pip && $VT/bin/pip install -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VT/bin/pip install -q "transformers==4.57.6" "peft==0.17.1" accelerate einops soundfile numpy librosa "huggingface_hub[hf_transfer]" "ctranslate2==4.8.2" && $VT/bin/pip install -q --no-deps "$FA_WHL" && touch $VT/.ok; } || fail deps-venv-latih
$VT/bin/python -c "import torch, transformers, peft, flash_attn, ctranslate2, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6'; print('deps latih ok', torch.__version__, 'fa2', flash_attn.__version__)" >> $LOG 2>&1 || fail deps-cek-latih
# 2 Okt 00:0x (run 00wl FAIL dump-zs: pip memasang av 19.0.0 → faster-whisper 1.2.1 "open() got an unexpected keyword argument metadata_errors"): av DIPIN = uv.lock runtime resmi (av 18.1.0)
[ -f $VW/.ok3 ] || { rm -rf "${VW:?}"; lit_venv $VW && $VW/bin/pip install -q --upgrade pip && $VW/bin/pip install -q "faster-whisper==1.2.1" "ctranslate2==4.8.2" "av==18.1.0" "nvidia-cublas-cu12" "nvidia-cudnn-cu12" librosa soundfile numpy && touch $VW/.ok3; } || fail deps-venv-whisper
$VW/bin/python -c "import av, faster_whisper; assert av.__version__ == '18.1.0', av.__version__; print('deps whisper ok av', av.__version__)" >> $LOG 2>&1 || fail deps-cek-whisper
NVLIB=$(ls -d $VW/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | paste -sd:); [ -n "$NVLIB" ] || fail nvlib-kosong
$VT/bin/python -m pip freeze > $OUT/freeze_venv_wlatih.txt; $VW/bin/python -m pip freeze > $OUT/freeze_venv_whisper.txt
[ -f $MD/.ok ] || { $VT/bin/python -c "from huggingface_hub import snapshot_download as s; s('openai/whisper-large-v3', local_dir='$MD', allow_patterns=['*.json','*.safetensors','*.txt','*.tiktoken'])" >> $LOG 2>&1 && touch $MD/.ok; } || fail unduh-model
[ -f $MZ/.ok ] || { $VT/bin/python -c "from huggingface_hub import snapshot_download as s; s('Systran/faster-whisper-large-v3', local_dir='$MZ')" >> $LOG 2>&1 && [ -s $MZ/model.bin ] && touch $MZ/.ok; } || fail unduh-zs
# --- dev 372 mp3 (whisper_unit.sh persis) ---
if [ ! -d $LIT_DATA/dev/indonesian_dev/clips ]; then
  lit_s3 cp "$S3L/devset.tar.gz" $LIT_DATA/devset.tar.gz $REG --only-show-errors || fail s3-devset
  mkdir -p $LIT_DATA/dev && tar -xzf $LIT_DATA/devset.tar.gz -C $LIT_DATA/dev || fail untar-devset; rm -f $LIT_DATA/devset.tar.gz
fi
[ "$(ls $LIT_DATA/dev/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
C=$LIT_DATA/dev/indonesian_dev/clips; K=$JOB/kemas; export LD_LIBRARY_PATH="$NVLIB:${LD_LIBRARY_PATH:-}"
dump(){ # $1 dir CT2, $2 nama, [$3 limit]
  timeout 3600 $VW/bin/python $K/143_whisper_paket.py --clips $C --ids $K/ids_dev_all.txt --model $1 --wav $LIT_DATA/devwav --out $OUT/dump --lib $K --nama $2 ${3:+--limit $3} >> $OUT/dump_$2.txt 2>&1 || { tail -15 $OUT/dump_$2.txt; return 1; }
  grep SELESAI $OUT/dump_$2.txt | tail -1 | tee -a $LOG
}
# --- PEMBANDING ZS lebih dulu (jalur dump = paket?): dump ZS 372 → dibandingkan wzs_u (k1 image juri) di VPS ---
[ -s $OUT/dump/wzs_ulang.jsonl ] || dump $MZ wzs_ulang || fail dump-zs
[ "$(grep -c . $OUT/dump/wzs_ulang.jsonl)" = 372 ] || fail dump-zs-bukan-372
# --- data latih: blok d1_prep.sh (ambil + d1_prep.py) ---
if [ ! -f $LIT_DATA/manifest/train_full.jsonl ]; then
  ambil(){ # nama url_s3 [sha16]
    [ -f $LIT_DATA/raw/.$1.ok ] && { say "$1 sudah ada"; return 0; }
    # 2 Okt 13:3x (FAIL 13wt s3-slr35: B2 IncompleteRead di lit_s3 cp tunggal) → jalur tangguh bersama lib_job (Range paralel + ulang + cek ukuran = objek B2)
    say "ambil $1"; _sz=$(lit_s3 ls "$2" $REG | awk -v k="$(basename "$2")" '$4==k{print $3}'); [ -n "$_sz" ] || fail "s3-ukuran-$1"
    lj_unduh_besar "$2" $LIT_DATA/raw/$1.arsip "$_sz" $REG || fail "s3-$1"
    if [ -n "${3:-}" ]; then echo "$(sha256sum $LIT_DATA/raw/$1.arsip | cut -c1-16)" | grep -q "$3" || fail "sha-$1"; fi
    mkdir -p $LIT_DATA/raw/$1; case "$2" in *.tar.gz|*.tgz) tar -I pigz -xf $LIT_DATA/raw/$1.arsip -C $LIT_DATA/raw/$1 || fail "untar-$1";; *.tar) tar -xf $LIT_DATA/raw/$1.arsip -C $LIT_DATA/raw/$1 || fail "untar-$1";; esac
    rm -f $LIT_DATA/raw/$1.arsip; touch $LIT_DATA/raw/.$1.ok; say "$1 selesai: $(find $LIT_DATA/raw/$1 -type f | wc -l) berkas"
  }
  ambil devset "$S3L/devset.tar.gz" effcb1b34991e3ba
  ambil jember_latih "$S3L/latih_paket.tar.gz"
  ambil jember_val "$S3L/val_paket.tar.gz"
  ambil cv_jv "$S3/raw/cv_jv_spontan_4.tar.gz"
  ambil slr41 "$S3/raw/slr41.tar"
  ambil cv_id "$S3/raw/cv_id_26.tar.gz"
  ambil slr35 "$S3L/prep_jbr/data_jawa.tar"
  say "d1_prep FULL"; $VT/bin/python $JOB/d1_prep.py --manifest $JOB/manifest --raw $LIT_DATA/raw --out $LIT_DATA --jobs $(nproc) > $OUT/d1_prep.txt 2>&1 || { tail -8 $OUT/d1_prep.txt; fail d1-prep; }
  N=$(grep -c . $LIT_DATA/manifest/train_full.jsonl); [ "$N" -ge 20000 ] || fail "d1-count n=$N"; rm -rf "${LIT_DATA:?}"/raw; say "d1_prep DONE n=$N"
fi
# --- EXTRA podcast/jatengsin3/u0b (blok omni7b_jv.sh persis) ---
for EX in podcast jatengsin3 u0b; do
  for coba in 1 2; do
    if [ ! -f $LIT_DATA/rawx/.${EX}.ok ]; then
      mkdir -p $LIT_DATA/rawx; _sz=$(lit_s3 ls "$S3/raw/${EX}_wav.tar" $REG | awk -v k="${EX}_wav.tar" '$4==k{print $3}'); [ -n "$_sz" ] || fail "extra-ukuran-$EX"   # 2 Okt 17:5x (kelas IncompleteRead B2 13wt/08wsk4): unduh tar EXTRA tangguh + cek ukuran = objek B2
      lj_unduh_besar "$S3/raw/${EX}_wav.tar" $LIT_DATA/rawx/${EX}_wav.tar "$_sz" $REG || fail "extra-s3-$EX"
      say "EXTRA $EX: tar $(stat -c %s $LIT_DATA/rawx/${EX}_wav.tar) bita"
      rm -rf "${LIT_DATA:?}"/rawx/x_$EX "${LIT_DATA:?}"/wav/$EX; mkdir -p $LIT_DATA/rawx/x_$EX
      tar -xf $LIT_DATA/rawx/${EX}_wav.tar -C $LIT_DATA/rawx/x_$EX || fail "extra-untar-$EX"
      mv $LIT_DATA/rawx/x_$EX/wav_$EX $LIT_DATA/wav/$EX || fail "extra-mv-$EX"
      rm -rf "${LIT_DATA:?}"/rawx/${EX}_wav.tar "${LIT_DATA:?}"/rawx/x_$EX
    fi
    NF=$(ls $LIT_DATA/wav/$EX | wc -l); NZ=$(find $LIT_DATA/wav/$EX -maxdepth 1 -name '*.wav' -size 0 | wc -l)
    if [ "$NZ" -eq 0 ] && [ "$NF" -ge 1000 ] && $VT/bin/python -c "
import soundfile as sf, glob, random; fs=sorted(glob.glob('$LIT_DATA/wav/$EX/*.wav')); random.seed(0)
for p in random.sample(fs, 3): i=sf.info(p); assert i.samplerate==16000 and i.frames>0, p
print('EXTRA $EX utuh: sampel 3 OK')" >> $LOG 2>&1; then touch $LIT_DATA/rawx/.${EX}.ok; break; fi
    say "EXTRA $EX TIDAK UTUH: $NZ dari $NF berkas 0 bita / sampel gagal (percobaan $coba)"; rm -f $LIT_DATA/rawx/.${EX}.ok
    [ "$coba" -eq 2 ] && fail "extra-kosong-$EX"
  done
done
[ -f $MAN ] || lit_s3 cp "$S3/arsip_volume/lit-v2-intiF1/fullft/omni_latih.jsonl" $MAN $REG --only-show-errors || fail s3-manifest-latih
# manifest inti B → baris Whisper {audio, ref, duration dtk, seg [[0, dur, ref]]} (≤29,9 dtk; dev dilarang; wav wajib ada)
KECUALI="${KECUALI:-}" $VT/bin/python - $MAN $W/train_whisper.jsonl <<'PYM' >> $LOG 2>&1 || fail manifest-latih
import json, os, sys, collections
R = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
assert len(R) == 52025, len(R); assert not any(r['sumber'] == 'dev' for r in R), 'dev di manifest latih'
hilang = [r['audio'] for r in R if not os.path.exists(r['audio'])]; assert not hilang, f'wav latih hilang {len(hilang)} {hilang[:3]}'
n = pj = kec = 0; jam = collections.Counter(); KEC = set(x for x in os.environ.get('KECUALI', '').split(',') if x)   # 2 Okt 09:3x (WLR): sumber dibuang (mis. jatengsin3,u0b)
with open(sys.argv[2], 'w', encoding='utf-8') as fo:
    for r in R:
        d = int(r['duration']) / 1000.0; ref = r['ref'].strip()
        if r['sumber'] in KEC: kec += 1; continue
        if d > 29.9: pj += 1; continue
        assert ref, r['id']
        fo.write(json.dumps({'audio': r['audio'], 'ref': ref, 'duration': d, 'seg': [[0.0, d, ref]], 'sumber': r['sumber'], 'tag': r['tag']}, ensure_ascii=False) + '\n'); n += 1; jam[r['sumber']] += d / 3600
print(f'manifest Whisper n={n} · >29,9 dtk dibuang {pj} · KECUALI {sorted(KEC)} dibuang {kec} · jam {sum(jam.values()):.1f} · ' + ' '.join(f'{k} {v:.1f}' for k, v in jam.most_common()))
PYM
TB=$W/train_whisper.jsonl; [ "$(grep -c . $TB)" -ge "${MIN_BARIS:-51000}" ] || fail data-whisper-kurang
# --- SMOKE: latih 2 langkah (4 contoh) → gabung → CT2 → dump 3 klip dev ---
if [ ! -f $W/.smoke.ok ]; then
  say SMOKE; head -8 $TB > $W/smoke.jsonl
  timeout 1800 $VT/bin/python $JOB/wlj/latih_whisper.py --model $MD --data $W/smoke.jsonl --out $W/smoke --langkah 2 --simpan 2 --bs 2 --ga 1 --warmup 1 --smoke > $OUT/smoke_latih.txt 2>&1 || { tail -20 $OUT/smoke_latih.txt; fail smoke-latih; }
  grep -E "loss langkah pertama|param latih" $OUT/smoke_latih.txt | tee -a $LOG
  timeout 1800 $VT/bin/python $JOB/wlj/gabung_ct2.py --model $MD --adapter $W/smoke/langkah_2 --out $W/smoke_ct2 > $OUT/smoke_ct2.txt 2>&1 || { tail -20 $OUT/smoke_ct2.txt; fail smoke-ct2; }
  timeout 900 $VW/bin/python $K/143_whisper_paket.py --clips $C --ids $K/ids_dev_all.txt --model $W/smoke_ct2 --wav $LIT_DATA/devwav --out $W/smoke_dump --lib $K --nama smoke --limit 3 > $OUT/smoke_dump.txt 2>&1 || { tail -20 $OUT/smoke_dump.txt; fail smoke-dump; }
  [ "$(grep -c . $W/smoke_dump/smoke.jsonl)" = 3 ] || fail smoke-dump-bukan-3
  rm -rf "${W:?}"/smoke "${W:?}"/smoke_ct2 "${W:?}"/smoke_ct2_hf "${W:?}"/smoke_dump; touch $W/.smoke.ok
fi
# --- LATIH penuh ---
say "LATIH langkah=$LANGKAH data=$TB"
timeout 21600 $VT/bin/python $JOB/wlj/latih_whisper.py --model $MD --data $TB --out $W/lora --langkah $LANGKAH --simpan $SIMPAN ${TAG_BARIS:+--bahasa id,jw --tag-per-baris} ${BS:+--bs $BS} ${GA:+--ga $GA} 2>&1 | tee -a $OUT/latih.txt | grep --line-buffered -E "DENYUT langkah [0-9]*00/|SIMPAN|RESUME|data latih|loss langkah pertama" | stdbuf -oL cut -c1-200 >> $LOG
[ "${PIPESTATUS[0]}" = 0 ] || { tail -20 $OUT/latih.txt; fail latih; }
grep -E "SELESAI" $OUT/latih.txt | tail -1 | tee -a $LOG
for s in $(echo $CEK | tr ',' ' '); do lit_s3 sync $W/lora/langkah_$s "$OUTS3/adapter_$s/" $REG --only-show-errors --exclude "optim.pt" || fail "s3-adapter-$s"; done
# --- CT2 + DUMP tiap checkpoint (jalur paket) ---
for s in $(echo $CEK | tr ',' ' '); do
  [ -d $W/lora/langkah_$s ] || fail "checkpoint-$s-tak-ada"
  timeout 3600 $VT/bin/python $JOB/wlj/gabung_ct2.py --model $MD --adapter $W/lora/langkah_$s --out $W/ct2_$s > $OUT/ct2_$s.txt 2>&1 || { tail -20 $OUT/ct2_$s.txt; fail "ct2-$s"; }
  [ -s $OUT/dump/wl$s.jsonl ] || dump $W/ct2_$s wl$s || fail "dump-$s"
  [ "$(grep -c . $OUT/dump/wl$s.jsonl)" = 372 ] || fail "dump-$s-bukan-372"
  if [ -n "${TAG_BARIS:-}" ]; then [ -s $OUT/dump/wl${s}jw.jsonl ] || timeout 3600 $VW/bin/python $K/143_whisper_paket.py --clips $C --ids $K/ids_dev_all.txt --model $W/ct2_$s --wav $LIT_DATA/devwav --out $OUT/dump --lib $K --nama wl${s}jw --lang jw >> $OUT/dump_wl${s}jw.txt 2>&1 || fail "dump-$s-jw"; grep SELESAI $OUT/dump_wl${s}jw.txt | tail -1 | tee -a $LOG; fi
  lit_s3 sync $W/ct2_$s "$OUTS3/ct2_$s/" $REG --only-show-errors || fail "s3-ct2-$s"
done
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
for f in $OUT/dump/wzs_ulang.jsonl $(for s in $(echo $CEK | tr ',' ' '); do echo $OUT/dump/wl$s.jsonl; done); do
  L=$(sha256sum $f | cut -d' ' -f1); R=$(lit_s3 cp "$OUTS3/out/dump/$(basename $f)" - $REG | sha256sum | cut -d' ' -f1); [ "$L" = "$R" ] || fail "sha-$(basename $f)"
done
echo "DONE n=372x$(( $(echo $CEK | tr ',' '\n' | wc -l) + 1 )) cek=$CEK langkah=$LANGKAH sha=ok runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/WHISPERLORA_JV_DONE-$RUNID" $REG || fail s3-marker
say "DONE"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
