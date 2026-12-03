#!/bin/bash
# K_FT_OMNI — fine-tune DECODER omniASR_LLM_7B_v2 (encoder BEKU) utk azz (SLR92 39 j, J3) + nhi (WSP); volume /data persisten: venv, data, fitur, ckpt.
# PHASE=prep  (CPU on-demand): venv torch cu128 + unduh paket_latih (parquet J3 ds_campur) + hf_omni7b + dev16k → marker DONE (PREP n=0)
# PHASE=cache (GPU): cache_fitur.py → /data/fitur/*.safetensors (skip-done per shard, gerbang fidelitas batch vs tunggal) → DONE (CACHE n=<klip>)
# PHASE=train (GPU): latih_decoder.py (eval-0 = gerbang fidelitas WER≈39,4; SMOKE N langkah; penuh; resume state.pt) → DONE n=337 wer_best=
# PHASE=all   (GPU): cache lalu train.
# DOKCEK: k_kemas_v2.sh (volume/mount/sync/marker, teruji 3 Sep), eval_omni.sh (apt + venv torch cu128, teruji 2 Sep), omni_hf.py (sintaks decoder,
#         fidelitas 6/6), parquet_campur.py (skema ds_campur: text, audio_bytes FLAC int8, corpus, split, audio_size), praterbang_nah.sh (ceklis).
set -u; export DEBIAN_FRONTEND=noninteractive
RUNID="${RUNID:?RUNID wajib}"; PHASE="${PHASE:-all}"; NAME=k_ft_omni; S3=s3://lomba-arsip-khafid-2026/lomba/nah/v2; S3N=s3://lomba-arsip-khafid-2026/lomba/nah; S3L=s3://lomba-arsip-khafid-2026/lomba; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"   # 4 Sep: gudang B2
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out_k; PY=/data/venv/bin/python; export OUT
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID phase=$PHASE $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/K_FT_OMNI_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
selesai(){ kill ${SYNC:-0} 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; echo "$1 runid=$RUNID phase=$PHASE $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/K_FT_OMNI_DONE-$RUNID" $REG || fail s3-marker; say "DONE $1"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 0; }
command -v aws >/dev/null || { curl -sS -m 120 https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscliv2.zip && python3 -c "import zipfile;zipfile.ZipFile('/tmp/awscliv2.zip').extractall('/tmp/awscli')" && chmod -R +x /tmp/awscli/aws && /tmp/awscli/aws/install >/dev/null 2>&1; }
command -v aws >/dev/null || { echo "FAIL alasan=awscli" | tee -a $LOG; sleep 60; poweroff; exit 1; }
aws s3 ls "$MARK/K_FT_OMNI_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "sudah DONE (skip-done)"; exit 0; }
# --- volume data persisten (identik k_kemas_v2.sh) ---
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-volume; blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount; mkdir -p $OUT /data/ds /data/omni7b /data/fitur /data/out_ft; rm -rf $OUT/*
# 3 Sep 19:52: sapu aman sebelum gerbang disk — semua ada salinan S3: zip versi lama (simpan hanya VER_JAGA, default v5), staging reshard /data/v[0-9]*, tmp zip, state.pt, decoder fold
VJ="${VER_JAGA:-v7}"; for z in /data/zip/submission_nah_*.zip; do [ -f "$z" ] || continue; [ "$(basename $z)" = "submission_nah_${VJ}.zip" ] || { say "sapu $z"; rm -f "$z"; }; done; rm -rf /data/v[0-9]* /data/zip/*_tmp.zip; rm -f /data/out_ft*/state.pt /data/out_fold*/state.pt /data/out_final*/state.pt /data/out_fold*/*.safetensors 2>/dev/null
# 4 Sep 12:20: gerbang disk gagal (29G<30G) saat pack v7 — sapu lapis-2 bila sempit: salinan ganda finalenc (decoder_best/last & lora_best/last = duplikat decoder_final/lora.safetensors, ada di B2) + parquet /data/ds bila fase ini tak butuh (unduh-ulang B2 gratis)
if [ "$(df --output=avail -BG /data | tail -1 | tr -dc 0-9)" -lt 40 ]; then say "disk sempit: sapu lapis-2"; rm -f /data/out_final*/decoder_best.safetensors /data/out_final*/decoder_last.safetensors /data/out_final*/lora_best.safetensors /data/out_final*/lora_last.safetensors; case "$PHASE" in prep|prep2|cache|all|foldenc|finalenc) :;; *) rm -rf /data/ds;; esac; du -sh /data/* 2>/dev/null | sort -h | tail -n 8; fi
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 30 ] || fail=disk fail "disk /data ${AVAIL}G<30G"; say "volume $DEV di /data, sisa ${AVAIL}G PHASE=$PHASE"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
say "deps PHASE=$PHASE"; case "$PHASE" in cache|train|all|fold|foldspk|foldlid|foldfix|foldenc|finalenc|final) nvidia-smi -L || fail deps-gpu;; *) say "fase CPU: lewati cek GPU";; esac   # 3 Sep 18:02: hanya fase GPU yang butuh nvidia-smi
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y python3-venv python3-dev build-essential libsndfile1 ffmpeg unzip zip >/dev/null 2>&1 && { ok=1; break; }; say "apt gagal $i"; sleep 20; done; [ "$ok" = 1 ] || fail apt
# --- venv di volume (skip-done bila impor lengkap) ---
if ! $PY -c "import torch, transformers, safetensors, sentencepiece, soundfile, pyarrow, jiwer" 2>/dev/null; then
  say "venv /data/venv (torch 2.8.0 cu128, transformers 4.57.6)"; rm -rf /data/venv; python3 -m venv /data/venv || fail venv
  $PY -m pip install -q --upgrade pip || fail pip-up
  $PY -m pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch
  $PY -m pip install -q "transformers==4.57.6" safetensors sentencepiece soundfile pyarrow numpy jiwer pandas typer || fail pip-deps
  $PY -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" || fail venv-cek
else say "venv sudah ada (skip-done)"; fi
$PY -c "import pandas, typer" 2>/dev/null || { say "tambah pandas typer (score_official.py)"; $PY -m pip install -q pandas typer || fail pip-pandas; }
# --- bahan (skip-done) ---
[ -f /data/omni7b/omni_config.json ] && [ "$(ls /data/omni7b/model-*.safetensors 2>/dev/null | wc -l)" = 4 ] || { say "unduh hf_omni7b (15,6 GB)"; aws s3 sync $S3N/hf_omni7b/ /data/omni7b/ $REG --only-show-errors --exclude '*' --include 'model-*.safetensors' --include 'omni_config.json' || fail s3-omni; }
[ "$(ls /data/omni7b/model-*.safetensors | wc -l)" = 4 ] || fail omni-shard; cp /root/job/omniASR_tokenizer_written_v2.model /data/omni7b/
if ! [ "$(ls /data/dev16k/*.wav 2>/dev/null | wc -l)" = 337 ]; then say "unduh dev16k"; aws s3 cp $S3N/dev16k.tgz /data/dev16k.tgz $REG --only-show-errors || fail s3-dev; rm -rf /data/dev16k /data/dev16k_tmp; mkdir -p /data/dev16k /data/dev16k_tmp; tar xzf /data/dev16k.tgz -C /data/dev16k_tmp || fail dev-tar; find /data/dev16k_tmp -maxdepth 3 -name '*.wav' -exec mv {} /data/dev16k/ \; ; rm -rf /data/dev16k_tmp; fi
[ "$(ls /data/dev16k/*.wav | wc -l)" = 337 ] || fail dev-count; cp /root/job/dev_metadata.tsv /data/dev_metadata.tsv
DS=/data/ds/ds_campur
# 9 Sep KONVENSI V2: DS_V2=1 → parquet ds_campur_v2 (Turns dibuang, "..." dipertahankan) dari B2 prep_nhi_v2 (dibuat PHASE=prep2)
if [ "${DS_V2:-0}" = 1 ] && [ "$PHASE" != prep2 ]; then DS=/data/ds/ds_campur_v2; [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ] || { say "unduh ds_campur_v2 dari B2"; aws s3 sync $S3L/prep_nhi_v2/ds_campur_v2/ $DS/ $REG --only-show-errors || fail s3-dsv2; }; [ "$(find $DS -name '*.parquet' | wc -l)" -ge 3 ] || fail dsv2-kosong; say "DS_V2 aktif: $DS ($(find $DS -name '*.parquet' | wc -l) parquet)"; fi
# 5 Sep: PULIHKAN artefak volume dari B2 volume_arsip bila hilang (volume nah-ft dihapus 4 Sep malam; arsip 84 objek terverifikasi)
pulih(){ local d=$1 f=$2 sz=${3:-}; if [ -f "/data/$d/$f" ] && { [ -z "$sz" ] || [ "$(stat -c %s /data/$d/$f)" = "$sz" ]; }; then return 0; fi   # 9 Sep: ukuran salah = pulihkan ULANG (bukan FAIL); insiden gprep 104630g: berkas jadi tak sah saat boot kedua
  say "pulihkan /data/$d dari B2 volume_arsip (ada=$([ -f /data/$d/$f ] && stat -c %s /data/$d/$f || echo tidak) harap=${sz:-apa saja})"; rm -f "/data/$d/$f"; aws s3 sync $S3N/volume_arsip/$d/ /data/$d/ $REG --only-show-errors || fail pulih-$d
  [ -f "/data/$d/$f" ] || fail pulih-$d-kosong; [ -z "$sz" ] || [ "$(stat -c %s /data/$d/$f)" = "$sz" ] || fail pulih-$d-ukuran; }
case "$PHASE" in prep|fold|foldspk|foldlid|foldfix|foldenc|finalenc|final|lid|pack) pulih out_ft_azz decoder_best.safetensors 2640532336; pulih out_lid lid.safetensors; pulih out_finalenc decoder_final.safetensors 2640532336
  [ -f /data/out_finalenc/lora.json ] || fail pulih-lora-json; say "artefak volume: $(ls /data/out_ft_azz /data/out_lid /data/out_finalenc | tr '\n' ' ')";; esac
case "$PHASE" in prep|prep2|cache|all|foldenc|finalenc) BUTUH_PQ=1;; *) BUTUH_PQ=0;; esac   # 3 Sep 18:10: parquet hanya utk cache fitur; fase lain jangan unduh ulang 10,8 GB (SAPU_VOLUME menghapusnya)
if [ "$BUTUH_PQ" = 1 ] && ! [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ]; then say "unduh paket_latih J3 (10,8 GB, 3 bagian)"; for p in 0 1 2; do aws s3 cp $S3L/prep_nhi/paket_latih.tar.part$p /data/paket_latih.tar.part$p $REG --only-show-errors || fail s3-paket$p; done; cat /data/paket_latih.tar.part0 /data/paket_latih.tar.part1 /data/paket_latih.tar.part2 > /data/paket_latih.tar && rm -f /data/paket_latih.tar.part?; tar xf /data/paket_latih.tar -C /data/ds || fail paket-tar; rm -f /data/paket_latih.tar; fi
[ "$BUTUH_PQ" = 1 ] && { say "parquet: $(find $DS -name '*.parquet' | wc -l) berkas; $(du -sh $DS | cut -f1)"; find $DS -name '*.parquet' | head -4; }
# 5 Sep: replay korpus CC0 CV26 (ncx/nlv) — parquet dibuat di VPS (prep_cv26.py) → B2 lomba/prep_cv26/ds_cv26/version=0/corpus=cv26_*/...; disinkron ke $DS bila REPLAY_CORPUS menyebut cv26
for part in $(echo "${REPLAY_CORPUS:-}" | tr ',' ' '); do c=${part%%:*}; case "$c" in slr92|tetelancingo|"") continue;; cv26_*) SRC=$S3L/prep_cv26/ds_cv26;; tts_*) SRC=$S3L/prep_tts/ds_tts;; *) fail replay-korpus-tak-dikenal-$c;; esac   # 9 Sep: korpus eksternal (CV26, TTS) disinkron dari B2 bila belum ada
  [ "$(find $DS/version=0/corpus=$c -name '*.parquet' 2>/dev/null | wc -l)" -ge 1 ] || { say "unduh parquet $c dari $SRC"; aws s3 sync $SRC/version=0/corpus=$c/ $DS/version=0/corpus=$c/ $REG --only-show-errors || fail s3-$c; }; [ "$(find $DS/version=0/corpus=$c -name '*.parquet' | wc -l)" -ge 1 ] || fail parquet-$c-kosong; done
if [ "$PHASE" = prep ]; then selesai "PREP n=0 venv+omni7b+dev16k+parquet siap"; fi
# --- PREP2 (CPU): perbaiki parquet SLR92 → ds_campur_v2 (perbaiki_parquet.py + peta_v2.tsv) → B2 prep_nhi_v2 ---
if [ "$PHASE" = prep2 ]; then
  cd /root/job; [ -f peta_v2.tsv ] || fail prep2-peta; rm -rf /data/ds/ds_campur_v2
  $PY perbaiki_parquet.py $DS /data/ds/ds_campur_v2 peta_v2.tsv 2>&1 | tee $OUT/prep2_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "prep2 rc=$rc"
  N2=$(grep -oE 'PARQUET-V2-SELESAI n=[0-9]+' $OUT/prep2_stdout.txt | grep -oE '[0-9]+$'); [ -n "$N2" ] && [ "$N2" -ge 100000 ] || fail prep2-count
  aws s3 sync /data/ds/ds_campur_v2/ $S3L/prep_nhi_v2/ds_campur_v2/ $REG --only-show-errors || fail s3-prep2
  selesai "PREP2 n=$N2 $(grep PARQUET-V2-SELESAI $OUT/prep2_stdout.txt | cut -c1-120)"
fi
# --- CACHE fitur encoder (GPU) ---
if [ "$PHASE" = cache ] || [ "$PHASE" = all ]; then
  say "CACHE fitur encoder beku (skip-done per shard, resume) MAKS_JAM=${MAKS_JAM:-60}"; cd /root/job
  if [ "${RESET_TRAIN:-0}" = 1 ] && [ -f /data/fitur/index.tsv ]; then say "RESET_TRAIN: buang shard train_* lama"; rm -f /data/fitur/train_*.safetensors /data/fitur/train_*.tmp; grep -v $'\ttrain\t' /data/fitur/index.tsv > /data/fitur/index.tsv.baru; mv /data/fitur/index.tsv.baru /data/fitur/index.tsv; fi
  $PY cache_fitur.py --omni /data/omni7b --ds $DS --dev /data/dev16k --dev-meta /data/dev_metadata.tsv --out /data/fitur --outk $OUT --maks-jam ${MAKS_JAM:-60} ${SEMUA_TET:+--semua-tet} --elipsis ${ELIPSIS:-0} --selaras ${SELARAS:-0} 2>&1 | tee -a $OUT/cache_stdout.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "cache rc=$rc"
  NK=$(grep -oE 'CACHE-SELESAI klip=[0-9]+' $OUT/cache_stdout.txt | tail -1 | grep -oE '[0-9]+$'); [ -n "$NK" ] && [ "$NK" -ge 1000 ] || fail cache-count
  if [ "$PHASE" = cache ]; then selesai "CACHE n=$NK"; fi
fi
# --- TRAIN decoder (GPU) ---
if [ "$PHASE" = train ] || [ "$PHASE" = all ]; then
  # 3 Sep 12:00: routing per dialek — decoder azz dilatih HANYA slr92 (saring 7–22 huruf/dtk: buang tier Turns = nama penutur), pilih epoch by azz;
  #   decoder nhi dilatih tetelancingo (WSP), pilih by nhi. nhw tetap decoder dasar. ep0 dipakai ulang dari /data/out_ft/metrics.json (run-3, LULUS 39,50).
  cd /root/job; EP0=/data/out_ft/metrics.json
  latih(){ # $1 nama $2 corpus $3 pilih $4 epochs $5 lr
    say "TRAIN $1: corpus=$2 pilih=$3 EPOCHS=$4 LR=$5 MAXFR=${MAXFR:-12000} ACCUM=${ACCUM:-2} (resume state.pt)"; mkdir -p $OUT/$1
    $PY latih_decoder.py --omni /data/omni7b --fitur /data/fitur --dev-meta /data/dev_metadata.tsv --out /data/out_ft_$1 --outk $OUT/$1 --epochs $4 --lr $5 --maxfr ${MAXFR:-12000} --accum ${ACCUM:-2} --smoke-steps ${SMOKE_STEPS:-20} --gate-lo ${GATE_LO:-36.5} --gate-hi ${GATE_HI:-42.5} --corpus $2 --pilih $3 --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --ep0-json $EP0 2>&1 | tee -a $OUT/$1/train_stdout.txt; rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] || fail "train-$1 rc=$rc"
    grep -oE 'TRAIN-SELESAI n=337 wer_best=[0-9.]+' $OUT/$1/train_stdout.txt | tail -1 | grep -oE '[0-9.]+$' > $OUT/$1/wer.txt; }
  NA=${TRAIN_NAME:-azz}; latih $NA slr92 azz ${EPOCHS:-3} ${LR:-2e-5}; WA=$(cat $OUT/$NA/wer.txt); [ -n "$WA" ] || fail train-azz-wer   # 9 Sep: TRAIN_NAME=azz2 → /data/out_ft_azz2 (konvensi v2), SKIP_NHI=1 (nhi tak dipakai sejak v9)
  if [ "${SKIP_NHI:-0}" = 1 ]; then WN=skip; else latih nhi tetelancingo nhi ${EPOCHS_NHI:-5} ${LR_NHI:-1e-5}; WN=$(cat $OUT/nhi/wer.txt); [ -n "$WN" ] || fail train-nhi-wer; fi
  for d in $NA $([ "${SKIP_NHI:-0}" = 1 ] || echo nhi); do aws s3 sync /data/out_ft_$d "$OUTS3/ft_$d" $REG --only-show-errors --exclude 'state.pt' || fail s3-ft-$d; done
  selesai "TRAIN n=337 wer_azz=$WA wer_nhi=$WN"
fi
# --- FOLD (GPU): dev-di-akhir bersih — utk tiap init (dec_azz, base) & fold 1..3: latih di dev luar fold (+replay), eval fold; WER gabungan 3 fold per dialek ---
if [ "$PHASE" = fold ]; then
  cd /root/job; EP0=/data/out_ft/metrics.json; mkdir -p $OUT/fold
  for INIT in $(echo "${FOLD_INITS:-azz,base}" | tr "," " "); do   # 3 Sep 13:20: nilai env TANPA spasi (spasi memecah baris `RUNID=.. ENV=.. bash job` di startup script → job tak jalan)
    IARG=""; [ "$INIT" = azz ] && { IARG="--init /data/out_ft_azz/decoder_best.safetensors"; [ -f /data/out_ft_azz/decoder_best.safetensors ] || fail fold-init-azz; }
    for K in 1 2 3; do
      say "FOLD init=$INIT fold=$K/3 EPOCHS=${EPOCHS_FOLD:-4} LR=${LR_FOLD:-1e-5}"; O=/data/out_fold_${INIT}_$K; rm -rf $O; mkdir -p $OUT/fold/${INIT}_$K
      $PY latih_decoder.py --omni /data/omni7b --fitur /data/fitur --dev-meta /data/dev_metadata.tsv --out $O --outk $OUT/fold/${INIT}_$K --epochs ${EPOCHS_FOLD:-4} --lr ${LR_FOLD:-1e-5} --warmup 20 --maxfr ${MAXFR:-12000} --accum 1 --smoke-steps 0 --gate-lo 0 --gate-hi 1e9 --corpus slr92 --pilih SEMUA --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --dev-fold $K/3 --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} $IARG 2>&1 | tee -a $OUT/fold/${INIT}_$K/train_stdout.txt; rc=${PIPESTATUS[0]}
      [ "$rc" = 0 ] || fail "fold-$INIT-$K rc=$rc"
    done
  done
  $PY - <<'PY' 2>&1 | tee $OUT/fold/ringkasan.txt || fail fold-ringkas
import json, os, csv, collections, sys, jiwer; sys.path.insert(0, '/root/job'); from score_official import normalize_text
OUT = os.environ['OUT']; dev = {os.path.splitext(r['audio_filename'])[0]: r for r in csv.DictReader(open('/data/dev_metadata.tsv', encoding='utf-8'), delimiter='\t')}
def muat(p): return {l.split('\t')[0].replace('.mp3', ''): (l.rstrip('\n').split('\t', 1)[1] if '\t' in l else '') for l in open(p, encoding='utf-8')}
for init in os.environ.get('FOLD_INITS', 'azz,base').replace(',', ' ').split():
    hyp = {}; ep = []
    for K in (1, 2, 3):
        m = json.load(open(f'/data/out_fold_{init}_{K}/metrics.json')); e = m['best'][0]; ep.append((K, e, m['best'][2], m.get('ep0')))
        hyp.update(muat(f'{OUT}/fold/{init}_{K}/hyp_ep{e}.tsv'))
    g = collections.defaultdict(lambda: ([], []))
    for k, h in hyp.items():
        for grp in ('SEMUA', dev[k]['language']): g[grp][0].append(normalize_text(dev[k]['transcript'])); g[grp][1].append(normalize_text(h))
    wer = {grp: round(100 * jiwer.wer(a, b), 2) for grp, (a, b) in g.items()}
    print(f'FOLD-GABUNGAN init={init} n={len(hyp)} WER {wer} | per fold (K, epoch_best, wer_fold, ep0_fold): {ep}')
print('FOLD-SELESAI n=337')
PY
  grep -q 'FOLD-SELESAI n=337' $OUT/fold/ringkasan.txt || fail fold-marker
  selesai "FOLD n=337 $(grep FOLD-GABUNGAN $OUT/fold/ringkasan.txt | cut -c1-150 | tr '\n' ';')"
fi
# --- FOLDSPK (GPU): fold per PENUTUR (N=2, init azz) → batas bawah lintas-penutur utk nhi (dev nhi = 2 penutur, 1 convo) — memutuskan routing nhi→final (v5) ---
if [ "$PHASE" = foldspk ]; then
  cd /root/job; mkdir -p $OUT/foldspk; [ -f /data/out_ft_azz/decoder_best.safetensors ] || fail foldspk-init
  for K in 1 2; do
    say "FOLDSPK fold=$K/2 by speaker init=azz EPOCHS=${EPOCHS_FOLD:-2} LR=${LR_FOLD:-1e-5}"; O=/data/out_foldspk_$K; rm -rf $O; mkdir -p $OUT/foldspk/$K
    $PY latih_decoder.py --omni /data/omni7b --fitur /data/fitur --dev-meta /data/dev_metadata.tsv --out $O --outk $OUT/foldspk/$K --epochs ${EPOCHS_FOLD:-2} --lr ${LR_FOLD:-1e-5} --warmup 20 --maxfr ${MAXFR:-12000} --accum 1 --smoke-steps 0 --gate-lo 0 --gate-hi 1e9 --corpus slr92 --pilih SEMUA --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --dev-fold $K/2 --fold-by speaker --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} --init /data/out_ft_azz/decoder_best.safetensors 2>&1 | tee -a $OUT/foldspk/$K/train_stdout.txt; rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] || fail "foldspk-$K rc=$rc"
  done
  $PY - <<'PY' 2>&1 | tee $OUT/foldspk/ringkasan.txt || fail foldspk-ringkas
import json, os, csv, collections, sys, jiwer; sys.path.insert(0, '/root/job'); from score_official import normalize_text
OUT = os.environ['OUT']; dev = {os.path.splitext(r['audio_filename'])[0]: r for r in csv.DictReader(open('/data/dev_metadata.tsv', encoding='utf-8'), delimiter='\t')}
def muat(p): return {l.split('\t')[0].replace('.mp3', ''): (l.rstrip('\n').split('\t', 1)[1] if '\t' in l else '') for l in open(p, encoding='utf-8')}
for e in ('ep0', 'ep1', 'ep2'):
    hyp = {}
    for K in (1, 2):
        p = f'{OUT}/foldspk/{K}/hyp_{e}.tsv'
        if os.path.exists(p): hyp.update(muat(p))
    if not hyp: continue
    g = collections.defaultdict(lambda: ([], []))
    for k, h in hyp.items():
        for grp in ('SEMUA', dev[k]['language']): g[grp][0].append(normalize_text(dev[k]['transcript'])); g[grp][1].append(normalize_text(h))
    print(f'FOLDSPK-GABUNGAN {e} n={len(hyp)} WER', {grp: round(100 * jiwer.wer(a, b), 2) for grp, (a, b) in g.items()})
print('FOLDSPK-SELESAI n=337')
PY
  grep -q 'FOLDSPK-SELESAI n=337' $OUT/foldspk/ringkasan.txt || fail foldspk-marker
  selesai "FOLDSPK n=337 $(grep FOLDSPK-GABUNGAN $OUT/foldspk/ringkasan.txt | cut -c1-140 | tr '\n' ';')"
fi
# --- LID (CPU cukup): pengenal dialek dari fitur ter-cache → /data/out_lid/lid.safetensors + lid.json (CV per convo/speaker, eksternal-saja) ---
if [ "$PHASE" = lid ]; then
  cd /root/job; mkdir -p $OUT/lid; [ -f /data/fitur/index.tsv ] || fail lid-fitur-hilang; [ "${RESET_LID:-0}" = 1 ] && { say "RESET_LID: latih ulang pengenal"; rm -rf /data/out_lid; }
  $PY lid_dialek.py --fitur /data/fitur --dev-meta /data/dev_metadata.tsv --out /data/out_lid --outk $OUT/lid --n-slr ${N_SLR:-3000} --n-tet ${N_TET:-1500} 2>&1 | tee -a $OUT/lid/stdout.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "lid rc=$rc"; grep -q 'LID-SELESAI n=337' $OUT/lid/stdout.txt || fail lid-marker
  aws s3 sync /data/out_lid "$OUTS3/lid" $REG --only-show-errors || fail s3-lid
  selesai "LID n=337 $(grep -oE 'LID-SELESAI n=337 .*' $OUT/lid/stdout.txt | tail -1 | cut -c1-300)"
fi
# --- FOLDLID (GPU): estimasi BERSIH ujung-ke-ujung v5 — per fold convo: LID dilatih tanpa fold → prediksi dialek fold; decoder fold (init azz, 1 epoch, dev luar fold) dievaluasi di fold
#     dgn lang-id & routing dari dialek TERPREDIKSI (nhi terprediksi → decoder dasar). Gabungan 3 fold = angka yang bisa dipercaya utk v5. ---
if [ "$PHASE" = foldlid ]; then
  cd /root/job; mkdir -p $OUT/foldlid; [ -f /data/out_ft_azz/decoder_best.safetensors ] || fail foldlid-init; [ -f /data/fitur/index.tsv ] || fail foldlid-fitur
  for K in 1 2 3; do
    say "FOLDLID fold=$K/3: LID tanpa fold → prediksi"; O=/data/out_foldlid_$K; rm -rf $O; mkdir -p $O $OUT/foldlid/$K
    $PY lid_dialek.py --fitur /data/fitur --dev-meta /data/dev_metadata.tsv --out $O --outk $OUT/foldlid/$K --n-slr ${N_SLR:-3000} --n-tet ${N_TET:-1500} --pred-fold $K/3 2>&1 | tee -a $OUT/foldlid/$K/lid_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "foldlid-lid-$K rc=$rc"
    cp $O/pred_fold.json $OUT/foldlid/$K/
    say "FOLDLID fold=$K/3: decoder (init azz, 1 epoch) eval dgn dialek terprediksi"
    $PY latih_decoder.py --omni /data/omni7b --fitur /data/fitur --dev-meta /data/dev_metadata.tsv --out $O --outk $OUT/foldlid/$K --epochs 1 --lr ${LR_FOLD:-1e-5} --warmup 20 --maxfr ${MAXFR:-12000} --accum 1 --smoke-steps 0 --gate-lo 0 --gate-hi 1e9 --corpus slr92 --pilih SEMUA --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --dev-fold $K/3 --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} --init /data/out_ft_azz/decoder_best.safetensors --dialek-pred $O/pred_fold.json --eval-base-nhi --beam ${BEAM_EVAL:-1} --lid-thr ${LID_THR:-1.01} 2>&1 | tee -a $OUT/foldlid/$K/train_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "foldlid-$K rc=$rc"
  done
  $PY - <<'PY' 2>&1 | tee $OUT/foldlid/ringkasan.txt || fail foldlid-ringkas
import json, os, csv, collections, sys, jiwer; sys.path.insert(0, '/root/job'); from score_official import normalize_text
OUT = os.environ['OUT']; dev = {os.path.splitext(r['audio_filename'])[0]: r for r in csv.DictReader(open('/data/dev_metadata.tsv', encoding='utf-8'), delimiter='\t')}
def muat(p): return {l.split('\t')[0].replace('.mp3', ''): (l.rstrip('\n').split('\t', 1)[1] if '\t' in l else '') for l in open(p, encoding='utf-8')}
hyp = {}; akur = []
for K in (1, 2, 3):
    hyp.update(muat(f'{OUT}/foldlid/{K}/hyp_ep1.tsv')); akur.append(json.load(open(f'{OUT}/foldlid/{K}/pred_fold.json'))['akurasi'])
g = collections.defaultdict(lambda: ([], []))
for k, h in hyp.items():
    for grp in ('SEMUA', dev[k]['language']): g[grp][0].append(normalize_text(dev[k]['transcript'])); g[grp][1].append(normalize_text(h))
wer = {grp: round(100 * jiwer.wer(a, b), 2) for grp, (a, b) in g.items()}
print(f'FOLDLID-GABUNGAN n={len(hyp)} WER {wer} | akurasi LID per fold {akur}')
print('FOLDLID-SELESAI n=337')
PY
  grep -q 'FOLDLID-SELESAI n=337' $OUT/foldlid/ringkasan.txt || fail foldlid-marker
  selesai "FOLDLID n=337 $(grep FOLDLID-GABUNGAN $OUT/foldlid/ringkasan.txt | cut -c1-300)"
fi
# --- FOLDFIX (GPU): tanpa LID — satu decoder (init azz), lang-id TETAP (LANG_TETAP, default nhw) utk semua klip latih & eval; 3 fold convo → WER bersih per dialek ---
if [ "$PHASE" = foldfix ]; then
  cd /root/job; mkdir -p $OUT/foldfix; [ -f /data/out_ft_azz/decoder_best.safetensors ] || fail foldfix-init
  for K in 1 2 3; do
    say "FOLDFIX fold=$K/3 lang-tetap=${LANG_TETAP:-nhw}"; O=/data/out_foldfix_$K; rm -rf $O; mkdir -p $OUT/foldfix/$K
    $PY latih_decoder.py --omni /data/omni7b --fitur /data/fitur --dev-meta /data/dev_metadata.tsv --out $O --outk $OUT/foldfix/$K --epochs 1 --lr ${LR_FOLD:-1e-5} --warmup 20 --maxfr ${MAXFR:-12000} --accum 1 --smoke-steps 0 --gate-lo 0 --gate-hi 1e9 --corpus slr92 --pilih SEMUA --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --dev-fold $K/3 --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} --init /data/out_ft_azz/decoder_best.safetensors --lang-tetap ${LANG_TETAP:-nhw} 2>&1 | tee -a $OUT/foldfix/$K/train_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "foldfix-$K rc=$rc"
  done
  $PY - <<'PY' 2>&1 | tee $OUT/foldfix/ringkasan.txt || fail foldfix-ringkas
import json, os, csv, collections, sys, jiwer; sys.path.insert(0, '/root/job'); from score_official import normalize_text
OUT = os.environ['OUT']; dev = {os.path.splitext(r['audio_filename'])[0]: r for r in csv.DictReader(open('/data/dev_metadata.tsv', encoding='utf-8'), delimiter='\t')}
def muat(p): return {l.split('\t')[0].replace('.mp3', ''): (l.rstrip('\n').split('\t', 1)[1] if '\t' in l else '') for l in open(p, encoding='utf-8')}
for e in ('ep0', 'ep1'):
    hyp = {}
    for K in (1, 2, 3): hyp.update(muat(f'{OUT}/foldfix/{K}/hyp_{e}.tsv'))
    g = collections.defaultdict(lambda: ([], []))
    for k, h in hyp.items():
        for grp in ('SEMUA', dev[k]['language']): g[grp][0].append(normalize_text(dev[k]['transcript'])); g[grp][1].append(normalize_text(h))
    print(f'FOLDFIX-GABUNGAN {e} n={len(hyp)} WER', {grp: round(100 * jiwer.wer(a, b), 2) for grp, (a, b) in g.items()})
print('FOLDFIX-SELESAI n=337')
PY
  grep -q 'FOLDFIX-SELESAI n=337' $OUT/foldfix/ringkasan.txt || fail foldfix-marker
  selesai "FOLDFIX n=337 $(grep FOLDFIX-GABUNGAN $OUT/foldfix/ringkasan.txt | cut -c1-140 | tr '\n' ';')"
fi
# --- FOLDENC (GPU): v7 — LoRA encoder + decoder dari AUDIO MENTAH, 3 fold convo bersih (lang-id benar); init decoder = dec_azz; replay SLR92 dari parquet ---
# 9 Sep: INIT_DEC_S3=<s3 dir> → tarik decoder init (mis. ft_azz2 konvensi v2) ke dir INIT_DEC bila belum ada di volume (utk finalenc/foldenc di volume lain)
if [ -n "${INIT_DEC_S3:-}" ] && [ -n "${INIT_DEC:-}" ] && ! [ -f "$INIT_DEC" ]; then say "tarik INIT_DEC dari $INIT_DEC_S3"; mkdir -p "$(dirname $INIT_DEC)"; aws s3 sync "$INIT_DEC_S3/" "$(dirname $INIT_DEC)/" $REG --only-show-errors --exclude 'state.pt' --exclude 'decoder_last.safetensors' || fail initdec-s3; [ -f "$INIT_DEC" ] || fail initdec-kosong; [ "$(stat -c %s $INIT_DEC)" = 2640532336 ] || fail initdec-ukuran; fi
if [ "$PHASE" = foldenc ]; then
  cd /root/job; mkdir -p $OUT/foldenc; [ -f /data/out_ft_azz/decoder_best.safetensors ] || fail foldenc-init; [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ] || fail foldenc-parquet
  for K in $(seq 1 ${N_FOLD:-3}); do
    O=/data/out_foldenc_$K; mkdir -p $OUT/foldenc/$K
    if [ "$(cat $O/SELESAI 2>/dev/null)" = "$RUNID" ]; then say "FOLDENC fold=$K SUDAH selesai di volume (RUNID sama; resume pasca-eviksi spot) → pakai hyp tersimpan"; cp $O/hyp/*.tsv $OUT/foldenc/$K/ || fail foldenc-resume-$K; continue; fi   # 5 Sep 13:00: skip-done per fold (user: spot + cekpoin)
    rm -rf $O; say "FOLDENC fold=$K/${N_FOLD:-3} by=${FOLD_BY:-convo} r=${LORA_R:-16} lr_lora=${LR_LORA:-1e-4} lr_dec=${LR_DEC:-1e-5} batch=${BATCH_DETIK:-120}s"
    $PY latih_encoder.py --sasaran ${LORA_SASARAN:-q_proj,k_proj,v_proj,out_proj} --elipsis ${ELIPSIS:-0} --fold-by ${FOLD_BY:-convo} --omni /data/omni7b --init-dec ${INIT_DEC:-/data/out_ft_azz/decoder_best.safetensors} --ds $DS --dev /data/dev16k --dev-meta /data/dev_metadata.tsv --out $O --outk $OUT/foldenc/$K --dev-fold $K/${N_FOLD:-3} --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} --epochs ${EPOCHS_ENC:-1} --lr-dec ${LR_DEC:-1e-5} --lr-lora ${LR_LORA:-1e-4} --r ${LORA_R:-16} --alpha ${LORA_ALPHA:-32} --batch-detik ${BATCH_DETIK:-120} --batch-maks ${BATCH_MAKS:-8} --warmup 20 --aug ${AUG:-0} --beam ${BEAM_ENC:-1} --specaug ${SPECAUG:-0} --aug-eq ${AUG_EQ:-0} --ens-seeds "${ENS_SEEDS:-}" --replay-corpus "${REPLAY_CORPUS:-}" --selaras ${SELARAS:-0} 2>&1 | tee -a $OUT/foldenc/$K/train_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "foldenc-$K rc=$rc"
    mkdir -p $O/hyp; cp $OUT/foldenc/$K/hyp_*.tsv $O/hyp/ && echo "$RUNID" > $O/SELESAI   # cekpoin fold utk resume pasca-eviksi
  done
  $PY - <<'PY' 2>&1 | tee $OUT/foldenc/ringkasan.txt || fail foldenc-ringkas
import json, os, csv, collections, sys, jiwer; sys.path.insert(0, '/root/job'); from score_official import normalize_text
OUT = os.environ['OUT']; dev = {os.path.splitext(r['audio_filename'])[0]: r for r in csv.DictReader(open('/data/dev_metadata.tsv', encoding='utf-8'), delimiter='\t')}
def muat(p): return {l.split('\t')[0].replace('.mp3', ''): (l.rstrip('\n').split('\t', 1)[1] if '\t' in l else '') for l in open(p, encoding='utf-8')}
for e in ('ep0', 'ep1', 'ep2', 'ep3'):
    hyp = {}
    for K in (1, 2, 3):
        p = f'{OUT}/foldenc/{K}/hyp_{e}.tsv'
        if os.path.exists(p): hyp.update(muat(p))
    if not hyp: continue
    g = collections.defaultdict(lambda: ([], []))
    for k, h in hyp.items():
        for grp in ('SEMUA', dev[k]['language']): g[grp][0].append(normalize_text(dev[k]['transcript'])); g[grp][1].append(normalize_text(h))
    print(f'FOLDENC-GABUNGAN {e} n={len(hyp)} WER', {grp: round(100 * jiwer.wer(a, b), 2) for grp, (a, b) in g.items()})
print('FOLDENC-SELESAI n=337')
PY
  grep -q 'FOLDENC-SELESAI n=337' $OUT/foldenc/ringkasan.txt || fail foldenc-marker
  for K in $(seq 1 ${N_FOLD:-3}); do aws s3 sync /data/out_foldenc_$K "$OUTS3/foldenc_$K" $REG --only-show-errors --exclude 'decoder_last.safetensors' || fail s3-foldenc; done   # 5 Sep: BUG "1 2 3" saat N_FOLD=2 → FAIL palsu
  selesai "FOLDENC n=337 $(grep FOLDENC-GABUNGAN $OUT/foldenc/ringkasan.txt | cut -c1-140 | tr '\n' ';')"
fi
# --- FINALENC (GPU): v7 akhir — LoRA encoder + decoder dilatih di SEMUA dev (+replay) 1 epoch dari init dec_azz; eval dev tercemar (sanity) → /data/out_finalenc ---
if [ "$PHASE" = finalenc ]; then
  cd /root/job; O=/data/out_finalenc; rm -rf $O; mkdir -p $OUT/finalenc; [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ] || fail finalenc-parquet
  say "FINALENC r=${LORA_R:-16} lr_lora=${LR_LORA:-1e-4} lr_dec=${LR_DEC:-1e-5} epochs=${EPOCHS_ENC:-1}"
  $PY latih_encoder.py --sasaran ${LORA_SASARAN:-q_proj,k_proj,v_proj,out_proj} --elipsis ${ELIPSIS:-0} --omni /data/omni7b --init-dec ${INIT_DEC:-/data/out_ft_azz/decoder_best.safetensors} --ds $DS --dev /data/dev16k --dev-meta /data/dev_metadata.tsv --out $O --outk $OUT/finalenc --dev-fold all/1 --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} --epochs ${EPOCHS_ENC:-1} --lr-dec ${LR_DEC:-1e-5} --lr-lora ${LR_LORA:-1e-4} --r ${LORA_R:-16} --alpha ${LORA_ALPHA:-32} --batch-detik ${BATCH_DETIK:-120} --batch-maks ${BATCH_MAKS:-8} --warmup 20 --aug ${AUG:-0} --beam ${BEAM_ENC:-1} --specaug ${SPECAUG:-0} --aug-eq ${AUG_EQ:-0} --ens-seeds "${ENS_SEEDS:-}" --replay-corpus "${REPLAY_CORPUS:-}" --selaras ${SELARAS:-0} --eval-maks 60 2>&1 | tee -a $OUT/finalenc/train_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "finalenc rc=$rc"
  cp $O/lora_last.safetensors $O/lora.safetensors; cp $O/decoder_last.safetensors $O/decoder_final.safetensors   # bobot akhir = epoch terakhir (pemilihan by dev tercemar tidak sah)
  aws s3 sync $O "$OUTS3/finalenc" $REG --only-show-errors --exclude 'decoder_best.safetensors' --exclude 'decoder_last.safetensors' || fail s3-finalenc
  selesai "FINALENC n=337 $(grep -oE 'EPOCH [0-9]+ selesai: loss [0-9.]+' $OUT/finalenc/train_stdout.txt | tail -1)"
fi
# --- FINAL (GPU): dev-di-akhir penuh — latih di SEMUA dev ×oversample + replay dari init (azz|base), epoch tetap (dari fold), eval dev = TERCEMAR (hanya sanity) ---
if [ "$PHASE" = final ]; then
  cd /root/job; INIT="${FINAL_INIT:-azz}"; IARG=""; [ "$INIT" = azz ] && IARG="--init /data/out_ft_azz/decoder_best.safetensors"; O=/data/out_final_$INIT; rm -rf $O; mkdir -p $OUT/final_$INIT
  say "FINAL init=$INIT EPOCHS=${EPOCHS_FINAL:-3} LR=${LR_FOLD:-1e-5} oversample=${OVERSAMPLE:-5} replay=${REPLAY_N:-2000}"
  $PY latih_decoder.py --omni /data/omni7b --fitur /data/fitur --dev-meta /data/dev_metadata.tsv --out $O --outk $OUT/final_$INIT --epochs ${EPOCHS_FINAL:-3} --lr ${LR_FOLD:-1e-5} --warmup 20 --maxfr ${MAXFR:-12000} --accum 1 --smoke-steps 0 --gate-lo 0 --gate-hi 1e9 --corpus slr92 --pilih SEMUA --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --dev-fold all/1 --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} $IARG 2>&1 | tee -a $OUT/final_$INIT/train_stdout.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "final-$INIT rc=$rc"
  # bobot akhir = epoch terakhir (decoder_last; pemilihan by dev tercemar tidak sah) 
  cp $O/decoder_last.safetensors $O/decoder_final.safetensors || fail final-bobot
  aws s3 sync $O "$OUTS3/final_$INIT" $REG --only-show-errors --exclude 'state.pt' --exclude 'decoder_best.safetensors' || fail s3-final
  selesai "FINAL n=337 init=$INIT $(grep -oE 'EPOCH [0-9]+ selesai: loss [0-9.]+ WER \{[^}]*\}' $OUT/final_$INIT/train_stdout.txt | tail -1 | cut -c1-120)"
fi
# --- PACK zip v3 (CPU): reshard omni7b + decoder_best → zip dari zip dasar (ganti shard bobot), unggah S3 kemas/$VER ---
# --- ARSIP (CPU; 4 Sep, perintah user "salin yg penting ke B2, jangan boros di verda"): salin isi volume yang TAK ADA di B2 → lomba/nah/volume_arsip/ lalu volume dihapus oleh penunggu.
#     Tidak disalin (sudah di B2 / bisa dibangun ulang): omni7b (hf_omni7b), zip (kemas/), ds parquet (prep_nhi), out_finalenc (v2/k_ft_omni/<runid>/finalenc), dev16k (dev16k.tgz), venv/rt/docker (prep).
if [ "$PHASE" = arsip ]; then
  A=$S3N/volume_arsip; NF=0; NB=0
  for d in fitur out_lid out_ft_azz out_ft_nhw out_ft_nhi out_finalenc; do [ -d /data/$d ] || { say "arsip: /data/$d tidak ada, lewati"; continue; }
    say "arsip $d ($(du -sh /data/$d | cut -f1))"; aws s3 sync /data/$d "$A/$d" $REG --only-show-errors --exclude 'state.pt' --exclude 'decoder_last.safetensors' --exclude 'lora_last.safetensors' --exclude 'lora_best.safetensors' || fail "arsip-$d"
    n=$(find /data/$d -type f ! -name state.pt ! -name decoder_last.safetensors ! -name lora_last.safetensors ! -name lora_best.safetensors | wc -l); m=$(aws s3 ls "$A/$d/" --recursive $REG | wc -l); [ "$m" -ge "$n" ] || fail "arsip-$d hitung lokal $n > B2 $m"; NF=$((NF+n)); done
  for f in /data/dev_metadata.tsv /data/*.tsv /data/*.json; do [ -f "$f" ] && { aws s3 cp "$f" "$A/" $REG --only-show-errors || fail arsip-file; NB=$((NB+1)); }; done
  say "arsip selesai: $NF berkas dir + $NB berkas lepas; daftar isi volume:"; du -sh /data/* 2>/dev/null | sort -h | tail -n 12
  selesai "ARSIP n=$NF berkas dir + $NB lepas → $A"
fi
if [ "$PHASE" = pack ]; then
  VER="${VER:-v3}"; export VER; BASE="${VER_BASE:-v2b}"; say "PACK $VER dari $BASE + decoder routing (PACK_AZZ=${PACK_AZZ:-} PACK_NHW=${PACK_NHW:-} PACK_NHI=${PACK_NHI:-})"; cd /root/job; mkdir -p /data/zip
  # 3 Sep 14:40: sapu sisa run yang dihentikan (state.pt 15,6 GB ×N, decoder fold) — volume tinggal 46 GB, PACK+KEMAS butuh ≈70 GB
  rm -f /data/out_ft*/state.pt /data/out_fold*/state.pt /data/out_final*/state.pt /data/out_fold*/decoder_last.safetensors /data/out_fold*/decoder_best.safetensors /data/zip/*_tmp.zip; rm -rf /data/out_ft /data/out_ft_nhi; say "sapu selesai; sisa /data $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G"; du -sh /data/* 2>/dev/null | sort -h | tail -n 8
  [ "$(df --output=avail -BG /data | tail -1 | tr -dc 0-9)" -ge 36 ] || fail=disk fail "disk /data <36G utk PACK (butuh tmp zip 16 GB + decoder 3 GB)"
  [ -f /data/out_ft_azz/decoder_best.safetensors ] || [ -n "${PACK_AZZ:-}" ] || fail pack-ft-azz-hilang
  [ -f /data/zip/submission_nah_${BASE}.zip ] || { say "unduh zip $BASE"; aws s3 cp $S3N/kemas/$BASE/submission_nah_${BASE}.zip /data/zip/submission_nah_${BASE}.zip $REG --only-show-errors || fail s3-base; }
  # 3 Sep 12:05: PACK routing — zip = zip dasar (v2b) + main.py/rute.py baru + models/dec_azz/decoder.safetensors (+ dec_nhi bila WER nhi lebih baik dari ep0 ≥0,3) + models/routing.json
  $PY - <<'PY' 2>&1 | tee -a $OUT/pack.txt || fail pack-py
import json, os, shutil
V=os.environ.get('VER','v3'); od=f'/data/{V}/models'; shutil.rmtree(f'/data/{V}', ignore_errors=True); os.makedirs(od, exist_ok=True)
rt={'azz':'base','nhw':'base','nhi':'base'}; info={}; amb=float(os.environ.get('PACK_AMBANG','0.3'))
ganti={d: os.environ.get(f'PACK_{d.upper()}') for d in ('azz','nhw','nhi')}   # v4: PACK_AZZ=/data/out_final_azz/decoder_final.safetensors dst (path sama → satu decset dibagi)
if any(ganti.values()):
    nama={}
    for d,pth in ganti.items():
        if not pth: continue
        assert os.path.exists(pth), pth
        if pth not in nama: nama[pth]=f'dec_{len(nama)}'; os.makedirs(f'{od}/{nama[pth]}', exist_ok=True); shutil.copy(pth, f'{od}/{nama[pth]}/decoder.safetensors')
        rt[d]=nama[pth]; info[d]={'sumber':pth}; print(f'{d}: PAKAI {nama[pth]} ← {pth}')
else:
  for d in ('azz','nhi'):
    mp=f'/data/out_ft_{d}/metrics.json'; bp=f'/data/out_ft_{d}/decoder_best.safetensors'
    if not (os.path.exists(mp) and os.path.exists(bp)): print(f'{d}: tidak ada hasil latih → base'); continue
    m=json.load(open(mp)); ep0=m['ep0'][d]; best=m['best'][2][d]; info[d]={'ep0':ep0,'best':best,'epoch':m['best'][0]}
    if best < ep0 - amb: os.makedirs(f'{od}/dec_{d}', exist_ok=True); shutil.copy(bp, f'{od}/dec_{d}/decoder.safetensors'); rt[d]=f'dec_{d}'; print(f'{d}: PAKAI dec_{d} (ep0 {ep0} → {best}, epoch {m["best"][0]})')
    else: print(f'{d}: base (ep0 {ep0}, ft terbaik {best} tidak lebih baik)')
json.dump(rt, open(f'{od}/routing.json','w'), indent=1); json.dump({'routing':rt,'info':info}, open(f'{od}/FT-NOTES.json','w'), indent=1)
lora=os.environ.get('PACK_LORA','')
if lora and os.path.exists(lora): os.makedirs(f'{od}/lora', exist_ok=True); shutil.copy(lora, f'{od}/lora/lora.safetensors'); shutil.copy(os.path.join(os.path.dirname(lora),'lora.json'), f'{od}/lora/'); print('lora disertakan dari', lora)
lid=os.environ.get('PACK_LID','/data/out_lid')
if os.path.exists(f'{lid}/lid.safetensors'): os.makedirs(f'{od}/lid', exist_ok=True); shutil.copy(f'{lid}/lid.safetensors', f'{od}/lid/'); shutil.copy(f'{lid}/lid.json', f'{od}/lid/'); print('lid disertakan dari', lid, json.load(open(f'{lid}/lid.json')).get('akurasi'))
else: print('PERINGATAN: lid tidak ada →', lid)
assert any(v!='base' for v in rt.values()), 'tidak ada decoder ft yang lebih baik dari base — PACK dibatalkan'
print('PACK-SELESAI routing', rt)
PY
  grep -q 'PACK-SELESAI' $OUT/pack.txt || fail pack-marker
  SP=${SRC_PACK:-src_v3}; say "sumber main.py: $SP"; cp /root/job/$SP/main.py /root/job/$SP/rute.py /root/job/$SP/dekode.py /data/$VER/ || fail pack-src; for f in /root/job/$SP/pasca.py /root/job/$SP/konvensi_slr.py /root/job/$SP/leksikon_kapital.json; do [ -f "$f" ] && { cp "$f" /data/$VER/ || fail pack-src2; }; done;   # 9 Sep v5: berkas pasca-proses ikut bila ada [ -n "${DEKODE_JSON:-}" ] && { echo "$DEKODE_JSON" > /data/$VER/models/dekode.json; say "dekode.json: $DEKODE_JSON"; }
  TMPZ=/data/zip/submission_nah_${VER}_tmp.zip; cp /data/zip/submission_nah_${BASE}.zip $TMPZ || fail zip-cp
  ( cd /data/$VER && zip -q -X -0 $TMPZ main.py rute.py dekode.py models/routing.json models/FT-NOTES.json $(find models -name 'decoder.safetensors') $(ls models/lid/* models/dekode.json models/lora/* 2>/dev/null) ) || fail zip-add
  unzip -tq $TMPZ >/dev/null || fail zip-tes; mv $TMPZ /data/zip/submission_nah_${VER}.zip
  unzip -l /data/zip/submission_nah_${VER}.zip | tee $OUT/zip_${VER}.txt | tail -n 14; NSH=$(unzip -l /data/zip/submission_nah_${VER}.zip | grep -c 'decoder.safetensors\|routing.json'); [ "$NSH" -ge 2 ] || fail zip-isi-$NSH
  unzip -p /data/zip/submission_nah_${VER}.zip main.py | diff -q - /root/job/${SRC_PACK:-src_v3}/main.py >/dev/null || fail zip-mainpy
  SHA=$(sha256sum /data/zip/submission_nah_${VER}.zip | cut -c1-16); say "zip $VER $(stat -c %s /data/zip/submission_nah_${VER}.zip) B sha $SHA shard $NSH"
  aws s3 cp /data/zip/submission_nah_${VER}.zip $S3N/kemas/$VER/submission_nah_${VER}.zip $REG --only-show-errors || fail s3-zip-up
  selesai "PACK n=0 ver=$VER zip_sha=$SHA shard=$NSH"
fi
fail "phase-tak-dikenal-$PHASE"
