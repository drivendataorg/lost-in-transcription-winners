#!/bin/bash
# K_FT_OMNI — fine-tune DECODER omniASR_LLM_7B_v2 (encoder BEKU) utk azz (SLR92 39 j, J3) + nhi (WSP); volume $LIT_DATA persisten: venv, data, fitur, ckpt.
# PHASE=prep  (CPU on-demand): venv torch cu128 + unduh paket_latih (parquet J3 ds_campur) + hf_omni7b + dev16k → marker DONE (PREP n=0)
# PHASE=cache (GPU): cache_fitur.py → $LIT_DATA/fitur/*.safetensors (skip-done per shard, gerbang fidelitas batch vs tunggal) → DONE (CACHE n=<klip>)
# PHASE=train (GPU): latih_decoder.py (eval-0 = gerbang fidelitas WER≈39,4; SMOKE N langkah; penuh; resume state.pt) → DONE n=337 wer_best=
# PHASE=all   (GPU): cache lalu train.
# DOKCEK: k_kemas_v2.sh (sync/marker, teruji 3 Sep), eval_omni.sh (venv torch cu128, teruji 2 Sep), omni_hf.py (sintaks decoder,
#         fidelitas 6/6), parquet_campur.py (skema ds_campur: text, audio_bytes FLAC int8, corpus, split, audio_size), praterbang_nah.sh (ceklis).
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; export JOB; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop background loops when the job ends (the cloud VM used to power off)
# 21 Sep (insiden v17): default LoRA = resep TERVALIDASI (pembuat v13–v16 dan acuan sapu SELARAS, keduanya r32/alpha64 + FFN + LR 2e-4).
#   Rantai v17 sempat jatuh ke default lama r16/alpha32/4-sasaran/1e-4 → seed dilatih dgn resep yang tak pernah diukur. Jangan ulangi.
LORA_R="${LORA_R:-32}"; LORA_ALPHA="${LORA_ALPHA:-64}"; LR_LORA="${LR_LORA:-2e-4}"
LORA_SASARAN="${LORA_SASARAN:-q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense}"
RUNID="${RUNID:?RUNID wajib}"; PHASE="${PHASE:-all}"; NAME=k_ft_omni; S3=$LIT_STORE/lomba/nah/v2; S3N=$LIT_STORE/lomba/nah; S3L=$LIT_STORE/lomba; REG=""   # bucket = local folder $LIT_STORE (lit_s3)
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out_k; PY=$LIT_DATA/venv/bin/python; export OUT
exec > >(tee -a "$LOG") 2>&1   # job log (the cloud launcher used to capture it)
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
export BUANG_EJ="${BUANG_EJ:-0}"; say "BUANG_EJ=$BUANG_EJ (1 Okt: 1 = pengisi eh/ej teks Amith dibuang; latih_encoder.amith_ke_lomba)"
export AMITH_BERSIH="${AMITH_BERSIH:-0}"; say "AMITH_BERSIH=$AMITH_BERSIH (1 Okt audit penuh Amith: 1 = [...] klip dibuang, isi kurung/apostrof bentuk lengkap, tanda lepas dibuang)"
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID phase=$PHASE $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/fail_$RUNID.txt "$MARK/K_FT_OMNI_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; exit 1; }
[ "$PHASE" = pack ] && fail "PHASE=pack built the early packages (v3 and later) from a previous archive (VER_BASE, default v2b) and is not part of this release: build the package with jobs/kemas_v2/rantai_v29cp.sh"   # release: no previous archive is published
selesai(){ kill ${SYNC:-0} 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; echo "$1 runid=$RUNID phase=$PHASE $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/K_FT_OMNI_DONE-$RUNID" $REG || fail s3-marker; say "DONE $1"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0; }
lit_s3 ls "$MARK/K_FT_OMNI_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "sudah DONE (skip-done)"; exit 0; }
# --- folder kerja $LIT_DATA ---
if [ -n "${TRAIN_DIALEK:-}" ]; then OUT=$LIT_DATA/d1_$RUNID/control; export OUT; fi
mkdir -p $OUT $LIT_DATA/ds $LIT_DATA/omni7b $LIT_DATA/fitur $LIT_DATA/out_ft
if [ -z "${TRAIN_DIALEK:-}" ]; then rm -rf "${OUT:?}"/*; fi
# 3 Sep 19:52: sapu aman sebelum gerbang disk — semua ada salinan S3: zip versi lama (simpan hanya VER_JAGA, default v5), staging reshard $LIT_DATA/v[0-9]*, tmp zip, state.pt, decoder fold
VJ="${VER_JAGA:-v7}"; for z in $LIT_DATA/zip/submission_nah_*.zip; do [ -f "$z" ] || continue; [ "$(basename $z)" = "submission_nah_${VJ}.zip" ] || { say "sapu $z"; rm -f "$z"; }; done; rm -rf "${LIT_DATA:?}"/v[0-9]* "${LIT_DATA:?}"/zip/*_tmp.zip; rm -f $LIT_DATA/out_ft*/state.pt $LIT_DATA/out_fold*/state.pt $LIT_DATA/out_final*/state.pt $LIT_DATA/out_fold*/*.safetensors 2>/dev/null
# 4 Sep 12:20: gerbang disk gagal (29G<30G) saat pack v7 — sapu lapis-2 bila sempit: salinan ganda finalenc (decoder_best/last & lora_best/last = duplikat decoder_final/lora.safetensors, ada di B2) + parquet $LIT_DATA/ds bila fase ini tak butuh (unduh-ulang B2 gratis)
if [ "$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)" -lt 40 ]; then say "disk sempit: sapu lapis-2"; rm -f $LIT_DATA/out_final*/decoder_best.safetensors $LIT_DATA/out_final*/decoder_last.safetensors $LIT_DATA/out_final*/lora_best.safetensors $LIT_DATA/out_final*/lora_last.safetensors; case "$PHASE" in prep|prep2|vc|cache|all|foldenc|finalenc) :;; *) rm -rf "${LIT_DATA:?}"/ds;; esac; du -sh $LIT_DATA/* 2>/dev/null | sort -h | tail -n 8; fi
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 30 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<30G"; say "folder kerja $LIT_DATA, sisa ${AVAIL}G PHASE=$PHASE"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
say "deps PHASE=$PHASE"; case "$PHASE" in cache|train|all|fold|foldspk|foldlid|foldfix|foldenc|finalenc|final|vc|pseudo|pseudoh|lidamith|tokuji|soupuji|ujiguru) nvidia-smi -L || fail deps-gpu;; *) say "fase CPU: lewati cek GPU";; esac   # 3 Sep 18:02: hanya fase GPU yang butuh nvidia-smi
# system tools are checked, not installed
lit_need python3 ffmpeg unzip gcc g++ make; lit_need_pyh
# --- venv di volume (skip-done bila impor lengkap) ---
if ! $PY -c "import torch, transformers, safetensors, sentencepiece, soundfile, pyarrow, jiwer" 2>/dev/null; then
  say "venv $LIT_DATA/venv (torch 2.8.0 cu128, transformers 4.57.6)"; rm -rf "${LIT_DATA:?}"/venv; lit_venv $LIT_DATA/venv || fail venv
  $PY -m pip install -q --upgrade pip || fail pip-up
  $PY -m pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch
  $PY -m pip install -q "transformers==4.57.6" safetensors sentencepiece soundfile pyarrow numpy jiwer pandas typer || fail pip-deps
  $PY -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" || fail venv-cek
else say "venv sudah ada (skip-done)"; fi
$PY -c "import pandas, typer" 2>/dev/null || { say "tambah pandas typer (score_official.py)"; $PY -m pip install -q pandas typer || fail pip-pandas; }
# 1 Okt ±20:40 (user: "pakai checkpoin agar bisa diteruskan dimanapun"): RESUME_S3=s3://…/modal_evakuasi/<RUNID> (penjaga infra/modal_evakuasi.py, tiap 10 mnt)
#   → tarik out_foldenc_*/out_finalenc*/ujiguru_* (d1_resume.pt + d1_resume.runid + SELESAI/hyp) ke $LIT_DATA SEBELUM latih; logika resume yang ada
#   (RUNID sama + SIDIK argumen sama) melanjutkannya di mesin MANA PUN (Verda/Modal). WAJIB luncur dgn RUNID yang SAMA dgn job asal.
if [ -n "${RESUME_S3:-}" ]; then say "RESUME_S3: tarik checkpoint dari $RESUME_S3"; lit_s3 sync "$RESUME_S3/" $LIT_DATA/ $REG --only-show-errors --exclude '*.tmp' || fail resume-s3
  for f in $LIT_DATA/out_foldenc_*/d1_resume.runid $LIT_DATA/out_finalenc*/d1_resume.runid; do [ -f "$f" ] || continue; say "  checkpoint $(dirname $f): runid=$(cat $f) ukuran=$(stat -c %s $(dirname $f)/d1_resume.pt 2>/dev/null) (RUNID job=$RUNID)"; done
  for f in $LIT_DATA/out_foldenc_*/SELESAI; do [ -f "$f" ] && say "  fold selesai $(dirname $f): $(cat $f)"; done; fi
# --- bahan (skip-done) ---
[ -f $LIT_DATA/omni7b/omni_config.json ] && [ "$(ls $LIT_DATA/omni7b/model-*.safetensors 2>/dev/null | wc -l)" = 4 ] || { say "unduh hf_omni7b (15,6 GB)"; for t in 1 2 3 4 5 6; do lit_s3 sync $S3N/hf_omni7b/ $LIT_DATA/omni7b/ $REG --only-show-errors --exclude '*' --include 'model-*.safetensors' --include 'omni_config.json' && break; say "sync omni7b gagal ($t) — jeda $((t*40)) dtk (B2 SlowDown)"; sleep $((t*40)); done; [ "$(ls $LIT_DATA/omni7b/model-*.safetensors 2>/dev/null | wc -l)" = 4 ] || fail s3-omni; }
[ "$(ls $LIT_DATA/omni7b/model-*.safetensors | wc -l)" = 4 ] || fail omni-shard; cp $JOB/omniASR_tokenizer_written_v2.model $LIT_DATA/omni7b/
if ! [ "$(ls $LIT_DATA/dev16k/*.wav 2>/dev/null | wc -l)" = 337 ]; then say "unduh dev16k"; lit_s3 cp $S3N/dev16k.tgz $LIT_DATA/dev16k.tgz $REG --only-show-errors || fail s3-dev; rm -rf "${LIT_DATA:?}"/dev16k "${LIT_DATA:?}"/dev16k_tmp; mkdir -p $LIT_DATA/dev16k $LIT_DATA/dev16k_tmp; tar xzf $LIT_DATA/dev16k.tgz -C $LIT_DATA/dev16k_tmp || fail dev-tar; find $LIT_DATA/dev16k_tmp -maxdepth 3 -name '*.wav' -exec mv {} $LIT_DATA/dev16k/ \; ; find $LIT_DATA/dev16k_tmp -maxdepth 3 -name dev_metadata.tsv -exec mv {} $LIT_DATA/dev_metadata.tsv \; ; rm -rf "${LIT_DATA:?}"/dev16k_tmp; fi   # release: dev_metadata.tsv now taken from dev16k.tgz (README Inputs)
[ "$(ls $LIT_DATA/dev16k/*.wav | wc -l)" = 337 ] || fail dev-count; [ ! -f $JOB/dev_metadata.tsv ] || cp $JOB/dev_metadata.tsv $LIT_DATA/dev_metadata.tsv; [ -f $LIT_DATA/dev_metadata.tsv ] || fail dev-meta   # release: a copy in the job folder is optional (was required)
DS=$LIT_DATA/ds/ds_campur
# 9 Sep KONVENSI V2: DS_V2=1 → parquet ds_campur_v2 (Turns dibuang, "..." dipertahankan) dari B2 prep_nhi_v2 (dibuat PHASE=prep2)
if [ "${DS_V2:-0}" = 1 ] && [ "$PHASE" != prep2 ]; then DS=$LIT_DATA/ds/ds_campur_v2; [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ] || { say "unduh ds_campur_v2 dari B2"; lit_s3 sync $S3L/prep_nhi_v2/ds_campur_v2/ $DS/ $REG --only-show-errors || fail s3-dsv2; }; [ "$(find $DS -name '*.parquet' | wc -l)" -ge 3 ] || fail dsv2-kosong; say "DS_V2 aktif: $DS ($(find $DS -name '*.parquet' | wc -l) parquet)"; fi
# 5 Sep: PULIHKAN artefak volume dari B2 volume_arsip bila hilang (volume nah-ft dihapus 4 Sep malam; arsip 84 objek terverifikasi)
pulih(){ local d=$1 f=$2 sz=${3:-}; if [ -f "$LIT_DATA/$d/$f" ] && { [ -z "$sz" ] || [ "$(stat -c %s $LIT_DATA/$d/$f)" = "$sz" ]; }; then return 0; fi   # 9 Sep: ukuran salah = pulihkan ULANG (bukan FAIL); insiden gprep 104630g: berkas jadi tak sah saat boot kedua
  say "pulihkan $LIT_DATA/$d dari B2 volume_arsip (ada=$([ -f $LIT_DATA/$d/$f ] && stat -c %s $LIT_DATA/$d/$f || echo tidak) harap=${sz:-apa saja})"; rm -f "$LIT_DATA/$d/$f"; lit_s3 sync $S3N/volume_arsip/$d/ $LIT_DATA/$d/ $REG --only-show-errors || fail pulih-$d
  [ -f "$LIT_DATA/$d/$f" ] || fail pulih-$d-kosong; [ -z "$sz" ] || [ "$(stat -c %s $LIT_DATA/$d/$f)" = "$sz" ] || fail pulih-$d-ukuran; }
# restore only what the phase reads: out_ft_azz for the decoder-init consumers; out_lid and out_finalenc for pack only
case "$PHASE" in fold|foldspk|foldlid|foldfix|foldenc|finalenc|final|pack) [ -n "${INIT_DEC:-}" ] || pulih out_ft_azz decoder_best.safetensors 2640532336;; esac   # INIT_DEC set (a file or "base"): the decoder init is not read
case "$PHASE" in pack) pulih out_lid lid.safetensors; pulih out_finalenc decoder_final.safetensors 2640532336
  [ -f $LIT_DATA/out_finalenc/lora.json ] || fail pulih-lora-json; say "artefak volume: $(ls $LIT_DATA/out_ft_azz $LIT_DATA/out_lid $LIT_DATA/out_finalenc | tr '\n' ' ')";; esac
# 21 Sep v19: PULL_N1_S3=<dir B2> → tarik anggota non-SELARAS (mis. model v13–v16 = v2/k_ft_omni/20260905T060038/finalenc) ke $LIT_DATA/out_finalenc_n1 (verifikasi ukuran)
# 24 Sep v20: ENS_S3="s1=<dir B2 finalenc>,s2=<dir>" → tarik anggota ke $LIT_DATA/out_finalenc_<nama> (volume baru tak punya benih v18); ukuran diverifikasi
if [ -n "${ENS_S3:-}" ] && [ "$PHASE" = pack ]; then for pr in ${ENS_S3//,/ }; do nm=${pr%%=*}; sd=${pr#*=}; dd=$LIT_DATA/out_finalenc_$nm; say "tarik anggota $nm dari $sd"; mkdir -p $dd
  lit_s3 sync "$sd/" $dd/ $REG --only-show-errors --exclude 'lora_best.safetensors' --exclude 'lora_last.safetensors' --exclude 'decoder_best.safetensors' --exclude 'decoder_last.safetensors' || fail ens-s3-$nm
  [ "$(stat -c %s $dd/decoder_final.safetensors)" = 2640532336 ] || fail ens-ukuran-dec-$nm; [ "$(stat -c %s $dd/lora.safetensors)" = 604155048 ] || fail ens-ukuran-lora-$nm; [ -f $dd/lora.json ] || fail ens-lora-json-$nm; done; fi
if [ -n "${PULL_N1_S3:-}" ] && [ "$PHASE" = pack ]; then say "tarik anggota N1 dari $PULL_N1_S3"; mkdir -p $LIT_DATA/out_finalenc_n1; lit_s3 sync "$PULL_N1_S3/" $LIT_DATA/out_finalenc_n1/ $REG --only-show-errors --exclude 'lora_best.safetensors' --exclude 'lora_last.safetensors' --exclude 'decoder_best.safetensors' --exclude 'decoder_last.safetensors' || fail n1-s3; [ "$(stat -c %s $LIT_DATA/out_finalenc_n1/decoder_final.safetensors)" = 2640532336 ] || fail n1-ukuran-dec; [ "$(stat -c %s $LIT_DATA/out_finalenc_n1/lora.safetensors)" = 604155048 ] || fail n1-ukuran-lora; [ -f $LIT_DATA/out_finalenc_n1/lora.json ] || fail n1-lora-json; fi
# 14 Sep: FINALENC_S3=<dir B2> (fase apa pun) → pakai finalenc versi tertentu (mis. model v13 = v2/k_ft_omni/20260905T060038/finalenc) menimpa $LIT_DATA/out_finalenc hasil pulih (yang = arsip 4 Sep, BUKAN v13)
if [ -n "${FINALENC_S3:-}" ] && [ "$PHASE" != prep ]; then say "tarik finalenc dari $FINALENC_S3"; rm -rf "${LIT_DATA:?}"/out_finalenc; mkdir -p $LIT_DATA/out_finalenc; lit_s3 sync "$FINALENC_S3/" $LIT_DATA/out_finalenc/ $REG --only-show-errors --exclude 'lora_best.safetensors' --exclude 'lora_last.safetensors' || fail finalenc-s3; [ "$(stat -c %s $LIT_DATA/out_finalenc/decoder_final.safetensors)" = 2640532336 ] || fail finalenc-s3-ukuran; [ "$(stat -c %s $LIT_DATA/out_finalenc/lora.safetensors)" = 604155048 ] || fail finalenc-s3-lora; fi
# 14 Sep: VC_DS=1 → dataset konversi suara $LIT_DATA/ds/ds_vc (dibuat PHASE=vc; B2 prep_vc/ds_vc)
if [ "${VC_DS:-0}" = 1 ] && [ "$PHASE" != vc ]; then [ "$(find $LIT_DATA/ds/ds_vc -name '*.parquet' 2>/dev/null | wc -l)" -ge 1 ] || { say "unduh ds_vc dari B2"; lit_s3 sync $S3L/prep_vc/ds_vc/ $LIT_DATA/ds/ds_vc/ $REG --only-show-errors || fail s3-dsvc; }; [ "$(find $LIT_DATA/ds/ds_vc -name '*.parquet' | wc -l)" -ge 1 ] || fail dsvc-kosong; fi
case "$PHASE" in prep|prep2|vc|cache|all|foldenc|finalenc|lidamith) BUTUH_PQ=1;; *) BUTUH_PQ=0;; esac   # 3 Sep 18:10: parquet hanya utk cache fitur; fase lain jangan unduh ulang 10,8 GB (SAPU_VOLUME menghapusnya)
if [ "$BUTUH_PQ" = 1 ] && ! [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ]; then say "unduh paket_latih J3 (10,8 GB, 3 bagian)"; for p in 0 1 2; do lit_s3 cp $S3L/prep_nhi/paket_latih.tar.part$p $LIT_DATA/paket_latih.tar.part$p $REG --only-show-errors || fail s3-paket$p; done; cat $LIT_DATA/paket_latih.tar.part0 $LIT_DATA/paket_latih.tar.part1 $LIT_DATA/paket_latih.tar.part2 > $LIT_DATA/paket_latih.tar && rm -f $LIT_DATA/paket_latih.tar.part?; tar xf $LIT_DATA/paket_latih.tar -C $LIT_DATA/ds || fail paket-tar; rm -f $LIT_DATA/paket_latih.tar; fi
[ "$BUTUH_PQ" = 1 ] && { say "parquet: $(find $DS -name '*.parquet' | wc -l) berkas; $(du -sh $DS | cut -f1)"; find $DS -name '*.parquet' | head -4; }
# 5 Sep: replay korpus CC0 CV26 (ncx/nlv) — parquet dibuat di VPS (prep_cv26.py) → B2 lomba/prep_cv26/ds_cv26/version=0/corpus=cv26_*/...; disinkron ke $DS bila REPLAY_CORPUS menyebut cv26
for part in $(echo "${REPLAY_CORPUS:-}" | tr ',' ' '); do c=${part%%:*}; case "$c" in slr92|tetelancingo|"") continue;; cv26_*) SRC=$S3L/prep_cv26/ds_cv26;; tts_*) SRC=$S3L/prep_tts/ds_tts;; slr92_ps) SRC=$S3L/prep_ps/ds_ps;; omni_nhq|omni_nhn|omni_nhg) SRC=$S3L/prep_omni/ds_omni;; cv27_*) SRC=$S3L/prep_cv27/ds_cv27;; syn_azz|syn_nhi|syn2_azz|syn2_nhi|syn2t_azz|syn2t_nhi|syn3_azz|syn3_nhi|syn3_spa|syn2v_azz|syn2v_nhi|syn4_azz|syn4_nhw|syn4_nhi) SRC=$S3L/prep_syn/ds_syn;; zaca|zaca2|hidalgo|hidalgo2|hidalgo_tanpa) SRC=$S3L/prep_amith/ds_amith;; hidalgo_ps|hidalgo_psk) SRC=$S3L/prep_ps_hid/ds_ps;; *) fail replay-korpus-tak-dikenal-$c;; esac   # 9 Sep: korpus eksternal (CV26, TTS) disinkron dari B2 bila belum ada
  [ "$(find $DS/version=0/corpus=$c -name '*.parquet' 2>/dev/null | wc -l)" -ge 1 ] || { say "unduh parquet $c dari $SRC"; lit_s3 sync $SRC/version=0/corpus=$c/ $DS/version=0/corpus=$c/ $REG --only-show-errors || fail s3-$c; }; [ "$(find $DS/version=0/corpus=$c -name '*.parquet' | wc -l)" -ge 1 ] || fail parquet-$c-kosong; done
# 28 Sep (uji penutur-baru EKSTERNAL, audit Fable): SLR_KECUALI_S3=<s3 txt kunci> → (a) saring baris slr92 yg kuncinya (huruf kecil, tanpa tanda baca) ada di daftar
#   dari SEMUA parquet slr92 di $DS (v1 34 chunk / v2), tulis ulang di tempat (tmp+mv), marker $DS/.kecuali_<sha12> (idempoten/resume); (b) hapus corpus=tetelancingo/split=dev
#   (= WSP dev-268, set uji eksternal — sampler replay membaca semua split). Tanpa fallback senyap: dibuang harus >0.
if [ "$BUTUH_PQ" = 1 ] && [ -n "${SLR_KECUALI_S3:-}" ]; then
  KF=$LIT_DATA/slr_kecuali.txt; lit_s3 cp "$SLR_KECUALI_S3" $KF $REG --only-show-errors || fail kecuali-unduh; KS=$(sha256sum $KF | cut -c1-12)
  [ -d $DS/version=0/corpus=tetelancingo/split=dev ] && { say "hapus corpus=tetelancingo/split=dev dari DS (set uji eksternal)"; rm -rf "${DS:?}"/version=0/corpus=tetelancingo/split=dev; }
  if [ ! -f $DS/.kecuali_$KS ]; then say "saring parquet slr92 dgn $(grep -c . $KF) kunci kecuali"
    $PY - "$DS" "$KF" <<'PY' 2>&1 | tee $LIT_DATA/tmp/kecuali_$RUNID.txt || fail kecuali-saring
import sys, os, re, glob, unicodedata, pyarrow as pa, pyarrow.parquet as pq
DS, KF = sys.argv[1], sys.argv[2]; kec = set(l.rstrip('\n') for l in open(KF, encoding='utf-8') if l.strip())
def kunci(x): x = unicodedata.normalize('NFC', x).lower(); x = re.sub(r"[^\w\s]", ' ', x); return ' '.join(x.split())
tot = buang = 0; fs_ = sorted(glob.glob(f'{DS}/version=0/corpus=slr92/**/*.parquet', recursive=True)); assert fs_, 'GAGAL-NYARING: parquet slr92 tidak ada'
for f in fs_:
    pf = pq.ParquetFile(f); tmp = f + '.tmp'; w = None
    for i in range(pf.metadata.num_row_groups):
        tb = pf.read_row_group(i); mask = pa.array([kunci(t) not in kec for t in tb.column('text').to_pylist()], pa.bool_())
        keep = tb.filter(mask); tot += tb.num_rows; buang += tb.num_rows - keep.num_rows
        if w is None: w = pq.ParquetWriter(tmp, tb.schema)
        w.write_table(keep)
    w.close(); os.replace(tmp, f); print(f'DENYUT kecuali {os.path.basename(f)} total={tot} dibuang={buang}', flush=True)
print(f'KECUALI-SELESAI total={tot} dibuang={buang} sisa={tot - buang}')
PY
    grep -qE 'KECUALI-SELESAI total=[0-9]+ dibuang=[1-9]' $LIT_DATA/tmp/kecuali_$RUNID.txt || fail kecuali-nol; touch $DS/.kecuali_$KS; fi
  say "parquet slr92 tersaring: $(grep -oE 'KECUALI-SELESAI.*' $LIT_DATA/tmp/kecuali_$RUNID.txt 2>/dev/null || echo "marker .kecuali_$KS ada")"
fi
if [ "$PHASE" = prep ]; then selesai "PREP n=0 venv+omni7b+dev16k+parquet siap"; fi
# --- PREP2 (CPU): perbaiki parquet SLR92 → ds_campur_v2 (perbaiki_parquet.py + peta_v2.tsv) → B2 prep_nhi_v2 ---
if [ "$PHASE" = prep2 ]; then
  cd $JOB; [ -f peta_v2.tsv ] || fail prep2-peta; rm -rf "${LIT_DATA:?}"/ds/ds_campur_v2
  $PY perbaiki_parquet.py $DS $LIT_DATA/ds/ds_campur_v2 peta_v2.tsv 2>&1 | tee $OUT/prep2_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "prep2 rc=$rc"
  N2=$(grep -oE 'PARQUET-V2-SELESAI n=[0-9]+' $OUT/prep2_stdout.txt | grep -oE '[0-9]+$'); [ -n "$N2" ] && [ "$N2" -ge 100000 ] || fail prep2-count
  lit_s3 sync $LIT_DATA/ds/ds_campur_v2/ $S3L/prep_nhi_v2/ds_campur_v2/ $REG --only-show-errors || fail s3-prep2
  selesai "PREP2 n=$N2 $(grep PARQUET-V2-SELESAI $OUT/prep2_stdout.txt | cut -c1-120)"
fi
# --- PSEUDO (GPU): 14 Sep — pelabelan-semu SLR92 dgn model final (FINALENC_S3 wajib = v13) → $LIT_DATA/ds/ds_ps + salin ke $DS corpus=slr92_ps + B2 prep_ps ---
# 1 Okt (sesi jv): PHASE=soupuji — SOUP BOBOT benar (delta LoRA digabung dirata-rata + decoder dirata-rata) vs anggota tunggal, klip fold-uji (soup_uji.py).
#   SOUP_S3="aa=<s3 run dir>,aab=<…>" (berisi foldenc_1/2) · SOUP_SPEK="aa+aab[,…]". Keluaran $OUT/soupuji/<nama>/<K>/hyp_ep1.tsv.
if [ "$PHASE" = soupuji ]; then
  cd $JOB; mkdir -p $OUT/soupuji; [ -n "${SOUP_S3:-}" ] && [ -n "${SOUP_SPEK:-}" ] || fail soupuji-tanpa-env; NM=""
  IFS=',' read -ra SS <<< "$SOUP_S3"; for x in "${SS[@]}"; do n=${x%%=*}; d=${x#*=}; NM="$NM,$n"
    for K in 1 2; do lit_s3 sync $d/foldenc_$K/ $LIT_DATA/soup/$n/foldenc_$K/ $REG --only-show-errors --exclude '*_last*' || fail s3-soup-$n-$K
      [ "$(stat -c %s $LIT_DATA/soup/$n/foldenc_$K/decoder_best.safetensors)" = 2640532336 ] && [ -f $LIT_DATA/soup/$n/foldenc_$K/lora.json ] && [ -f $LIT_DATA/soup/$n/foldenc_$K/lora_best.safetensors ] || fail soup-tak-utuh-$n-$K; done; done
  $PY soup_uji.py --omni $LIT_DATA/omni7b --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --daftar $JOB/daftar_fold_speaker.json --akar $LIT_DATA/soup --anggota ${NM#,} --soup $SOUP_SPEK --out $OUT/soupuji 2>&1 | tee $OUT/soupuji/stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "soupuji rc=$rc"
  grep -q SOUPUJI-SELESAI $OUT/soupuji/stdout.txt || fail soupuji-tanpa-selesai
  selesai "SOUPUJI $(grep SOUPUJI-SELESAI $OUT/soupuji/stdout.txt | cut -c1-600)"
fi
# 1 Okt (sesi jv): PHASE=tokuji — BIAYA TOKEN DIALEK SALAH (uji T RENCANA-V26): model fold FOLD_S3 (foldenc_1/2) dekode klip fold-ujinya dgn 3 token (tok_uji.py).
if [ "$PHASE" = tokuji ]; then
  cd $JOB; mkdir -p $OUT/tokuji; [ -n "${FOLD_S3:-}" ] || fail tokuji-tanpa-fold-s3
  for K in 1 2; do lit_s3 sync $FOLD_S3/foldenc_$K/ $LIT_DATA/tok/foldenc_$K/ $REG --only-show-errors --exclude '*_last*' || fail s3-tok-fold-$K; [ "$(stat -c %s $LIT_DATA/tok/foldenc_$K/decoder_best.safetensors)" = 2640532336 ] && [ "$(stat -c %s $LIT_DATA/tok/foldenc_$K/lora_best.safetensors)" = 604155048 ] || fail tok-fold-tak-utuh-$K; done
  $PY tok_uji.py --omni $LIT_DATA/omni7b --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --fold-root $LIT_DATA/tok --daftar $JOB/daftar_fold_speaker.json --out $OUT/tokuji 2>&1 | tee $OUT/tokuji/stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "tokuji rc=$rc"
  grep -q TOKUJI-SELESAI $OUT/tokuji/stdout.txt || fail tokuji-tanpa-selesai
  selesai "TOKUJI $(grep TOKUJI-SELESAI $OUT/tokuji/stdout.txt | cut -c1-500)"
fi
# 1 Okt (sesi jv, "cek lebih teliti"): PHASE=lidamith — uji LID paket (lid lama B2 volume_arsip/out_lid) pada Hidalgo/Zacatlán + latih ulang LID dgn data Amith
#   (lid_amith.py; fitur = runtime src_v17). Parquet Amith lewat REPLAY_CORPUS=zaca:1,hidalgo:1; ds_campur (slr92+tetelancingo) lewat BUTUH_PQ. Keluaran $OUTS3/out/lidamith/lid/.
if [ "$PHASE" = lidamith ]; then
  cd $JOB; mkdir -p $OUT/lidamith $LIT_DATA/lid_lama
  for f in lid.safetensors lid.json; do lit_s3 cp $S3N/volume_arsip/out_lid/$f $LIT_DATA/lid_lama/$f $REG --only-show-errors || fail s3-lid-lama-$f; done
  [ "$(stat -c %s $LIT_DATA/lid_lama/lid.safetensors)" = 82196 ] || fail lid-lama-ukuran
  $PY lid_amith.py --omni $LIT_DATA/omni7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --lid-lama $LIT_DATA/lid_lama --out $OUT/lidamith/lid --outk $OUT/lidamith 2>&1 | tee $OUT/lidamith/stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "lidamith rc=$rc"
  grep -q LIDAMITH-SELESAI $OUT/lidamith/stdout.txt || fail lidamith-tanpa-selesai
  selesai "LIDAMITH $(grep LIDAMITH-SELESAI $OUT/lidamith/stdout.txt | cut -c1-600)"
fi
# 1 Okt (sesi jv, user "maksimalkan dataset dari amit"): PHASE=pseudoh — label semu Hidalgo nhw dgn FINALENC_S3 (guru = final K1). PS_SUMBER=hidalgo (UJI GURU vs emas)
#   | hidalgo_tanpa (segmen VAD) · PS_BAGIAN=i/n (bagi antar-GPU) · parquet sumber diunduh lewat REPLAY_CORPUS=<sumber>:1 · keluaran B2 prep_ps_hid/ds_ps (hanya mode tanpa).
if [ "$PHASE" = pseudoh ]; then
  cd $JOB; mkdir -p $OUT/pseudoh; [ -n "${FINALENC_S3:-}" ] || fail pseudoh-tanpa-finalenc-s3; [ -f $LIT_DATA/out_finalenc/decoder_final.safetensors ] || fail pseudoh-dec; [ -f $LIT_DATA/out_finalenc/lora.safetensors ] || fail pseudoh-lora
  SUMBER=${PS_SUMBER:-hidalgo_tanpa}; [ "$(find $DS/version=0/corpus=$SUMBER -name '*.parquet' 2>/dev/null | wc -l)" -ge 1 ] || fail pseudoh-parquet-$SUMBER
  rm -rf "${LIT_DATA:?}"/ds/ds_psh; $PY pseudo_label_hidalgo.py --omni $LIT_DATA/omni7b --ds $DS --lora $LIT_DATA/out_finalenc/lora.safetensors --dec $LIT_DATA/out_finalenc/decoder_final.safetensors --sumber $SUMBER --bagian ${PS_BAGIAN:-0/1} --n ${PS_N:-0} --out $LIT_DATA/ds/ds_psh --outk $OUT/pseudoh 2>&1 | tee $OUT/pseudoh/stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "pseudoh rc=$rc"
  NP=$(grep -oE 'PSEUDO-SELESAI n=[0-9]+' $OUT/pseudoh/stdout.txt | grep -oE '[0-9]+$'); [ -n "$NP" ] && [ "$NP" -ge 50 ] || fail pseudoh-count
  if [ "$SUMBER" = hidalgo_tanpa ]; then lit_s3 sync $LIT_DATA/ds/ds_psh/ $S3L/prep_ps_hid/ds_ps/ $REG --only-show-errors || fail s3-pseudoh; fi
  selesai "PSEUDOH n=$NP $(grep PSEUDO-SELESAI $OUT/pseudoh/stdout.txt | cut -c1-400)"
fi
# 1 Okt ±20:00 (audit penuh korpus Amith): PHASE=ujiguru — uji guru PER KLIP korpus Amith (UJI_KORPUS=hidalgo2,zaca2; guru FINALENC_S3 = final K1) →
#   cari rekaman yang klipnya meleset SEBELUM korpus dipakai latih. CHECKPOINT per potongan di $LIT_DATA/ujiguru_<RUNID> (di luar $OUT yang disapu saat mulai) → resume ≤1 potongan.
if [ "$PHASE" = ujiguru ]; then
  cd $JOB; mkdir -p $OUT/ujiguru; [ -n "${FINALENC_S3:-}" ] || fail ujiguru-tanpa-finalenc-s3; [ -f $LIT_DATA/out_finalenc/decoder_final.safetensors ] || fail ujiguru-dec; [ -f $LIT_DATA/out_finalenc/lora.safetensors ] || fail ujiguru-lora
  NU=0; for kl in $(echo "${UJI_KORPUS:-hidalgo2,zaca2}" | tr ',' ' '); do K=${kl%%:*}; L=${kl#*:}; [ "$L" = "$kl" ] && { case "$K" in hidalgo*) L=nhw;; *) L=nhi;; esac; }
    [ "$(find $DS/version=0/corpus=$K -name '*.parquet' 2>/dev/null | wc -l)" -ge 1 ] || fail ujiguru-parquet-$K
    $PY uji_guru_amith.py --omni $LIT_DATA/omni7b --ds $DS --lora $LIT_DATA/out_finalenc/lora.safetensors --dec $LIT_DATA/out_finalenc/decoder_final.safetensors --korpus $K --lang $L --outk $OUT/ujiguru --ckpt $LIT_DATA/ujiguru_${RUNID}/$K 2>&1 | tee -a $OUT/ujiguru/stdout_$K.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "ujiguru-$K rc=$rc"
    n=$(grep -oE 'UJIGURU-SELESAI n=[0-9]+' $OUT/ujiguru/stdout_$K.txt | tail -1 | grep -oE '[0-9]+$'); [ -n "$n" ] && [ "$n" -ge 50 ] || fail ujiguru-count-$K; NU=$((NU+n)); done
  selesai "UJIGURU n=$NU $(cat $OUT/ujiguru/ringkasan_*.json | tr -d '\n ' | cut -c1-400)"
fi
if [ "$PHASE" = pseudo ]; then
  cd $JOB; mkdir -p $OUT/pseudo; [ -n "${FINALENC_S3:-}" ] || fail pseudo-tanpa-finalenc-s3; [ -f $LIT_DATA/out_finalenc/decoder_final.safetensors ] || fail pseudo-dec; [ -f $LIT_DATA/out_finalenc/lora.safetensors ] || fail pseudo-lora; [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ] || fail pseudo-parquet
  rm -rf "${LIT_DATA:?}"/ds/ds_ps; $PY pseudo_label.py --omni $LIT_DATA/omni7b --ds $DS --lora $LIT_DATA/out_finalenc/lora.safetensors --dec $LIT_DATA/out_finalenc/decoder_final.safetensors --n ${PS_N:-3000} --out $LIT_DATA/ds/ds_ps --outk $OUT/pseudo 2>&1 | tee $OUT/pseudo/stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "pseudo rc=$rc"
  NP=$(grep -oE 'PSEUDO-SELESAI n=[0-9]+' $OUT/pseudo/stdout.txt | grep -oE '[0-9]+$'); [ -n "$NP" ] && [ "$NP" -ge 1000 ] || fail pseudo-count
  rm -rf "${DS:?}"/version=0/corpus=slr92_ps; cp -r $LIT_DATA/ds/ds_ps/version=0/corpus=slr92_ps $DS/version=0/ || fail pseudo-cp; [ "$(find $DS/version=0/corpus=slr92_ps -name '*.parquet' | wc -l)" -ge 1 ] || fail pseudo-cp-kosong
  lit_s3 sync $LIT_DATA/ds/ds_ps/ $S3L/prep_ps/ds_ps/ $REG --only-show-errors || fail s3-pseudo
  selesai "PSEUDO n=$NP $(grep PSEUDO-SELESAI $OUT/pseudo/stdout.txt | cut -c1-150)"
fi
# --- VC (GPU): 14 Sep — konversi suara klip dev → K suara rujukan SLR92 (kNN-VC; bahan dari B2 nah/vc krn GitHub diblok) → $LIT_DATA/ds/ds_vc + B2 prep_vc ---
if [ "$PHASE" = vc ]; then
  cd $JOB; mkdir -p $OUT/vc $LIT_DATA/vc; $PY -c "import torchaudio" 2>/dev/null || { say "pasang torchaudio 2.8.0 cu128"; $PY -m pip install -q torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || fail pip-torchaudio; }; $PY -c "import librosa, fastprogress" 2>/dev/null || { $PY -m pip install -q librosa fastprogress || fail pip-vc-deps; }
  for f in WavLM-Large.pt prematch_g_02500000.pt knn-vc-kode.tgz; do [ -f $LIT_DATA/vc/$f ] || { lit_s3 cp $S3N/vc/$f $LIT_DATA/vc/$f $REG --only-show-errors || fail s3-vc-$f; }; done
  [ "$(stat -c %s $LIT_DATA/vc/WavLM-Large.pt)" = 1261965425 ] || fail vc-wavlm-ukuran; [ -d $LIT_DATA/vc/knn-vc ] || tar xzf $LIT_DATA/vc/knn-vc-kode.tgz -C $LIT_DATA/vc || fail vc-untar
  [ "$(ls $LIT_DATA/dev16k/*.wav | wc -l)" = 337 ] || fail vc-dev16k; [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ] || fail vc-parquet; rm -rf "${LIT_DATA:?}"/ds/ds_vc
  $PY vc_augment.py --vc-dir $LIT_DATA/vc/knn-vc --wavlm $LIT_DATA/vc/WavLM-Large.pt --hifigan $LIT_DATA/vc/prematch_g_02500000.pt --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --ds $DS --out $LIT_DATA/ds/ds_vc --outk $OUT/vc --k ${VC_K:-6} --ref-sets ${VC_REF:-12} --dialek ${VC_DIALEK:-azz,nhw,nhi} 2>&1 | tee $OUT/vc/stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "vc rc=$rc"
  NV=$(grep -oE 'VC-SELESAI n=[0-9]+' $OUT/vc/stdout.txt | grep -oE '[0-9]+$'); [ -n "$NV" ] && [ "$NV" -ge 500 ] || fail vc-count; [ "$(find $LIT_DATA/ds/ds_vc -name '*.parquet' | wc -l)" -ge 1 ] || fail vc-parquet-kosong
  lit_s3 sync $LIT_DATA/ds/ds_vc/ $S3L/prep_vc/ds_vc/ $REG --only-show-errors || fail s3-vc-sync; lit_s3 sync $OUT/vc/sampel/ $S3N/vc/sampel/ $REG --only-show-errors
  selesai "VC n=$NV $(grep VC-SELESAI $OUT/vc/stdout.txt | cut -c1-150)"
fi
# --- CACHE fitur encoder (GPU) ---
if [ "$PHASE" = cache ] || [ "$PHASE" = all ]; then
  say "CACHE fitur encoder beku (skip-done per shard, resume) MAKS_JAM=${MAKS_JAM:-60}"; cd $JOB
  if [ "${RESET_TRAIN:-0}" = 1 ] && [ -f $LIT_DATA/fitur/index.tsv ]; then say "RESET_TRAIN: buang shard train_* lama"; rm -f $LIT_DATA/fitur/train_*.safetensors $LIT_DATA/fitur/train_*.tmp; grep -v $'\ttrain\t' $LIT_DATA/fitur/index.tsv > $LIT_DATA/fitur/index.tsv.baru; mv $LIT_DATA/fitur/index.tsv.baru $LIT_DATA/fitur/index.tsv; fi
  $PY cache_fitur.py --omni $LIT_DATA/omni7b --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --out $LIT_DATA/fitur --outk $OUT --maks-jam ${MAKS_JAM:-60} ${SEMUA_TET:+--semua-tet} --elipsis ${ELIPSIS:-0} --kapital ${KAPITAL:-0} --selaras ${SELARAS:-0} --replay-acak ${REPLAY_ACAK:-0} 2>&1 | tee -a $OUT/cache_stdout.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "cache rc=$rc"
  NK=$(grep -oE 'CACHE-SELESAI klip=[0-9]+' $OUT/cache_stdout.txt | tail -1 | grep -oE '[0-9]+$'); [ -n "$NK" ] && [ "$NK" -ge 1000 ] || fail cache-count
  if [ "$PHASE" = cache ]; then selesai "CACHE n=$NK"; fi
fi
# --- TRAIN decoder (GPU) ---
if [ "$PHASE" = train ] || [ "$PHASE" = all ]; then
  # 3 Sep 12:00: routing per dialek — decoder azz dilatih HANYA slr92 (saring 7–22 huruf/dtk: buang tier Turns = nama penutur), pilih epoch by azz;
  #   decoder nhi dilatih tetelancingo (WSP), pilih by nhi. nhw tetap decoder dasar. ep0 dipakai ulang dari $LIT_DATA/out_ft/metrics.json (run-3, LULUS 39,50).
  cd $JOB; EP0=$LIT_DATA/out_ft/metrics.json
  latih(){ # $1 nama $2 corpus $3 pilih $4 epochs $5 lr
    say "TRAIN $1: corpus=$2 pilih=$3 EPOCHS=$4 LR=$5 MAXFR=${MAXFR:-12000} ACCUM=${ACCUM:-2} (resume state.pt)"; mkdir -p $OUT/$1
    $PY latih_decoder.py --omni $LIT_DATA/omni7b --fitur $LIT_DATA/fitur --dev-meta $LIT_DATA/dev_metadata.tsv --out $LIT_DATA/out_ft_$1 --outk $OUT/$1 --epochs $4 --lr $5 --maxfr ${MAXFR:-12000} --accum ${ACCUM:-2} --smoke-steps ${SMOKE_STEPS:-20} --gate-lo ${GATE_LO:-36.5} --gate-hi ${GATE_HI:-42.5} --corpus $2 --pilih $3 --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --ep0-json $EP0 2>&1 | tee -a $OUT/$1/train_stdout.txt; rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] || fail "train-$1 rc=$rc"
    grep -oE 'TRAIN-SELESAI n=337 wer_best=[0-9.]+' $OUT/$1/train_stdout.txt | tail -1 | grep -oE '[0-9.]+$' > $OUT/$1/wer.txt; }
  NA=${TRAIN_NAME:-azz}; latih $NA slr92 azz ${EPOCHS:-3} ${LR:-2e-5}; WA=$(cat $OUT/$NA/wer.txt); [ -n "$WA" ] || fail train-azz-wer   # 9 Sep: TRAIN_NAME=azz2 → $LIT_DATA/out_ft_azz2 (konvensi v2), SKIP_NHI=1 (nhi tak dipakai sejak v9)
  if [ "${SKIP_NHI:-0}" = 1 ]; then WN=skip; else latih nhi tetelancingo nhi ${EPOCHS_NHI:-5} ${LR_NHI:-1e-5}; WN=$(cat $OUT/nhi/wer.txt); [ -n "$WN" ] || fail train-nhi-wer; fi
  for d in $NA $([ "${SKIP_NHI:-0}" = 1 ] || echo nhi); do lit_s3 sync $LIT_DATA/out_ft_$d "$OUTS3/ft_$d" $REG --only-show-errors --exclude 'state.pt' || fail s3-ft-$d; done
  selesai "TRAIN n=337 wer_azz=$WA wer_nhi=$WN"
fi
# --- FOLD (GPU): dev-di-akhir bersih — utk tiap init (dec_azz, base) & fold 1..3: latih di dev luar fold (+replay), eval fold; WER gabungan 3 fold per dialek ---
if [ "$PHASE" = fold ]; then
  cd $JOB; EP0=$LIT_DATA/out_ft/metrics.json; mkdir -p $OUT/fold
  for INIT in $(echo "${FOLD_INITS:-azz,base}" | tr "," " "); do   # 3 Sep 13:20: nilai env TANPA spasi (spasi memecah baris `RUNID=.. ENV=.. bash job` di startup script → job tak jalan)
    IARG=""; [ "$INIT" = azz ] && { IARG="--init $LIT_DATA/out_ft_azz/decoder_best.safetensors"; [ -f $LIT_DATA/out_ft_azz/decoder_best.safetensors ] || fail fold-init-azz; }
    for K in 1 2 3; do
      say "FOLD init=$INIT fold=$K/3 EPOCHS=${EPOCHS_FOLD:-4} LR=${LR_FOLD:-1e-5}"; O=$LIT_DATA/out_fold_${INIT}_$K; rm -rf "${O:?}"; mkdir -p $OUT/fold/${INIT}_$K
      $PY latih_decoder.py --omni $LIT_DATA/omni7b --fitur $LIT_DATA/fitur --dev-meta $LIT_DATA/dev_metadata.tsv --out $O --outk $OUT/fold/${INIT}_$K --epochs ${EPOCHS_FOLD:-4} --lr ${LR_FOLD:-1e-5} --warmup 20 --maxfr ${MAXFR:-12000} --accum 1 --smoke-steps 0 --gate-lo 0 --gate-hi 1e9 --corpus slr92 --pilih SEMUA --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --dev-fold $K/3 --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} $IARG 2>&1 | tee -a $OUT/fold/${INIT}_$K/train_stdout.txt; rc=${PIPESTATUS[0]}
      [ "$rc" = 0 ] || fail "fold-$INIT-$K rc=$rc"
    done
  done
  $PY - <<'PY' 2>&1 | tee $OUT/fold/ringkasan.txt || fail fold-ringkas
import json, os, csv, collections, sys, jiwer; LD = os.environ['LIT_DATA']; sys.path.insert(0, os.environ['JOB']); from score_official import normalize_text
OUT = os.environ['OUT']; dev = {os.path.splitext(r['audio_filename'])[0]: r for r in csv.DictReader(open(LD + '/dev_metadata.tsv', encoding='utf-8'), delimiter='\t')}
def muat(p): return {l.split('\t')[0].replace('.mp3', ''): (l.rstrip('\n').split('\t', 1)[1] if '\t' in l else '') for l in open(p, encoding='utf-8')}
for init in os.environ.get('FOLD_INITS', 'azz,base').replace(',', ' ').split():
    hyp = {}; ep = []
    for K in (1, 2, 3):
        m = json.load(open(f'{LD}/out_fold_{init}_{K}/metrics.json')); e = m['best'][0]; ep.append((K, e, m['best'][2], m.get('ep0')))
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
  cd $JOB; mkdir -p $OUT/foldspk; [ -f $LIT_DATA/out_ft_azz/decoder_best.safetensors ] || fail foldspk-init
  for K in 1 2; do
    say "FOLDSPK fold=$K/2 by speaker init=azz EPOCHS=${EPOCHS_FOLD:-2} LR=${LR_FOLD:-1e-5}"; O=$LIT_DATA/out_foldspk_$K; rm -rf "${O:?}"; mkdir -p $OUT/foldspk/$K
    $PY latih_decoder.py --omni $LIT_DATA/omni7b --fitur $LIT_DATA/fitur --dev-meta $LIT_DATA/dev_metadata.tsv --out $O --outk $OUT/foldspk/$K --epochs ${EPOCHS_FOLD:-2} --lr ${LR_FOLD:-1e-5} --warmup 20 --maxfr ${MAXFR:-12000} --accum 1 --smoke-steps 0 --gate-lo 0 --gate-hi 1e9 --corpus slr92 --pilih SEMUA --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --dev-fold $K/2 --fold-by speaker --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} --init $LIT_DATA/out_ft_azz/decoder_best.safetensors 2>&1 | tee -a $OUT/foldspk/$K/train_stdout.txt; rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] || fail "foldspk-$K rc=$rc"
  done
  $PY - <<'PY' 2>&1 | tee $OUT/foldspk/ringkasan.txt || fail foldspk-ringkas
import json, os, csv, collections, sys, jiwer; LD = os.environ['LIT_DATA']; sys.path.insert(0, os.environ['JOB']); from score_official import normalize_text
OUT = os.environ['OUT']; dev = {os.path.splitext(r['audio_filename'])[0]: r for r in csv.DictReader(open(LD + '/dev_metadata.tsv', encoding='utf-8'), delimiter='\t')}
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
# --- LID (CPU cukup): pengenal dialek dari fitur ter-cache → $LIT_DATA/out_lid/lid.safetensors + lid.json (CV per convo/speaker, eksternal-saja) ---
if [ "$PHASE" = lid ]; then
  cd $JOB; mkdir -p $OUT/lid; [ -f $LIT_DATA/fitur/index.tsv ] || fail lid-fitur-hilang; [ "${RESET_LID:-0}" = 1 ] && { say "RESET_LID: latih ulang pengenal"; rm -rf "${LIT_DATA:?}"/out_lid; }
  $PY lid_dialek.py --fitur $LIT_DATA/fitur --dev-meta $LIT_DATA/dev_metadata.tsv --out $LIT_DATA/out_lid --outk $OUT/lid --n-slr ${N_SLR:-3000} --n-tet ${N_TET:-1500} 2>&1 | tee -a $OUT/lid/stdout.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "lid rc=$rc"; grep -q 'LID-SELESAI n=337' $OUT/lid/stdout.txt || fail lid-marker
  lit_s3 sync $LIT_DATA/out_lid "$OUTS3/lid" $REG --only-show-errors || fail s3-lid
  selesai "LID n=337 $(grep -oE 'LID-SELESAI n=337 .*' $OUT/lid/stdout.txt | tail -1 | cut -c1-300)"
fi
# --- FOLDLID (GPU): estimasi BERSIH ujung-ke-ujung v5 — per fold convo: LID dilatih tanpa fold → prediksi dialek fold; decoder fold (init azz, 1 epoch, dev luar fold) dievaluasi di fold
#     dgn lang-id & routing dari dialek TERPREDIKSI (nhi terprediksi → decoder dasar). Gabungan 3 fold = angka yang bisa dipercaya utk v5. ---
if [ "$PHASE" = foldlid ]; then
  cd $JOB; mkdir -p $OUT/foldlid; [ -f $LIT_DATA/out_ft_azz/decoder_best.safetensors ] || fail foldlid-init; [ -f $LIT_DATA/fitur/index.tsv ] || fail foldlid-fitur
  for K in 1 2 3; do
    say "FOLDLID fold=$K/3: LID tanpa fold → prediksi"; O=$LIT_DATA/out_foldlid_$K; rm -rf "${O:?}"; mkdir -p $O $OUT/foldlid/$K
    $PY lid_dialek.py --fitur $LIT_DATA/fitur --dev-meta $LIT_DATA/dev_metadata.tsv --out $O --outk $OUT/foldlid/$K --n-slr ${N_SLR:-3000} --n-tet ${N_TET:-1500} --pred-fold $K/3 2>&1 | tee -a $OUT/foldlid/$K/lid_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "foldlid-lid-$K rc=$rc"
    cp $O/pred_fold.json $OUT/foldlid/$K/
    say "FOLDLID fold=$K/3: decoder (init azz, 1 epoch) eval dgn dialek terprediksi"
    $PY latih_decoder.py --omni $LIT_DATA/omni7b --fitur $LIT_DATA/fitur --dev-meta $LIT_DATA/dev_metadata.tsv --out $O --outk $OUT/foldlid/$K --epochs 1 --lr ${LR_FOLD:-1e-5} --warmup 20 --maxfr ${MAXFR:-12000} --accum 1 --smoke-steps 0 --gate-lo 0 --gate-hi 1e9 --corpus slr92 --pilih SEMUA --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --dev-fold $K/3 --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} --init $LIT_DATA/out_ft_azz/decoder_best.safetensors --dialek-pred $O/pred_fold.json --eval-base-nhi --beam ${BEAM_EVAL:-1} --lid-thr ${LID_THR:-1.01} 2>&1 | tee -a $OUT/foldlid/$K/train_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "foldlid-$K rc=$rc"
  done
  $PY - <<'PY' 2>&1 | tee $OUT/foldlid/ringkasan.txt || fail foldlid-ringkas
import json, os, csv, collections, sys, jiwer; LD = os.environ['LIT_DATA']; sys.path.insert(0, os.environ['JOB']); from score_official import normalize_text
OUT = os.environ['OUT']; dev = {os.path.splitext(r['audio_filename'])[0]: r for r in csv.DictReader(open(LD + '/dev_metadata.tsv', encoding='utf-8'), delimiter='\t')}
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
  cd $JOB; mkdir -p $OUT/foldfix; [ -f $LIT_DATA/out_ft_azz/decoder_best.safetensors ] || fail foldfix-init
  for K in 1 2 3; do
    say "FOLDFIX fold=$K/3 lang-tetap=${LANG_TETAP:-nhw}"; O=$LIT_DATA/out_foldfix_$K; rm -rf "${O:?}"; mkdir -p $OUT/foldfix/$K
    $PY latih_decoder.py --omni $LIT_DATA/omni7b --fitur $LIT_DATA/fitur --dev-meta $LIT_DATA/dev_metadata.tsv --out $O --outk $OUT/foldfix/$K --epochs 1 --lr ${LR_FOLD:-1e-5} --warmup 20 --maxfr ${MAXFR:-12000} --accum 1 --smoke-steps 0 --gate-lo 0 --gate-hi 1e9 --corpus slr92 --pilih SEMUA --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --dev-fold $K/3 --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} --init $LIT_DATA/out_ft_azz/decoder_best.safetensors --lang-tetap ${LANG_TETAP:-nhw} 2>&1 | tee -a $OUT/foldfix/$K/train_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "foldfix-$K rc=$rc"
  done
  $PY - <<'PY' 2>&1 | tee $OUT/foldfix/ringkasan.txt || fail foldfix-ringkas
import json, os, csv, collections, sys, jiwer; LD = os.environ['LIT_DATA']; sys.path.insert(0, os.environ['JOB']); from score_official import normalize_text
OUT = os.environ['OUT']; dev = {os.path.splitext(r['audio_filename'])[0]: r for r in csv.DictReader(open(LD + '/dev_metadata.tsv', encoding='utf-8'), delimiter='\t')}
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
if [ -n "${INIT_DEC_S3:-}" ] && [ -n "${INIT_DEC:-}" ] && ! [ -f "$INIT_DEC" ]; then say "tarik INIT_DEC dari $INIT_DEC_S3"; mkdir -p "$(dirname $INIT_DEC)"; lit_s3 sync "$INIT_DEC_S3/" "$(dirname $INIT_DEC)/" $REG --only-show-errors --exclude 'state.pt' --exclude 'decoder_last.safetensors' || fail initdec-s3; [ -f "$INIT_DEC" ] || fail initdec-kosong; [ "$(stat -c %s $INIT_DEC)" = 2640532336 ] || fail initdec-ukuran; fi
# --- MBR (GPU): 14 Sep — dump kandidat dekode (greedy + beam + N sampel epsilon) per klip fold dari model fold di B2 (MBR_FOLDS="1=<s3dir>,2=<s3dir>", dir berisi lora_best/decoder_best/lora.json) → $OUT/mbr/kandidat_<K>.tsv; SMOKE 4 klip dulu ---
if [ "$PHASE" = mbr ]; then
  cd $JOB; mkdir -p $OUT/mbr; [ -n "${MBR_FOLDS:-}" ] || fail mbr-tanpa-folds; NK=0; NB=0
  IFS=',' read -ra FS <<< "$MBR_FOLDS"
  for f in "${FS[@]}"; do K=${f%%=*}; SD=${f#*=}; D=$LIT_DATA/out_mbr_$K; mkdir -p $D
    for b in lora.json lora_best.safetensors decoder_best.safetensors; do [ -f $D/$b ] || { say "tarik $b fold $K dari $SD"; lit_s3 cp "$SD/$b" $D/$b $REG --only-show-errors || fail mbr-tarik-$K-$b; }; done   # skip-done per berkas
    [ "$(stat -c %s $D/decoder_best.safetensors)" = 2640532336 ] || fail mbr-dec-ukuran-$K
    if [ ! -f $OUT/mbr/smoke_$K.tsv ]; then say "SMOKE fold $K (4 klip)"; $PY dump_kandidat.py --omni $LIT_DATA/omni7b --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --lora $D/lora_best.safetensors --dec $D/decoder_best.safetensors --fold $K/${N_FOLD:-2} --fold-by ${FOLD_BY:-speaker} --out $OUT/mbr/smoke_$K.tsv --n ${MBR_N:-8} --temps ${MBR_TEMPS:-1.0,0.7} --beam ${MBR_BEAM:-4} --maks 4 2>&1 | tee -a $OUT/mbr/stdout_$K.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "mbr-smoke-$K rc=$rc"; grep -q 'DUMP-SELESAI n=4' $OUT/mbr/smoke_$K.tsv || fail mbr-smoke-marker-$K; fi
    $PY dump_kandidat.py --omni $LIT_DATA/omni7b --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --lora $D/lora_best.safetensors --dec $D/decoder_best.safetensors --fold $K/${N_FOLD:-2} --fold-by ${FOLD_BY:-speaker} --out $OUT/mbr/kandidat_$K.tsv --n ${MBR_N:-8} --temps ${MBR_TEMPS:-1.0,0.7} --beam ${MBR_BEAM:-4} 2>&1 | tee -a $OUT/mbr/stdout_$K.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "mbr-$K rc=$rc"
    n=$(grep -oE 'DUMP-SELESAI n=[0-9]+ baris=[0-9]+' $OUT/mbr/kandidat_$K.tsv | tail -1); [ -n "$n" ] || fail mbr-marker-$K; NK=$((NK + $(echo $n | grep -oE 'n=[0-9]+' | tr -dc 0-9))); NB=$((NB + $(echo $n | grep -oE 'baris=[0-9]+' | tr -dc 0-9)))
  done
  [ "$NK" -ge 1 ] || fail mbr-count
  selesai "MBR n=$NK klip baris=$NB folds=$MBR_FOLDS"
fi
if [ "$PHASE" = foldenc ]; then
  cd $JOB; mkdir -p $OUT/foldenc; [ -f $LIT_DATA/out_ft_azz/decoder_best.safetensors ] || fail foldenc-init; [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ] || fail foldenc-parquet
  for K in $(seq 1 ${N_FOLD:-3}); do
    O=$LIT_DATA/out_foldenc_$K; mkdir -p $OUT/foldenc/$K
    if [ "$(cat $O/SELESAI 2>/dev/null)" = "$RUNID" ]; then say "FOLDENC fold=$K SUDAH selesai di volume (RUNID sama; resume pasca-eviksi spot) → pakai hyp tersimpan"; cp $O/hyp/*.tsv $OUT/foldenc/$K/ || fail foldenc-resume-$K; continue; fi   # 5 Sep 13:00: skip-done per fold (user: spot + cekpoin)
    if [ -n "${TRAIN_DIALEK:-}" ]; then
      O=$LIT_DATA/d1_$RUNID/model_$K
      if [ -f "$O/SELESAI" ]; then say "D1 fold=$K resume selesai"; continue; fi
      mkdir -p "$O"
    elif [ -f "$O/d1_resume.pt" ] && [ "$(cat $O/d1_resume.runid 2>/dev/null)" = "$RUNID" ]; then say "FOLDENC fold=$K: checkpoint langkah RUNID sama ditemukan → RESUME (28 Sep: perintah user 'pakai checkpoin')"
    else rm -rf "${O:?}"; fi
    mkdir -p $O; echo "$RUNID" > $O/d1_resume.runid
    say "FOLDENC fold=$K/${N_FOLD:-3} by=${FOLD_BY:-convo} r=${LORA_R:-16} lr_lora=${LR_LORA:-1e-4} lr_dec=${LR_DEC:-1e-5} batch=${BATCH_DETIK:-120}s"
    IDK=${INIT_DEC:-$LIT_DATA/out_ft_azz/decoder_best.safetensors}; ILK=""   # 14 Sep: FOLD_INIT_S3="1=<s3dir>,2=<s3dir>" → lanjutkan dari model fold (decoder_best + lora_best) — adapter klip pendek dsb.
    if [ -n "${FOLD_INIT_S3:-}" ]; then IFS=',' read -ra FS <<< "$FOLD_INIT_S3"; SD=""; for f in "${FS[@]}"; do [ "${f%%=*}" = "$K" ] && SD=${f#*=}; done; [ -n "$SD" ] || fail foldinit-tanpa-fold-$K; D=$LIT_DATA/out_init_$K; mkdir -p $D
      # 24 Sep (v20 dua tahap): SD boleh berupa keluaran FINALENC (lora.safetensors = epoch akhir + decoder_final) — dipakai bobot AKHIR, bukan *_best
      if lit_s3 ls "$SD/decoder_final.safetensors" $REG >/dev/null 2>&1; then PASANG="lora.json:lora.json lora.safetensors:lora_best.safetensors decoder_final.safetensors:decoder_best.safetensors"; else PASANG="lora.json:lora.json lora_best.safetensors:lora_best.safetensors decoder_best.safetensors:decoder_best.safetensors"; fi
      for pb in $PASANG; do s=${pb%%:*}; b=${pb#*:}; [ -f $D/$b ] || { say "tarik $s → $b init fold $K dari $SD"; lit_s3 cp "$SD/$s" $D/$b $REG --only-show-errors || fail foldinit-tarik-$K-$s; }; done
      [ "$(stat -c %s $D/decoder_best.safetensors)" = 2640532336 ] || fail foldinit-dec-ukuran-$K; IDK=$D/decoder_best.safetensors; ILK=$D/lora_best.safetensors; say "INIT fold $K: decoder+LoRA dari $SD (r=$(python3 -c "import json;print(json.load(open('$D/lora.json'))['r'])"))"; fi
    $PY latih_encoder.py --sasaran ${LORA_SASARAN:-q_proj,k_proj,v_proj,out_proj} --elipsis ${ELIPSIS:-0} --kapital ${KAPITAL:-0} --fold-by ${FOLD_BY:-convo} --omni $LIT_DATA/omni7b --init-dec $IDK ${ILK:+--init-lora $ILK} --dur-maks-latih ${DUR_MAKS_LATIH:-0} --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --out $O --outk $OUT/foldenc/$K --dev-fold $K/${N_FOLD:-3} --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} --epochs ${EPOCHS_ENC:-1} --lr-dec ${LR_DEC:-1e-5} --lr-lora ${LR_LORA:-1e-4} --r ${LORA_R:-16} --alpha ${LORA_ALPHA:-32} ${UNFREEZE:+--unfreeze $UNFREEZE} ${LR_ENC:+--lr-enc $LR_ENC} ${LORA_DROPOUT:+--lora-dropout $LORA_DROPOUT} --batch-detik ${BATCH_DETIK:-120} --batch-maks ${BATCH_MAKS:-8} --warmup 20 --seed ${SEED_RUN:-1} --aug ${AUG:-0} --beam ${BEAM_ENC:-1} --specaug ${SPECAUG:-0} --aug-eq ${AUG_EQ:-0} --aug-vtlp ${AUG_VTLP:-0} --aug-reverb ${AUG_REVERB:-0} --ens-seeds "${ENS_SEEDS:-}" --replay-corpus "${REPLAY_CORPUS:-}" --selaras ${SELARAS:-0} --replay-acak ${REPLAY_ACAK:-0} --ckpt-avg-start ${CKPT_AVG_START:-0} --ckpt-avg-every ${CKPT_AVG_EVERY:-20} ${TRAIN_DIALEK:+--train-dialek $TRAIN_DIALEK} ${VC_DS:+--vc-ds $LIT_DATA/ds/ds_vc} ${VC_DIALEK_LATIH:+--vc-dialek $VC_DIALEK_LATIH} --eval-lang-all ${EVAL_LANG_ALL:-0} --soup ${SOUP:-0} 2>&1 | tee -a $OUT/foldenc/$K/train_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "foldenc-$K rc=$rc"
    mkdir -p $O/hyp; cp $OUT/foldenc/$K/hyp_*.tsv $O/hyp/ && echo "$RUNID" > $O/SELESAI; rm -f $O/d1_resume.pt $O/d1_resume.pt.tmp $O/d1_resume.runid $O/eval_*.json   # cekpoin fold utk resume pasca-eviksi; checkpoint langkah (≈17 GB) dihapus sesudah fold selesai
  done
  $PY - <<'PY' 2>&1 | tee $OUT/foldenc/ringkasan.txt || fail foldenc-ringkas
import json, os, csv, collections, sys, jiwer; LD = os.environ['LIT_DATA']; sys.path.insert(0, os.environ['JOB']); from score_official import normalize_text
OUT = os.environ['OUT']; dev = {os.path.splitext(r['audio_filename'])[0]: r for r in csv.DictReader(open(LD + '/dev_metadata.tsv', encoding='utf-8'), delimiter='\t')}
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
  if [ -n "${TRAIN_DIALEK:-}" ]; then
    $PY uji_expert.py $LIT_DATA/dev_metadata.tsv $OUT/foldenc "$TRAIN_DIALEK" | tee $OUT/foldenc/expert_stdout.txt || fail expert-eval
    grep -q 'EXPERT-SELESAI n=337' $OUT/foldenc/expert_stdout.txt || fail expert-marker
  fi
  for K in $(seq 1 ${N_FOLD:-3}); do
    MODEL_DIR=$LIT_DATA/out_foldenc_$K
    [ -n "${TRAIN_DIALEK:-}" ] && MODEL_DIR=$LIT_DATA/d1_$RUNID/model_$K
    lit_s3 sync "$MODEL_DIR" "$OUTS3/foldenc_$K" $REG --only-show-errors --exclude 'decoder_last.safetensors' --exclude 'd1_resume.pt*' || fail s3-foldenc
  done
  selesai "FOLDENC n=337 $(grep FOLDENC-GABUNGAN $OUT/foldenc/ringkasan.txt | cut -c1-140 | tr '\n' ';')"
fi
# --- FINALENC (GPU): v7 akhir — LoRA encoder + decoder dilatih di SEMUA dev (+replay) 1 epoch dari init dec_azz; eval dev tercemar (sanity) → $LIT_DATA/out_finalenc ---
if [ "$PHASE" = finalenc ]; then
  SUF="${SUF:-}"; cd $JOB; O=$LIT_DATA/out_finalenc$SUF; if [ -f "$O/d1_resume.pt" ] && [ "$(cat $O/d1_resume.runid 2>/dev/null)" = "$RUNID" ]; then say "FINALENC$SUF: checkpoint langkah RUNID sama → RESUME"; else rm -rf "${O:?}"; fi; mkdir -p $O; echo "$RUNID" > $O/d1_resume.runid; mkdir -p $OUT/finalenc$SUF; [ "$(find $DS -name '*.parquet' 2>/dev/null | wc -l)" -ge 3 ] || fail finalenc-parquet
  case "$LORA_R:$LORA_ALPHA" in 32:64) :;; *) [ "${IZIN_LORA_BEDA:-0}" = 1 ] || fail "resep-LoRA-non-standar-$LORA_R-$LORA_ALPHA (tervalidasi 32:64+FFN; IZIN_LORA_BEDA=1 bila sengaja)";; esac
  case "$LORA_SASARAN" in *feed_forward*) :;; *) [ "${IZIN_LORA_BEDA:-0}" = 1 ] || fail "sasaran-LoRA-tanpa-FFN (tervalidasi pakai feed_forward.*)";; esac
  say "FINALENC r=$LORA_R alpha=$LORA_ALPHA lr_lora=$LR_LORA lr_dec=${LR_DEC:-1e-5} epochs=${EPOCHS_ENC:-1} sasaran=$LORA_SASARAN"
  $PY latih_encoder.py --sasaran ${LORA_SASARAN:-q_proj,k_proj,v_proj,out_proj} --elipsis ${ELIPSIS:-0} --kapital ${KAPITAL:-0} --omni $LIT_DATA/omni7b --init-dec ${INIT_DEC:-$LIT_DATA/out_ft_azz/decoder_best.safetensors} ${INIT_LORA:+--init-lora $INIT_LORA} --ds $DS --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --out $O --outk $OUT/finalenc --dev-fold all/1 --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} --epochs ${EPOCHS_ENC:-1} --lr-dec ${LR_DEC:-1e-5} --lr-lora ${LR_LORA:-1e-4} --r ${LORA_R:-16} --alpha ${LORA_ALPHA:-32} --batch-detik ${BATCH_DETIK:-120} --batch-maks ${BATCH_MAKS:-8} --warmup 20 --seed ${SEED_RUN:-1} --aug ${AUG:-0} --beam ${BEAM_ENC:-1} --specaug ${SPECAUG:-0} --aug-eq ${AUG_EQ:-0} --aug-vtlp ${AUG_VTLP:-0} --aug-reverb ${AUG_REVERB:-0} --ens-seeds "${ENS_SEEDS:-}" --replay-corpus "${REPLAY_CORPUS:-}" --selaras ${SELARAS:-0} --replay-acak ${REPLAY_ACAK:-0} --ckpt-avg-start ${CKPT_AVG_START:-0} --ckpt-avg-every ${CKPT_AVG_EVERY:-20} ${VC_DS:+--vc-ds $LIT_DATA/ds/ds_vc} ${VC_DIALEK_LATIH:+--vc-dialek $VC_DIALEK_LATIH} --eval-lang-all ${EVAL_LANG_ALL:-0} --soup ${SOUP:-0} ${LORA_DROPOUT:+--lora-dropout $LORA_DROPOUT} --eval-maks 60 2>&1 | tee -a $OUT/finalenc$SUF/train_stdout.txt; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail "finalenc rc=$rc"
  cp $O/lora_last.safetensors $O/lora.safetensors; cp $O/decoder_last.safetensors $O/decoder_final.safetensors; rm -f $O/d1_resume.pt $O/d1_resume.pt.tmp $O/d1_resume.runid $O/eval_*.json   # bobot akhir = epoch terakhir (pemilihan by dev tercemar tidak sah); checkpoint langkah dihapus
  lit_s3 sync $O "$OUTS3/finalenc$SUF" $REG --only-show-errors --exclude 'decoder_best.safetensors' --exclude 'decoder_last.safetensors' || fail s3-finalenc
  selesai "FINALENC$SUF n=337 $(grep -oE 'EPOCH [0-9]+ selesai: loss [0-9.]+' $OUT/finalenc$SUF/train_stdout.txt | tail -1)"
fi
# --- FINAL (GPU): dev-di-akhir penuh — latih di SEMUA dev ×oversample + replay dari init (azz|base), epoch tetap (dari fold), eval dev = TERCEMAR (hanya sanity) ---
if [ "$PHASE" = final ]; then
  cd $JOB; INIT="${FINAL_INIT:-azz}"; IARG=""; [ "$INIT" = azz ] && IARG="--init $LIT_DATA/out_ft_azz/decoder_best.safetensors"; O=$LIT_DATA/out_final_$INIT; rm -rf "${O:?}"; mkdir -p $OUT/final_$INIT
  say "FINAL init=$INIT EPOCHS=${EPOCHS_FINAL:-3} LR=${LR_FOLD:-1e-5} oversample=${OVERSAMPLE:-5} replay=${REPLAY_N:-2000}"
  $PY latih_decoder.py --omni $LIT_DATA/omni7b --fitur $LIT_DATA/fitur --dev-meta $LIT_DATA/dev_metadata.tsv --out $O --outk $OUT/final_$INIT --epochs ${EPOCHS_FINAL:-3} --lr ${LR_FOLD:-1e-5} --warmup 20 --maxfr ${MAXFR:-12000} --accum 1 --smoke-steps 0 --gate-lo 0 --gate-hi 1e9 --corpus slr92 --pilih SEMUA --min-cps ${MIN_CPS:-7} --max-cps ${MAX_CPS:-22} --dev-fold all/1 --oversample ${OVERSAMPLE:-5} --replay-n ${REPLAY_N:-2000} $IARG 2>&1 | tee -a $OUT/final_$INIT/train_stdout.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "final-$INIT rc=$rc"
  # bobot akhir = epoch terakhir (decoder_last; pemilihan by dev tercemar tidak sah) 
  cp $O/decoder_last.safetensors $O/decoder_final.safetensors || fail final-bobot
  lit_s3 sync $O "$OUTS3/final_$INIT" $REG --only-show-errors --exclude 'state.pt' --exclude 'decoder_best.safetensors' || fail s3-final
  selesai "FINAL n=337 init=$INIT $(grep -oE 'EPOCH [0-9]+ selesai: loss [0-9.]+ WER \{[^}]*\}' $OUT/final_$INIT/train_stdout.txt | tail -1 | cut -c1-120)"
fi
# --- PACK zip v3 (CPU): reshard omni7b + decoder_best → zip dari zip dasar (ganti shard bobot), unggah S3 kemas/$VER ---
# --- ARSIP (CPU; 4 Sep, perintah user "salin yg penting ke B2, jangan boros di verda"): salin isi volume yang TAK ADA di B2 → lomba/nah/volume_arsip/ lalu volume dihapus oleh penunggu.
#     Tidak disalin (sudah di B2 / bisa dibangun ulang): omni7b (hf_omni7b), zip (kemas/), ds parquet (prep_nhi), out_finalenc (v2/k_ft_omni/<runid>/finalenc), dev16k (dev16k.tgz), venv/rt/docker (prep).
if [ "$PHASE" = arsip ]; then
  A=$S3N/volume_arsip; NF=0; NB=0
  for d in fitur out_lid out_ft_azz out_ft_nhw out_ft_nhi out_finalenc; do [ -d $LIT_DATA/$d ] || { say "arsip: $LIT_DATA/$d tidak ada, lewati"; continue; }
    say "arsip $d ($(du -sh $LIT_DATA/$d | cut -f1))"; lit_s3 sync $LIT_DATA/$d "$A/$d" $REG --only-show-errors --exclude 'state.pt' --exclude 'decoder_last.safetensors' --exclude 'lora_last.safetensors' --exclude 'lora_best.safetensors' || fail "arsip-$d"
    n=$(find $LIT_DATA/$d -type f ! -name state.pt ! -name decoder_last.safetensors ! -name lora_last.safetensors ! -name lora_best.safetensors | wc -l); m=$(lit_s3 ls "$A/$d/" --recursive $REG | wc -l); [ "$m" -ge "$n" ] || fail "arsip-$d hitung lokal $n > B2 $m"; NF=$((NF+n)); done
  for f in $LIT_DATA/dev_metadata.tsv $LIT_DATA/*.tsv $LIT_DATA/*.json; do [ -f "$f" ] && { lit_s3 cp "$f" "$A/" $REG --only-show-errors || fail arsip-file; NB=$((NB+1)); }; done
  say "arsip selesai: $NF berkas dir + $NB berkas lepas; daftar isi volume:"; du -sh $LIT_DATA/* 2>/dev/null | sort -h | tail -n 12
  selesai "ARSIP n=$NF berkas dir + $NB lepas → $A"
fi
# --- UKUR fase inferensi (GPU): pembagian waktu A0/encoder/greedy/sampling/ROVER → penentu tuas percepatan (21 Sep) ---
if [ "$PHASE" = ukur ]; then
  cd $JOB; mkdir -p $OUT/ukur
  say "UKUR fase: n=${UKUR_N:-40} benih=${UKUR_BENIH:-2} sampel=${UKUR_SAMP:-2} (jalur kode = modul paket src_v11)"
  $PY ukur_fase.py --n ${UKUR_N:-40} --benih ${UKUR_BENIH:-2} --samp ${UKUR_SAMP:-2} --src $JOB/src_v11 --out $OUT/ukur/ukur.json 2>&1 | tee $OUT/ukur/stdout.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || fail "ukur rc=$rc"
  grep -q 'UKUR-SELESAI' $OUT/ukur/stdout.txt || fail ukur-marker
  selesai "UKUR $(grep -m1 VONIS $OUT/ukur/stdout.txt | cut -c1-200)"
fi
# --- EKS (GPU, 28 Sep): dekode set penutur-baru EKSTERNAL (EKS_S3 = tgz berisi <set>/clips/*.wav + <set>/metadata.tsv) dgn model2 EKS_MODELS="nama=<s3dir|$LIT_DATA/dir>;..."
#   (lora.safetensors|lora_best + decoder_final|decoder_best + lora.json); greedy = jalur runtime; hyp → $OUT/eks/<nama>_<set>.tsv. RESUME per (model,set) via DUMP-SELESAI. ---
if [ "$PHASE" = eks ]; then
  cd $JOB; mkdir -p $OUT/eks $LIT_DATA/eks; [ -n "${EKS_S3:-}" ] && [ -n "${EKS_MODELS:-}" ] || fail eks-env
  EB=$(basename "$EKS_S3"); [ -f $LIT_DATA/eks/.ok_$EB ] || { lit_s3 cp "$EKS_S3" $LIT_DATA/eks/$EB $REG --only-show-errors && tar xzf $LIT_DATA/eks/$EB -C $LIT_DATA/eks && touch $LIT_DATA/eks/.ok_$EB || fail eks-unduh; }   # marker per tgz (beberapa paket set)
  if [ -n "${EKS_LID_S3:-}" ] && ! [ -f $LIT_DATA/out_lid/lid.safetensors ]; then mkdir -p $LIT_DATA/out_lid; lit_s3 sync "$EKS_LID_S3/" $LIT_DATA/out_lid/ $REG --only-show-errors || fail eks-lid; fi
  LIDARG=""; [ -f $LIT_DATA/out_lid/lid.safetensors ] && [ -f $LIT_DATA/out_lid/lid.json ] && LIDARG="--lid $LIT_DATA/out_lid"; say "LID uji: ${LIDARG:-tidak ada}"
  SETS=$(echo "${EKS_SETS:-$(ls -d $LIT_DATA/eks/*/ | xargs -n1 basename | tr "\n" " ")}" | tr ',' ' '); say "set eksternal: $SETS"; NK=0; IFS=',' read -ra MS <<< "$EKS_MODELS"   # EKS_SETS=a,b batasi set; pemisah model ',' (';' memutus perintah boot — insiden lengan A 28 Sep)
  for ms in "${MS[@]}"; do nm=${ms%%=*}; src=${ms#*=}; D=$LIT_DATA/out_eks_m/$nm; mkdir -p $D
    if [ "${src#"$LIT_DATA"}" != "$src" ]; then SD=$src; else SD=$D; for b in lora.json lora.safetensors decoder_final.safetensors; do [ -f $D/$b ] || lit_s3 cp "$src/$b" $D/$b $REG --only-show-errors || fail eks-tarik-$nm-$b; done; fi
    LORA_F=$SD/lora.safetensors; [ -f $LORA_F ] || LORA_F=$SD/lora_best.safetensors; DEC_F=$SD/decoder_final.safetensors; [ -f $DEC_F ] || DEC_F=$SD/decoder_best.safetensors
    [ -f $LORA_F ] && [ -f $DEC_F ] || fail eks-bobot-$nm; [ "$(stat -c %s $DEC_F)" = 2640532336 ] || fail eks-dec-ukuran-$nm
    for st in $SETS; do o=$OUT/eks/${nm}_$st.tsv; [ -f $o ] && grep -q DUMP-SELESAI $o && { say "skip-done $o"; continue; }
      say "EKS $nm × $st ($(grep -c . $LIT_DATA/eks/$st/metadata.tsv) baris meta)"
      $PY dump_kandidat.py --omni $LIT_DATA/omni7b --dev $LIT_DATA/eks/$st/clips --dev-meta $LIT_DATA/eks/$st/metadata.tsv --lora $LORA_F --dec $DEC_F --fold 1/1 --fold-by speaker --n 0 --beam 1 $LIDARG ${EKS_LANG_LID:+--lang-dari-lid} --out $o > $OUT/eks/log_${nm}_$st.txt 2>&1; rc=$?; grep -E "DENYUT|SELESAI|rror" $OUT/eks/log_${nm}_$st.txt | tail -4
      n=$(grep -oE 'DUMP-SELESAI n=[0-9]+' $o 2>/dev/null | tail -1 | grep -oE '[0-9]+$'); [ "$rc" = 0 ] && [ -n "$n" ] || fail eks-$nm-$st-rc$rc; NK=$((NK + n)); done
  done
  [ "$NK" -ge 1 ] || fail eks-count
  selesai "EKS n=$NK klip sets=$(echo $SETS | tr ' ' ,) models=$(echo "$EKS_MODELS" | tr ';' ,)"
fi
if [ "$PHASE" = pack ]; then
  VER="${VER:-v3}"; export VER; BASE="${VER_BASE:-v2b}"; say "PACK $VER dari $BASE + decoder routing (PACK_AZZ=${PACK_AZZ:-} PACK_NHW=${PACK_NHW:-} PACK_NHI=${PACK_NHI:-})"; cd $JOB; mkdir -p $LIT_DATA/zip
  # 3 Sep 14:40: sapu sisa run yang dihentikan (state.pt 15,6 GB ×N, decoder fold) — volume tinggal 46 GB, PACK+KEMAS butuh ≈70 GB
  rm -f $LIT_DATA/out_ft*/state.pt $LIT_DATA/out_fold*/state.pt $LIT_DATA/out_final*/state.pt $LIT_DATA/out_fold*/decoder_last.safetensors $LIT_DATA/out_fold*/decoder_best.safetensors $LIT_DATA/zip/*_tmp.zip; rm -rf "${LIT_DATA:?}"/out_ft "${LIT_DATA:?}"/out_ft_nhi; say "sapu selesai; sisa $LIT_DATA $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G"; du -sh $LIT_DATA/* 2>/dev/null | sort -h | tail -n 8
  # 21 Sep v19: SAPU_DIR=<dir,...> → hapus sisa eksperimen yang SUDAH diarsip/ditolak; HANYA pola $LIT_DATA/d1_* yang diizinkan (fail bila lain)
  if [ -n "${SAPU_DIR:-}" ]; then for d in ${SAPU_DIR//,/ }; do case "$d" in "$LIT_DATA"/d1_[0-9]*) say "SAPU_DIR: hapus $d ($(du -sh $d 2>/dev/null | cut -f1))"; rm -rf "${d:?}";; *) fail "sapu-dir-tak-diizinkan-$d";; esac; done; fi
  # 21 Sep v19 (insiden zip-add 'No space left'): zip memperbarui arsip lewat salinan sementara seukuran hasil → butuh dasar + tmp + hasil
  NENS=$(echo "${ENS_DIRS:-}" | tr ',' '\n' | grep -c . ); MINPACK=$(( NENS >= 2 ? 36 + 19 + 4 * NENS : 36 ))
  [ "$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)" -ge $MINPACK ] || fail=disk fail "disk $LIT_DATA <${MINPACK}G utk PACK (anggota ${NENS}; zip dasar + salinan + arsip sementara)"
  say "gerbang disk PACK: sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G >= ${MINPACK}G"
  [ -f $LIT_DATA/out_ft_azz/decoder_best.safetensors ] || [ -n "${PACK_AZZ:-}" ] || fail pack-ft-azz-hilang
  [ -f $LIT_DATA/zip/submission_nah_${BASE}.zip ] || { say "unduh zip $BASE"; lit_s3 cp $S3N/kemas/$BASE/submission_nah_${BASE}.zip $LIT_DATA/zip/submission_nah_${BASE}.zip $REG --only-show-errors || fail s3-base; }
  # 3 Sep 12:05: PACK routing — zip = zip dasar (v2b) + main.py/rute.py baru + models/dec_azz/decoder.safetensors (+ dec_nhi bila WER nhi lebih baik dari ep0 ≥0,3) + models/routing.json
  $PY - <<'PY' 2>&1 | tee -a $OUT/pack.txt || fail pack-py
import json, os, shutil; LD = os.environ['LIT_DATA']
V=os.environ.get('VER','v3'); od=f'{LD}/{V}/models'; shutil.rmtree(f'{LD}/{V}', ignore_errors=True); os.makedirs(od, exist_ok=True)
rt={'azz':'base','nhw':'base','nhi':'base'}; info={}; amb=float(os.environ.get('PACK_AMBANG','0.3'))
ganti={d: os.environ.get(f'PACK_{d.upper()}') for d in ('azz','nhw','nhi')}   # v4: PACK_AZZ=$LIT_DATA/out_final_azz/decoder_final.safetensors dst (path sama → satu decset dibagi)
if any(ganti.values()):
    nama={}
    for d,pth in ganti.items():
        if not pth: continue
        assert os.path.exists(pth), pth
        if pth not in nama: nama[pth]=f'dec_{len(nama)}'; os.makedirs(f'{od}/{nama[pth]}', exist_ok=True); shutil.copy(pth, f'{od}/{nama[pth]}/decoder.safetensors')
        rt[d]=nama[pth]; info[d]={'sumber':pth}; print(f'{d}: PAKAI {nama[pth]} ← {pth}')
else:
  for d in ('azz','nhi'):
    mp=f'{LD}/out_ft_{d}/metrics.json'; bp=f'{LD}/out_ft_{d}/decoder_best.safetensors'
    if not (os.path.exists(mp) and os.path.exists(bp)): print(f'{d}: tidak ada hasil latih → base'); continue
    m=json.load(open(mp)); ep0=m['ep0'][d]; best=m['best'][2][d]; info[d]={'ep0':ep0,'best':best,'epoch':m['best'][0]}
    if best < ep0 - amb: os.makedirs(f'{od}/dec_{d}', exist_ok=True); shutil.copy(bp, f'{od}/dec_{d}/decoder.safetensors'); rt[d]=f'dec_{d}'; print(f'{d}: PAKAI dec_{d} (ep0 {ep0} → {best}, epoch {m["best"][0]})')
    else: print(f'{d}: base (ep0 {ep0}, ft terbaik {best} tidak lebih baik)')
json.dump(rt, open(f'{od}/routing.json','w'), indent=1); json.dump({'routing':rt,'info':info}, open(f'{od}/FT-NOTES.json','w'), indent=1)
lora=os.environ.get('PACK_LORA','')
if lora and os.path.exists(lora): os.makedirs(f'{od}/lora', exist_ok=True); shutil.copy(lora, f'{od}/lora/lora.safetensors'); shutil.copy(os.path.join(os.path.dirname(lora),'lora.json'), f'{od}/lora/'); print('lora disertakan dari', lora)
lid=os.environ.get('PACK_LID',LD + '/out_lid')
if os.path.exists(f'{lid}/lid.safetensors'): os.makedirs(f'{od}/lid', exist_ok=True); shutil.copy(f'{lid}/lid.safetensors', f'{od}/lid/'); shutil.copy(f'{lid}/lid.json', f'{od}/lid/'); print('lid disertakan dari', lid, json.load(open(f'{lid}/lid.json')).get('akurasi'))
else: print('PERINGATAN: lid tidak ada →', lid)
assert any(v!='base' for v in rt.values()), 'tidak ada decoder ft yang lebih baik dari base — PACK dibatalkan'
# 21 Sep: ENSEMBLE — bila ada >=2 direktori $LIT_DATA/out_finalenc_s<n>, susun models/lora_<i> + models/dec_<i> dan routing semua→dec_0.
import glob
ens = sorted(glob.glob(LD + '/out_finalenc_s*'))
if os.environ.get('ENS_DIRS'):   # 21 Sep v19: daftar anggota eksplisit & berurutan (anggota 0 = pivot ROVER); tiap dir wajib ada
    ens = os.environ['ENS_DIRS'].split(','); print('ENS_DIRS (urutan = urutan anggota):', ens)
_ensn = int(os.environ.get('ENS_N', '0') or 0)   # 21 Sep: ENS_N=k → pakai hanya k benih pertama (margin waktu platform; 2 benih = replika ±2.530 s)
if _ensn > 0: ens = ens[:_ensn]; print('ENS_N', _ensn, '→ benih dipakai:', ens)
if len(ens) >= 2:
    for i, d in enumerate(ens):
        assert os.path.exists(f'{d}/lora.safetensors') and os.path.exists(f'{d}/decoder_final.safetensors'), d
        os.makedirs(f'{od}/lora_{i}', exist_ok=True); os.makedirs(f'{od}/dec_{i}', exist_ok=True)
        shutil.copy(f'{d}/lora.safetensors', f'{od}/lora_{i}/lora.safetensors'); shutil.copy(f'{d}/lora.json', f'{od}/lora_{i}/lora.json')
        shutil.copy(f'{d}/decoder_final.safetensors', f'{od}/dec_{i}/decoder.safetensors')
        print(f'ensemble benih {i}: {d}')
    shutil.rmtree(f'{od}/lora', ignore_errors=True)
    rt = {d: 'dec_0' for d in ('azz', 'nhw', 'nhi')}; json.dump(rt, open(f'{od}/routing.json', 'w'), indent=1)
    print('routing ensemble', rt)
print('PACK-SELESAI routing', rt)
PY
  grep -q 'PACK-SELESAI' $OUT/pack.txt || fail pack-marker
  # 26 Sep v23: ESP_B2=<dir B2 esp_paket> → models/esp (ESPnet Puebla: 45epoch.pth, hubert.pt, config.yaml, bpe.model, vendor_esp.zip, REVISI.txt) + cek sha256 vs SHA256.txt
  if [ -n "${ESP_B2:-}" ]; then mkdir -p $LIT_DATA/$VER/models/esp; lit_s3 sync "$ESP_B2/" $LIT_DATA/$VER/models/esp/ $REG --only-show-errors --exclude 'SHA16.txt' || fail esp-unduh
    ( cd $LIT_DATA/$VER/models/esp && sha256sum -c SHA256.txt ) || fail esp-sha; rm -f $LIT_DATA/$VER/models/esp/SHA256.txt
    for f in 45epoch.pth hubert.pt config.yaml bpe.model vendor_esp.zip REVISI.txt; do [ -f $LIT_DATA/$VER/models/esp/$f ] || fail esp-$f; done; say "ESP: $(du -sh $LIT_DATA/$VER/models/esp | cut -f1) sha256 cocok"; fi
  # 26 Sep v24: QWEN_B2=<dir B2 model Qwen3-ASR SFT (final)> → models/qwen (model.safetensors bf16 + config/tokenizer/chat_template) — tanpa checkpoint-*/epoch_*
  if [ -n "${QWEN_B2:-}" ]; then mkdir -p $LIT_DATA/$VER/models/qwen; lit_s3 sync "$QWEN_B2/" $LIT_DATA/$VER/models/qwen/ $REG --only-show-errors --exclude 'checkpoint-*' --exclude 'epoch_*' --exclude '*.pt' --exclude '.complete' --exclude 'training_args.bin' || fail qwen-unduh
    for f in model.safetensors config.json chat_template.json preprocessor_config.json tokenizer_config.json; do [ -f $LIT_DATA/$VER/models/qwen/$f ] || fail qwen-$f; done
    [ "$(stat -c %s $LIT_DATA/$VER/models/qwen/model.safetensors)" -gt 3000000000 ] || fail qwen-model-kecil
    echo "$QWEN_B2" > $LIT_DATA/$VER/models/qwen/REVISI.txt; say "QWEN: $QWEN_B2 $(du -sh $LIT_DATA/$VER/models/qwen | cut -f1)"; fi
  # 24 Sep v20: NBL_REPO/NBL_REV → models/nbl (CT2 NeblinIA, revisi DIKUNCI; hanya berkas CT2 akar, tanpa lora/ & figures/)
  if [ -n "${NBL_REPO:-}" ]; then [ -n "${NBL_REV:-}" ] || fail nbl-rev-wajib; mkdir -p $LIT_DATA/$VER/models/nbl
    $PY -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=['model.bin','config.json','tokenizer.json','vocabulary.json','preprocessor_config.json'])" "$NBL_REPO" "$NBL_REV" $LIT_DATA/$VER/models/nbl || fail nbl-unduh
    rm -rf "${LIT_DATA:?}"/"${VER:?}"/models/nbl/.cache; [ "$(stat -c %s $LIT_DATA/$VER/models/nbl/model.bin)" -gt 1000000000 ] || fail nbl-model-kecil
    for f in config.json tokenizer.json vocabulary.json preprocessor_config.json; do [ -f $LIT_DATA/$VER/models/nbl/$f ] || fail nbl-$f; done
    echo "$NBL_REPO $NBL_REV" > $LIT_DATA/$VER/models/nbl/REVISI.txt; say "NBL: $NBL_REPO@$NBL_REV $(du -sh $LIT_DATA/$VER/models/nbl | cut -f1)"; fi
  # 28 Sep v26 W: NBL_S3=<dir B2 CT2 Whisper-FT kami> → models/nbl (pengganti NeblinIA; berkas CT2 akar) + REVISI.txt = path B2 (sumber terlacak)
  if [ -n "${NBL_S3:-}" ]; then [ -z "${NBL_REPO:-}" ] || fail nbl-s3-dan-repo-bersamaan; mkdir -p $LIT_DATA/$VER/models/nbl
    for f in model.bin config.json tokenizer.json vocabulary.json preprocessor_config.json; do lit_s3 cp "$NBL_S3/$f" $LIT_DATA/$VER/models/nbl/$f $REG --only-show-errors || fail nbl-s3-$f; done
    [ "$(stat -c %s $LIT_DATA/$VER/models/nbl/model.bin)" -gt 1000000000 ] || fail nbl-model-kecil
    echo "whisper_nah $NBL_S3" > $LIT_DATA/$VER/models/nbl/REVISI.txt; say "NBL(W): $NBL_S3 $(du -sh $LIT_DATA/$VER/models/nbl | cut -f1)"; fi
  SP=${SRC_PACK:-src_v3}; say "sumber paket: $SP"; cp $JOB/$SP/*.py $LIT_DATA/$VER/ || fail pack-src; for j in $JOB/$SP/*.json; do [ -e "$j" ] && { cp "$j" $LIT_DATA/$VER/ || fail pack-src2; }; done; say "berkas $SP → $LIT_DATA/$VER: $(ls $LIT_DATA/$VER | tr '\n' ' ')"   # 24 Sep malam: salin *.json DIPULIHKAN (hilang tak sengaja saat suntingan LICENSE f9b35eb; tertangkap gerbang pack-wajib)
  [ -f $JOB/$SP/LICENSE ] && { cp $JOB/$SP/LICENSE $LIT_DATA/$VER/LICENSE || fail pack-license; say "LICENSE (MPL-2.0) di akar zip"; };   # 24 Sep: LICENSE di akar zip (disiplin jv-id; zip v18/v19 tanpa LICENSE) [sisa lama di komentar ini = penyebab regresi json:] for j in $JOB/$SP/*.json; do [ -e "$j" ] && { cp "$j" $LIT_DATA/$VER/ || fail pack-src2; }; done; say "berkas $SP → $LIT_DATA/$VER: $(ls $LIT_DATA/$VER | tr '\n' ' ')"; [ -n "${DEKODE_JSON:-}" ] && { echo "$DEKODE_JSON" > $LIT_DATA/$VER/models/dekode.json; say "dekode.json: $DEKODE_JSON"; }
  [ -f $JOB/$SP/dekode.json ] && { cp $JOB/$SP/dekode.json $LIT_DATA/$VER/models/dekode.json || fail pack-dekode-json; say "dekode.json dari $SP: $(cat $LIT_DATA/$VER/models/dekode.json)"; }   # 14 Sep v7: DEKODE_JSON via env tak pernah aktif (tersembunyi di balik komentar) → konfigurasi dekode = berkas $SP/dekode.json
  # 21 Sep: gerbang berkas wajib — runtime v10/v11 (main.py pembungkus + inference_impl.py) butuh modul yg DULU pernah disalin tapi tak masuk zip (v14 'No module named pasca'; v16 tak punya inference_impl.py sama sekali)
  for f in main.py rute.py dekode.py; do [ -f $LIT_DATA/$VER/$f ] || fail pack-wajib-$f; done
  if [ -f $JOB/$SP/inference_impl.py ]; then for f in inference_impl.py rover.py pasca.py konvensi.py konvensi_slr.py potong_ulang.py omni_hf.py leksikon_kapital.json leksikon_nah.json leksikon_spa.json spa_kuat.json; do [ -f $LIT_DATA/$VER/$f ] || fail pack-wajib-$f; done; say "gerbang $SP: 13 berkas akar runtime pembungkus ada"; fi
  ROOTF=$( cd $LIT_DATA/$VER && find . -maxdepth 1 -type f -printf '%P\n' | sort ); MODF=$( cd $LIT_DATA/$VER && find models -maxdepth 2 -type f -printf '%p\n' | grep -v '^models/omni7b/' | sort ); say "zip-isi: akar $(echo "$ROOTF" | wc -l) + models $(echo "$MODF" | wc -l) berkas (omni7b dilewati — sudah ada di zip dasar)"
  TMPZ=$LIT_DATA/zip/submission_nah_${VER}_tmp.zip; cp $LIT_DATA/zip/submission_nah_${BASE}.zip $TMPZ || fail zip-cp
  ( cd $LIT_DATA/$VER && zip -q -X -0 $TMPZ $ROOTF $MODF ) || fail zip-add
  unzip -tq $TMPZ >/dev/null || fail zip-tes; mv $TMPZ $LIT_DATA/zip/submission_nah_${VER}.zip
  unzip -l $LIT_DATA/zip/submission_nah_${VER}.zip | tee $OUT/zip_${VER}.txt | tail -n 14; NSH=$(unzip -l $LIT_DATA/zip/submission_nah_${VER}.zip | grep -c 'decoder.safetensors\|routing.json'); [ "$NSH" -ge 2 ] || fail zip-isi-$NSH
  # 21 Sep: bukti isi zip (ada ≠ utuh) — tiap berkas akar dibandingkan byte-per-byte dgn sumbernya, lalu pasangan lora_/dec_ + ukurannya
  for f in $ROOTF; do unzip -p $LIT_DATA/zip/submission_nah_${VER}.zip $f 2>/dev/null | diff -q - $LIT_DATA/$VER/$f >/dev/null || fail zip-beda-$f; done; say "gerbang zip: $(echo "$ROOTF" | wc -l) berkas akar byte-identik dgn $SP"
  ZL=$(unzip -l $LIT_DATA/zip/submission_nah_${VER}.zip); NL=$(echo "$ZL" | grep -cE 'models/lora_[0-9]+/lora.safetensors$'); ND=$(echo "$ZL" | grep -cE 'models/dec_[0-9]+/decoder.safetensors$')
  if [ "$ND" -ge 1 ]; then
    [ "$NL" = "$ND" ] || fail zip-pasangan-lora-dec-$NL-$ND
    # 21 Sep (insiden 19:09): ukuran dibandingkan dgn BERKAS SUMBERNYA, pola ber-`^ *` — lebar kolom `unzip -l` ternyata 9,
    #   sehingga pola ' 604155048 ' TIDAK PERNAH cocok (gagal senyap) dan pack ditolak padahal zip-nya benar.
    for i in $(seq 0 9); do
      L=$LIT_DATA/$VER/models/lora_$i/lora.safetensors; D=$LIT_DATA/$VER/models/dec_$i/decoder.safetensors
      [ -f "$L" ] || { [ -f "$D" ] && fail zip-lora-$i-hilang; continue; }
      sl=$(stat -c %s "$L"); sd=$(stat -c %s "$D")
      echo "$ZL" | grep -qE "^ *$sl .* models/lora_$i/lora.safetensors\$" || fail zip-lora-$i-ukuran
      echo "$ZL" | grep -qE "^ *$sd .* models/dec_$i/decoder.safetensors\$" || fail zip-dec-$i-ukuran
      echo "$ZL" | grep -qE "^ *[0-9]+ .* models/lora_$i/lora.json\$" || fail zip-lora-$i-json
    done
    say "gerbang ensemble: $NL pasangan lora_/dec_, ukuran tiap berkas = sumbernya"
  fi
  if [ "$SP" = src_v5 ] || [ "$SP" = src_v7 ] || [ "$SP" = src_v11 ] || [ "$SP" = src_v12 ] || [ "$SP" = src_v13 ] || [ "$SP" = src_v14 ] || [ "$SP" = src_v15 ]; then for f in pasca.py konvensi_slr.py potong_ulang.py leksikon_kapital.json; do unzip -l $LIT_DATA/zip/submission_nah_${VER}.zip | grep -qE " $f\$" || fail zip-tanpa-$f; done; say "gerbang $SP: 4 berkas pasca ADA di zip"; fi   # 10 Sep: krun v14 gagal 'No module named pasca' — berkas disalin ke $LIT_DATA/$VER tapi tak pernah masuk zip
  unzip -p $LIT_DATA/zip/submission_nah_${VER}.zip main.py | diff -q - $JOB/${SRC_PACK:-src_v3}/main.py >/dev/null || fail zip-mainpy
  SHA=$(sha256sum $LIT_DATA/zip/submission_nah_${VER}.zip | cut -c1-16); say "zip $VER $(stat -c %s $LIT_DATA/zip/submission_nah_${VER}.zip) B sha $SHA shard $NSH"
  lit_s3 cp $LIT_DATA/zip/submission_nah_${VER}.zip $S3N/kemas/$VER/submission_nah_${VER}.zip $REG --only-show-errors || fail s3-zip-up
  selesai "PACK n=0 ver=$VER zip_sha=$SHA shard=$NSH"
fi
fail "phase-tak-dikenal-$PHASE"
