#!/bin/bash
# T0 — VARIAN 0: SFT Qwen3-ASR-1.7B pada data ASLI ternormalisasi + KL distillation ke base, augmentasi, checkpoint ≤4,5 mnt (resume otomatis), lalu eval fold dev.
# Env: FOLD=A|B|full (default A), EPOCHS (default 1 utk fold, 2 utk full), LR (default 2e-5), BATCH/GRAD_ACC (default per-GPU), EXTRA (sumber latih tambahan dari S3 raw, mis. tts_jateng). Marker: T0_VARIAN0_DONE/FAIL-<RUNID>. Butuh $LIT_DATA/manifest dari d1_prep (disk data sama).
# HIPOTESIS (ditulis sebelum jalan, 27 Agu): data asli benar-jenis + KL → kata Jawa/dialek ≤40 % (base 50 %), kata Indonesia ≤10 % (base 8,9 %), WER fold ≈0,22 (base 0,2526).
# DOKCEK (27 Agu 2026): qwen-asr 0.0.6 Qwen3ASRModel.from_pretrained(path, dtype, device_map=None).model/.processor (skrip SFT resmi); transformers 4.57.6 Trainer: resume_from_checkpoint
#  memulihkan optimizer/scheduler/RNG/global_step; group_by_length + length_column_name; TrainerCallback.on_save/on_step_end (control.should_save). torch 2.11 cu128 wheel resmi.
#  Model dasar HF Qwen/Qwen3-ASR-1.7B (Apache-2.0) via huggingface_hub.snapshot_download. Format target 'language X<asr_text>TEKS' (qwen_asr _build_text_prompt).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; FOLD="${FOLD:-A}"; NAME=t0_varian0; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 fold=$FOLD runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/T0_VARIAN0_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }

# BERSIH-CKPT (28 Agu, volume penuh): hapus checkpoint-* dari run yang sudah punya final/.complete (final dipertahankan); juga out_smoke lama
for d in $LIT_DATA/train/*/; do [ -f "$d/final/.complete" ] && rm -rf "${d:?}"/checkpoint-* ; done 2>/dev/null
for d in $LIT_DATA/train/*/; do case "$d" in *"$RUNID"*) : ;; *) [ -f "$d/final/.complete" ] || { echo "buang train yatim tanpa final: $d"; rm -rf "${d:?}"; } ;; esac; done 2>/dev/null   # 31 Agu: bangkai ckpt run gagal memenuhi disk (insiden 112727 os error 28)
if [ -n "${HAPUS_DIRS:-}" ]; then for d in $HAPUS_DIRS; do echo "hapus (env HAPUS_DIRS): $LIT_DATA/train/$d"; rm -rf "${LIT_DATA:?}/train/$d"; done; fi   # 31 Agu: bebaskan ruang eksplisit (insiden disk 224355)
# 1 Sep (insiden mesin bisu 00:42): mesin mati mendadak meninggalkan cache datasets setengah-jadi → load_dataset menolak "Not enough disk space: Unknown size" padahal 27G bebas
[ "${CACHE_SEGAR:-1}" != 0 ] && { echo "CACHE_SEGAR: buang $LIT_DATA/hf/datasets (default ON — cache setengah-jadi pasca mati mendadak menipu load_dataset; rebuild cuma ±7 dtk)"; rm -rf "${LIT_DATA:?}"/hf/datasets; }
if [ -n "${PRUNE_CKPT:-}" ]; then   # sisakan HANYA checkpoint utuh terbaru run ini (resume butuh 1; sisanya 12,2G/buah)
  PD=$LIT_DATA/train/fold${FOLD}_$RUNID; KEEP=""
  for c in $(ls -d $PD/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do [ -f "$c/.complete" ] && KEEP="$c"; done
  for c in $PD/checkpoint-*; do [ -d "$c" ] && [ "$c" != "$KEEP" ] && { echo "PRUNE_CKPT buang: $c"; rm -rf "${c:?}"; }; done 2>/dev/null
  echo "PRUNE_CKPT sisa: ${KEEP:-tidak-ada}"
fi
rm -rf "${LIT_DATA:?}"/out_smoke/* 2>/dev/null; df -h $LIT_DATA | tail -1
mkdir -p $LIT_DATA/out $LIT_DATA/out_smoke $LIT_DATA/train $LIT_DATA/models; rm -rf "${LIT_DATA:?}"/out/eval_fold* "${LIT_DATA:?}"/out/train_*.log "${LIT_DATA:?}"/out/eval_*.log   # bersihkan hasil run lain (bug 28 Agu: eval resumable memungut hyp lama)
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge "${DISK_MIN:-25}" ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<${DISK_MIN:-25}G"   # 1 Sep: DISK_MIN utk resume run yg checkpoint-nya (2x12,2G) sah menghuni volume
TF=train_fold$FOLD; DF=dev_fold$FOLD; [ "$FOLD" = full ] && { TF=train_full; DF=dev_all; }   # full = semua dev (uji dev_all = sanity, bukan gerbang)
[ "$FOLD" = nodev ] && { TF=train_nodev; DF=dev_all; grep -v '"sumber": "dev"' $LIT_DATA/manifest/train_full.jsonl > $LIT_DATA/manifest/train_nodev.jsonl; NR=$(( $(grep -c . $LIT_DATA/manifest/train_full.jsonl) - $(grep -c . $LIT_DATA/manifest/train_nodev.jsonl) )); [ "$NR" -ge 372 ] && [ "$NR" -le 3720 ] && [ $((NR % 372)) = 0 ] && [ "$(grep -c '"sumber": "dev"' $LIT_DATA/manifest/train_nodev.jsonl)" = 0 ] || fail "nodev-filter $NR"; say "nodev: $NR baris dev dibuang"; }   # nodev = TANPA dev sama sekali → uji dev_all 372 = protokol pengukuran v1 (28 Agu, permintaan user)
WEIGHTS="${WEIGHTS:-}"; WTAG=""; [ -n "$WEIGHTS" ] && WTAG="_w$(echo "$WEIGHTS" | tr -dc 'a-z0-9')"
if [ "$FOLD" = nodevval ] || [ -n "$WEIGHTS" ]; then   # 28 Agu: alat ukur ganda (dev_all + val441 tak dilatih) dan/atau bobot sumber (22_bangun_latih)
  [ "$FOLD" = nodevval ] && DF=dev_all; TF=train_${FOLD}${WTAG}
  python3 $JOB/latih/22_bangun_latih.py --fold $FOLD --weights "$WEIGHTS" --out $LIT_DATA/manifest/$TF.jsonl --val $LIT_DATA/manifest/val441.jsonl || fail bangun-manifest
fi
# 9 Sep: blok WEIGHTS dipindah ke ATAS blok BATASI — sebelumnya WEIGHTS membangun ulang TF dari train_full SETELAH BATASI, sehingga pembatasan cv_id hilang
# (bila keduanya dipakai bersama). Kini BATASI membaca $TF hasil WEIGHTS.
# 6 Sep 19:40 (G3 ditolak: cv_id penuh → id +0,27): BATASI_SUMBER=cv_id BATASI_IDS=raw/cv_id_v5_ids.txt → baris sumber itu dipertahankan HANYA bila id ada
# di daftar (kembali ke komposisi fondasi-C tanpa membangun ulang volume). Gerbang: semua id daftar harus ditemukan.
if [ -n "${BATASI_SUMBER:-}" ]; then
  [ -n "${BATASI_IDS:-}" ] || fail batasi-tanpa-ids
  lit_s3 cp "$S3/$BATASI_IDS" $LIT_DATA/manifest/batasi_ids.txt $REG --only-show-errors || fail batasi-unduh
  python3 - "$TF" "$BATASI_SUMBER" <<'PY' || fail batasi-saring
import json, os, sys
D = os.environ['LIT_DATA']
tf, sb = sys.argv[1], sys.argv[2]
ids = {l.strip() for l in open(f'{D}/manifest/batasi_ids.txt') if l.strip()}
rows = [json.loads(l) for l in open(f'{D}/manifest/{tf}.jsonl') if l.strip()]
out = [r for r in rows if r.get('sumber') != sb or r['id'] in ids]
ada = {r['id'] for r in out if r.get('sumber') == sb}
assert ids <= ada, ('id daftar tidak ditemukan di manifest', len(ids - ada), sorted(ids - ada)[:3])
open(f'{D}/manifest/{tf}_batas.jsonl', 'w').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in out)
print(f'BATASI {sb}: {len(rows)} -> {len(out)} baris ({sum(r.get("sumber")==sb for r in rows)} -> {len(ada)} {sb}; daftar {len(ids)})')
PY
  TF=${TF}_batas
fi
[ -f $LIT_DATA/manifest/$TF.jsonl ] || fail "manifest $TF belum ada (jalankan d1_prep)"
# 9 Sep 22:12 (R-C label verbatim): RELABEL=raw/relabel_x.jsonl → baris manifest dasar dgn id di berkas itu diganti ref/text-nya (ref_baru). Gerbang: semua id ketemu, ≥100 baris berubah.
if [ -n "${RELABEL:-}" ]; then
  lit_s3 cp "$S3/$RELABEL" $LIT_DATA/manifest/relabel.jsonl $REG --only-show-errors || fail relabel-unduh
  python3 - "$LIT_DATA/manifest/$TF.jsonl" $LIT_DATA/manifest/relabel.jsonl <<'PY' || fail relabel-terap
import json, sys
p, q = sys.argv[1], sys.argv[2]; peta = {}
for l in open(q, encoding='utf-8'):
    if l.strip(): d = json.loads(l); peta[d['id']] = d['ref_baru']
rows = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]; n = 0; ada = set()
for r in rows:
    if r['id'] in peta:
        ada.add(r['id']); baru = peta[r['id']]
        if baru != r['ref']:
            if 'text' in r and isinstance(r['text'], str) and r['ref'] in r['text']: r['text'] = r['text'].replace(r['ref'], baru, 1)
            r['ref'] = baru; n += 1
hilang = set(peta) - ada; assert not hilang, ('id relabel tidak ada di manifest', len(hilang), sorted(hilang)[:3])
assert n >= 100, f'relabel: hanya {n} baris berubah'
open(p + '.relabel', 'w', encoding='utf-8').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
print(f'RELABEL {p}: {n} baris diganti dari {len(rows)} (peta {len(peta)})', flush=True)
PY
  cp $LIT_DATA/manifest/$TF.jsonl.relabel $LIT_DATA/manifest/${TF}_relabel.jsonl; TF=${TF}_relabel
fi
EXTRA="${EXTRA:-}"; EXTRA="${EXTRA//__/ }"   # '__' = spasi (env peluncur tak bisa membawa spasi dlm nilai). 31 Agu: sumber latih tambahan (tts_jateng) — wav tar + jsonl dari S3 raw, verifikasi isi, gabung aman-restart (cp lalu append, tak menyentuh manifest dasar)
# 5 Sep: EXTRA boleh BEBERAPA nama dipisah spasi (mis. "jatengsin2 tts_bojonegoro"); tiap nama lewat gerbang yang sama, digabung berurutan. Min baris per EXTRA 1000 (dataset MDC 1.253–4.248).
for EX in $EXTRA; do
  if [ ! -f $LIT_DATA/raw/.${EX}.ok ]; then
    mkdir -p $LIT_DATA/raw $LIT_DATA/wav
    lit_s3 cp "$S3/raw/${EX}_wav.tar" $LIT_DATA/raw/${EX}_wav.tar $REG --only-show-errors || fail "extra-s3-$EX"
    if [ "$EX" = tts_jateng ]; then sha256sum $LIT_DATA/raw/${EX}_wav.tar | grep -q "^4824af0f22cd51f7" || fail extra-sha; fi
    rm -rf "${LIT_DATA:?}"/raw/x_$EX "${LIT_DATA:?}"/wav/$EX; mkdir -p $LIT_DATA/raw/x_$EX
    tar -xf $LIT_DATA/raw/${EX}_wav.tar -C $LIT_DATA/raw/x_$EX || fail "extra-untar-$EX"
    mv $LIT_DATA/raw/x_$EX/wav_$EX $LIT_DATA/wav/$EX || fail "extra-mv-$EX"
    rm -rf "${LIT_DATA:?}"/raw/${EX}_wav.tar "${LIT_DATA:?}"/raw/x_$EX; touch $LIT_DATA/raw/.${EX}.ok
  fi
  EXTRA=$EX   # utk blok gerbang di bawah (variabel lama)
  lit_s3 cp "$S3/raw/${EXTRA}_train.jsonl" $LIT_DATA/manifest/${EXTRA}_train.jsonl $REG --only-show-errors || fail "extra-jsonl-$EX"
  # 9 Sep 22:05 (R-B dosis 1:1): IDS_<nama>=raw/daftar.txt → baris EXTRA itu dipertahankan HANYA bila id ada di daftar (gerbang: semua id daftar ditemukan).
  IDSVAR="IDS_${EX}"; IDSKEY="${!IDSVAR:-}"
  if [ -n "$IDSKEY" ]; then
    lit_s3 cp "$S3/$IDSKEY" $LIT_DATA/manifest/ids_${EX}.txt $REG --only-show-errors || fail "ids-unduh-$EX"
    python3 - "$LIT_DATA/manifest/${EXTRA}_train.jsonl" "$LIT_DATA/manifest/ids_${EX}.txt" <<'PY' || fail "ids-saring-$EX"
import json, sys
p, q = sys.argv[1], sys.argv[2]; ids = {l.strip() for l in open(q) if l.strip()}
rows = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]; out = [r for r in rows if r['id'] in ids]
ada = {r['id'] for r in out}; assert ids <= ada, ('id daftar tidak ditemukan', len(ids - ada), sorted(ids - ada)[:3])
open(p, 'w', encoding='utf-8').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in out)
print(f'IDS {p}: {len(rows)} -> {len(out)} baris (daftar {len(ids)})', flush=True)
PY
  fi
  # 9 Sep: PETA_DIAKRITIK="nama1 nama2" → label EXTRA itu dipetakan é/è/ê→e (ref dev memakai diakritik hanya 0,3 % kata; tts_lumajang 44 %). Tar wav tidak disentuh.
  if [ -n "${PETA_DIAKRITIK:-}" ] && printf ' %s ' "${PETA_DIAKRITIK//__/ }" | grep -q " $EX "; then
    python3 - "$LIT_DATA/manifest/${EXTRA}_train.jsonl" <<'PY' || fail "peta-diakritik-$EX"
import json, sys
p = sys.argv[1]; tr = str.maketrans('éèêÉÈÊ', 'eeeEEE'); rows = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
n = 0
for r in rows:
    for k in ('text', 'ref'):
        if k in r and isinstance(r[k], str):
            b = r[k].translate(tr); n += (b != r[k]); r[k] = b
open(p, 'w', encoding='utf-8').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
assert n > 0, 'peta diakritik: tidak ada baris berubah'
print(f'PETA_DIAKRITIK {p}: {n} kolom diubah dari {len(rows)} baris', flush=True)
PY
  fi
  NX=$(grep -c . $LIT_DATA/manifest/${EXTRA}_train.jsonl); NW=$(ls $LIT_DATA/wav/$EXTRA | wc -l)
  [ "$NX" -ge 1000 ] && [ "$NW" -ge "$NX" ] || fail "extra-count-$EX jsonl=$NX wav=$NW"
  if grep -q '"sumber": "dev"' $LIT_DATA/manifest/${EXTRA}_train.jsonl; then fail extra-dev-bocor; fi
  # 5 Sep: gerbang skema utk SEMUA baris (insiden RUNID 081602: baris sintetis2 tanpa 'duration' lolos karena hanya head -1 dicek → crash pelatih di menit 15, ~$0,5)
  python3 -c "
import json,sys,os,random
rows=[json.loads(l) for l in open('$LIT_DATA/manifest/${EXTRA}_train.jsonl') if l.strip()]
kunci=set(rows[0]); wajib={'audio','text','duration','prompt','ref','tag'}
assert wajib<=kunci, ('kolom wajib hilang', wajib-kunci)
for i,r in enumerate(rows):
    assert set(r)==kunci, ('kunci baris beda', i, set(r)^kunci)
    assert isinstance(r['duration'],int) and 400<=r['duration']<=30500, ('duration', i, r.get('duration'))
    assert '<asr_text>' in r['text'], ('asr_text', i)
random.seed(7)
for r in [rows[0], rows[-1]]+random.sample(rows, min(30,len(rows))): assert os.path.isfile(r['audio']), r['audio']
print('EXTRA skema OK', len(rows), 'baris; kolom', sorted(kunci))
" || fail extra-skema
  cp $LIT_DATA/manifest/$TF.jsonl $LIT_DATA/manifest/${TF}_$EXTRA.jsonl && cat $LIT_DATA/manifest/${EXTRA}_train.jsonl >> $LIT_DATA/manifest/${TF}_$EXTRA.jsonl || fail extra-gabung
  TF=${TF}_$EXTRA; say "EXTRA $EXTRA: +$NX baris (wav $NW)"
done
say "fold=$FOLD disk $LIT_DATA sisa ${AVAIL}G; latih $(grep -c . $LIT_DATA/manifest/$TF.jsonl) baris"
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &   # 6 Sep aturan user: volume selalu dipantau
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
# --- deps (cache di volume) ---
say deps; lit_need ffmpeg gcc g++ make; lit_need_pyh   # system packages are checked, not installed; 15 Sep: K1 praterbang (triton/torch.compile butuh Python.h)
nvidia-smi -L || fail deps-gpu

if [ ! -f $LIT_DATA/venv_train/.ok ]; then
  lit_venv $LIT_DATA/venv_train && $LIT_DATA/venv_train/bin/pip install -q --upgrade pip && \
  $LIT_DATA/venv_train/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $LIT_DATA/venv_train/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" "datasets" "accelerate" "librosa" "soundfile" "numpy" "huggingface_hub" || fail pip
  touch $LIT_DATA/venv_train/.ok
fi
# release fix: latih/30_sft_qwen.py defaults to flash_attention_2; install the prebuilt wheel as s2_devakhir.sh does (t0 runs first)
FA_WHL="${FA_WHL:-https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl}"
$LIT_DATA/venv_train/bin/python -c "import flash_attn" 2>/dev/null || { $LIT_DATA/venv_train/bin/pip install -q --no-deps "$FA_WHL" && $LIT_DATA/venv_train/bin/pip install -q einops || fail pip-flash-attn; }
$LIT_DATA/venv_train/bin/python -c "import flash_attn, torch; print('flash_attn', flash_attn.__version__, 'torch', torch.__version__)" >> $LOG 2>&1 || fail impor-flash-attn
export PATH=$LIT_DATA/venv_train/bin:$PATH; export HF_HOME=$LIT_DATA/hf; export TOKENIZERS_PARALLELISM=false
# 5 Sep (usul user "mungkin kita perlu menyaring semua klipnya"): SARING klip TTS lewat transkripsi-balik model fondasi SEBELUM latih.
# Env: SARING_SUMBER=sintetis3 (nilai kolom 'sumber' yang disaring), CKPT_SARING=s3://.../final_foldnodev (model penyaring), AMBANG_SARING (0,35), EKOR_SARING (3).
# 14 Sep (tuas #3 weighted CE, arXiv 2409.16954): BOBOT_KELAS="jv=2.0,unk=2.0,both=1.5" → 30_sft_qwen --bobot_kelas + leksikon korpus job.tgz; kosong = perilaku lama persis
BOBOT_KELAS="${BOBOT_KELAS:-}"; BOBOT_ARGS=""
[ -n "$BOBOT_KELAS" ] && BOBOT_ARGS="--bobot_kelas $BOBOT_KELAS --leksikon_id $JOB/manifest/cv_id.jsonl --leksikon_jv $JOB/manifest/slr35.jsonl,$JOB/manifest/slr41.jsonl,$JOB/manifest/cv_jv.jsonl"   # jember TIDAK jadi leksikon jv (campur Indonesia → semua 'both')
# 15 Sep (tuas #4 LID inline, survei 2507.07741): LID_TAG=segmen → 30_sft_qwen --lid_tag segmen + leksikon (target berpenanda [jv]/[id]; eval_dev membuang tag); kosong = perilaku lama persis
LID_TAG="${LID_TAG:-}"; LID_ARGS=""
[ -n "$LID_TAG" ] && LID_ARGS="--lid_tag $LID_TAG --leksikon_id $JOB/manifest/cv_id.jsonl --leksikon_jv $JOB/manifest/slr35.jsonl,$JOB/manifest/slr41.jsonl,$JOB/manifest/cv_jv.jsonl"
SARING_SUMBER="${SARING_SUMBER:-}"; SARING_SUMBER="${SARING_SUMBER//__/ }"   # 6 Sep: boleh beberapa sumber dipisah '__' (mis. sintetis3__sintetis4); nbest resume per klip → klip yang sudah disaring run lama di volume yang sama tak diulang
if [ -n "${SARING_SUMBER:-}" ]; then
  [ -n "${CKPT_SARING:-}" ] || fail saring-tanpa-ckpt
  if [ ! -f $LIT_DATA/train/saring_ckpt/.ok ]; then   # 8 Sep 21:30 (g6b FAIL saring-ckpt: IncompleteRead transien dari B2) → coba 4× dgn jeda, baru gagal-nyaring
    mkdir -p $LIT_DATA/train/saring_ckpt; OKS=0
    for u in 1 2 3 4; do lit_s3 sync "$CKPT_SARING" $LIT_DATA/train/saring_ckpt $REG --only-show-errors && [ -f $LIT_DATA/train/saring_ckpt/model.safetensors ] && { OKS=1; break; }; say "unduh saring_ckpt gagal (percobaan $u) — ulang 30 dtk"; sleep 30; done
    [ "$OKS" = 1 ] && touch $LIT_DATA/train/saring_ckpt/.ok || fail saring-ckpt
  fi
  # ===== CACHE SARING PER-SUMBER DI B2 (12 Sep 2026) =====
  # MASALAH: klip sintetis (sintetis3 + sintetis5 = 11.809 klip) diulang di SETIAP run t0 selama ±1,5 jam
  # GPU. Komentar lama di blok ini berbunyi "resume per klip → klip yang sudah disaring run lama di volume
  # yang sama tak diulang" — benar, TAPI tiap run memakai volume KLON, jadi resume itu tak pernah terpakai
  # antar-run. Terukur hari ini: gerbang A menyaring 20.809 klip dan gerbang B 22.254 klip, padahal 11.809
  # di antaranya adalah klip yang SAMA PERSIS.
  # PERBAIKAN: nbest disimpan per-sumber dengan kunci (sumber, ckpt). Run berikutnya mengunduh, bukan
  # menghitung ulang. Sekali kerja, dipakai semua run.
  : > $LIT_DATA/manifest/saring_sub.jsonl; : > $LIT_DATA/out/saring_nbest.jsonl
  for SR in $SARING_SUMBER; do
    python3 -c "
import json
rows=[json.loads(l) for l in open('$LIT_DATA/manifest/$TF.jsonl') if l.strip()]
sub=[r for r in rows if r.get('sumber')=='$SR']
open('$LIT_DATA/manifest/_sub_$SR.jsonl','w').writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in sub)
print('  sub $SR', len(sub))" || fail "saring-sub-$SR"
    NS=$(grep -c . $LIT_DATA/manifest/_sub_$SR.jsonl || true)
    [ "${NS:-0}" -ge 1 ] || { say "SARING $SR: 0 klip di manifest ini, dilewati"; continue; }
    KEY=$(printf '%s|%s' "$SR" "$CKPT_SARING" | md5sum | cut -c1-12)
    CACHE="$S3/cache/saring_${SR}_${KEY}.jsonl"
    if lit_s3 cp "$CACHE" "$LIT_DATA/out/_nbest_$SR.jsonl" $REG --only-show-errors 2>/dev/null \
       && [ "$(grep -c . $LIT_DATA/out/_nbest_$SR.jsonl || true)" -ge "$NS" ]; then
      say "SARING $SR: CACHE HIT ($NS klip) — transkripsi-balik DILEWATI"
    else
      say "SARING $SR: transkripsi-balik $NS klip (belum ada di cache)"
      python $JOB/latih/40_nbest.py --ckpt $LIT_DATA/train/saring_ckpt --manifest "$LIT_DATA/manifest/_sub_$SR.jsonl" --out "$LIT_DATA/out/_nbest_$SR.jsonl" --lang Indonesian --beams 1 --samples 0 --batch 16 || fail "saring-nbest-$SR"
      lit_s3 cp "$LIT_DATA/out/_nbest_$SR.jsonl" "$CACHE" $REG --only-show-errors || say "  (cache $SR gagal diunggah — bukan fatal, kerja tetap sah)"
    fi
    cat "$LIT_DATA/out/_nbest_$SR.jsonl" >> $LIT_DATA/out/saring_nbest.jsonl
    cat "$LIT_DATA/manifest/_sub_$SR.jsonl" >> $LIT_DATA/manifest/saring_sub.jsonl
  done
  NSUB=$(grep -c . $LIT_DATA/manifest/saring_sub.jsonl); [ "$NSUB" -ge 1 ] || fail "saring-sub-kosong ($SARING_SUMBER)"
  python $JOB/latih/43_saring_klip.py --nbest $LIT_DATA/out/saring_nbest.jsonl --manifest $LIT_DATA/manifest/saring_sub.jsonl --keluar $LIT_DATA/manifest/saring_lolos.jsonl --ambang "${AMBANG_SARING:-0.35}" --ekor "${EKOR_SARING:-3}" --laporan $LIT_DATA/out/saring_laporan.json || fail saring-klip
  python3 -c "
import json
keep={json.loads(l)['id'] for l in open('$LIT_DATA/manifest/saring_lolos.jsonl') if l.strip()}
rows=[json.loads(l) for l in open('$LIT_DATA/manifest/$TF.jsonl') if l.strip()]
out=[r for r in rows if r.get('sumber') not in '$SARING_SUMBER'.split() or r['id'] in keep]
open('$LIT_DATA/manifest/${TF}_saring.jsonl','w').writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in out)
print('SARING gabungan', len(rows), '->', len(out))" || fail saring-tulis
  TF=${TF}_saring; say "SARING selesai: $(python3 -c "import json; d=json.load(open('$LIT_DATA/out/saring_laporan.json')); print(f\"lolos {d['lolos']}/{d['n']} (ekor {d['buang_karena_ekor']}) CER p50 {d['cer_persentil']['p50']} p90 {d['cer_persentil']['p90']}\")")"
fi
if [ -n "${GANDAKAN:-}" ]; then   # 7 Sep RENCANA-V7 langkah 3: gandakan baris audio ASLI berkata kelas bentuk-cepat — SETELAH batas/EXTRA/saring (satu-satunya perubahan vs pembanding)
  GT="${TF}_g$(echo "$GANDAKAN" | md5sum | cut -c1-6)"
  python3 $JOB/latih/23_gandakan.py --masuk $LIT_DATA/manifest/$TF.jsonl --keluar $LIT_DATA/manifest/$GT.jsonl --spek "$GANDAKAN" --seed "${SEED:-20260827}" | tee -a $LIT_DATA/out/gandakan.log || fail gandakan
  TF=$GT; say "GANDAKAN aktif: TF=$TF"
fi
python - <<'PY' || fail deps-cuda
import torch, transformers, qwen_asr, datasets; assert torch.cuda.is_available(); print('deps ok', torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))
PY
pip freeze > $LIT_DATA/out/freeze-t0.txt
[ -f $LIT_DATA/models/base/.ok ] || { python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-ASR-1.7B', local_dir='$LIT_DATA/models/base')" || fail hf-model; touch $LIT_DATA/models/base/.ok; }
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); if [ "$MEM" -ge 70000 ]; then BS=8; GA=4; else BS=4; GA=8; fi; BS="${BATCH:-$BS}"; GA="${GRAD_ACC:-$GA}"
if [ -n "${EFF_BATCH:-}" ]; then GA=$(( EFF_BATCH / BS )); [ $((BS * GA)) -eq "$EFF_BATCH" ] || fail "eff-batch $EFF_BATCH tak habis dibagi BS $BS"; fi   # 31 Agu: batch efektif konsisten lintas GPU (run b: 128)
EP="${EPOCHS:-$([ "$FOLD" = full ] && echo 2 || echo 1)}"; say "GPU ${MEM}MiB → batch $BS x acc $GA; epochs $EP"
# --- SMOKE: 4 langkah latih + checkpoint waktu + eval 6 klip (semua komponen nyata) ---
say SMOKE; rm -rf "${LIT_DATA:?}"/out_smoke/*; head -32 $LIT_DATA/manifest/$TF.jsonl > $LIT_DATA/out_smoke/train.jsonl
python $JOB/latih/30_sft_qwen.py --model_path $LIT_DATA/models/base --train_file $LIT_DATA/out_smoke/train.jsonl --output_dir $LIT_DATA/out_smoke/train --max_steps 4 --batch_size 2 --grad_acc 1 --save_minutes 0.1 --num_workers 2 --log_steps 1 || fail smoke-train
ls $LIT_DATA/out_smoke/train/checkpoint-*/.complete >/dev/null 2>&1 || fail smoke-ckpt; [ -f $LIT_DATA/out_smoke/train/final/.complete ] || fail smoke-final
python $JOB/latih/eval_dev.py --ckpt $LIT_DATA/out_smoke/train/final --dev_file $LIT_DATA/manifest/$DF.jsonl --tag_dev $JOB/latih/tag_dev.tsv --out $LIT_DATA/out_smoke/eval --limit 6 --langs Indonesian || fail smoke-eval
[ -f $LIT_DATA/out_smoke/eval/eval.json ] || fail smoke-eval-json; say "SMOKE lulus"
rm -rf "${LIT_DATA:?}"/out_smoke/*   # 1 Sep (bedah volume): smoke menulis ±27G (2 ckpt ber-optimizer + final) — dibuang SEBELUM kerja penuh; pernah membuat disk 27G → 0 → load_dataset "Not enough disk space"
# --- KERJA PENUH (resume otomatis dari checkpoint utuh terakhir) ---
say "FULL (disk sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G)"; OUTD=$LIT_DATA/train/fold${FOLD}_$RUNID   # per RUNID: resume hanya dalam run yang sama, run baru tidak memungut checkpoint kode lama
if [ -n "${RESUME_S3:-}${RESUME_DARI:-}" ] && { [ -z "${BATCH:-}" ] || [ -z "${GRAD_ACC:-}" ]; }; then fail "resume-lintas-mesin tanpa BATCH/GRAD_ACC dipaku (pelajaran insiden NaN 31 Agu)"; fi
[ "${RESUME_S3:-}" = wipe ] && { say "RESUME_S3=wipe: buang $OUTD (checkpoint lokal teracuni NaN insiden 11:00)"; rm -rf "${OUTD:?}"; }
if [ -n "${RESUME_S3:-}" ] && [ ! -f "$OUTD/.resume_s3_utuh" ]; then   # 31 Agu: sync SELALU diulang sampai utuh (gusuran saat tarik = tarikan setengah; sync idempoten melengkapinya)
  SRCCKPT="$S3/$NAME/${RESUME_DARI:-$RUNID}/ckpt"
  say "RESUME_S3: sync checkpoint dari $SRCCKPT"; mkdir -p $OUTD
  lit_s3 sync "$SRCCKPT" $OUTD $REG --only-show-errors || fail resume-s3-sync
  ls $OUTD/checkpoint-*/.complete >/dev/null 2>&1 || fail resume-s3-tanpa-complete
  NS3=$(lit_s3 ls "$SRCCKPT/" --recursive $REG | wc -l); NLOK=$(find $OUTD -type f | grep -vc resume_s3_utuh)
  [ "$NLOK" -ge "$NS3" ] || fail "resume-s3-kurang lokal=$NLOK s3=$NS3"
  touch "$OUTD/.resume_s3_utuh"; say "RESUME_S3: utuh $NLOK berkas; $(ls -d $OUTD/checkpoint-* | tail -1) siap"
fi
python $JOB/latih/30_sft_qwen.py --model_path $LIT_DATA/models/base --train_file $LIT_DATA/manifest/$TF.jsonl --output_dir $OUTD --epochs $EP --batch_size $BS --grad_acc $GA --lr "${LR:-2e-5}" --warmup_ratio 0.05 --kl_alpha0 "${KL0:-0.5}" --kl_alpha_end 0.0 --seed "${SEED:-20260827}" --save_minutes 4.5 --save_total_limit 2 --num_workers 6 --log_steps 20 $BOBOT_ARGS $LID_ARGS 2>&1 | tee -a $LIT_DATA/out/train_fold$FOLD.log; [ ${PIPESTATUS[0]} -eq 0 ] || fail train-rc
[ -f $OUTD/final/.complete ] || fail final-missing; cp $OUTD/train_info.json $LIT_DATA/out/train_info_fold$FOLD.json
say EVAL; python $JOB/latih/eval_dev.py --ckpt $OUTD/final --dev_file $LIT_DATA/manifest/$DF.jsonl --tag_dev $JOB/latih/tag_dev.tsv --out $LIT_DATA/out/eval_fold${FOLD}_$RUNID --langs Indonesian,None 2>&1 | tee -a $LIT_DATA/out/eval_fold${FOLD}_$RUNID.log; [ ${PIPESTATUS[0]} -eq 0 ] || fail eval-rc
[ -f $LIT_DATA/out/eval_fold${FOLD}_$RUNID/eval.json ] || fail eval-json
if [ "$FOLD" = nodevval ]; then say "EVAL val441 (Jember sesi val, tak dilatih)"; python $JOB/latih/eval_dev.py --ckpt $OUTD/final --dev_file $LIT_DATA/manifest/val441.jsonl --tag_dev $JOB/latih/tag_dev.tsv --out $LIT_DATA/out/evalval_fold${FOLD}_$RUNID --langs Indonesian --batch 16 || fail eval-val; [ -f $LIT_DATA/out/evalval_fold${FOLD}_$RUNID/eval.json ] || fail evalval-json; fi
say "sync model final ke S3"; lit_s3 sync $OUTD/final "$OUTS3/final_fold$FOLD" $REG --only-show-errors || fail s3-model
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-sync
W=$(python -c "import json;d=json.load(open('$LIT_DATA/out/eval_fold${FOLD}_$RUNID/eval.json'))['hasil'];print(' '.join(f'{k}={v[\"wer\"]}' for k,v in d.items()))")
echo "n=$(grep -c . $LIT_DATA/manifest/$DF.jsonl) fold=$FOLD wer $W runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/T0_VARIAN0_DONE-$RUNID" $REG || fail s3-marker
say "DONE fold=$FOLD n=$(grep -c . $LIT_DATA/manifest/$DF.jsonl) $W"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
