#!/bin/bash
# T0 — VARIAN 0: SFT Qwen3-ASR-1.7B pada data ASLI ternormalisasi + KL distillation ke base, augmentasi, checkpoint ≤4,5 mnt (resume otomatis), lalu eval fold dev.
# Env: FOLD=A|B|full (default A), EPOCHS (default 1 utk fold, 2 utk full), LR (default 2e-5), BATCH/GRAD_ACC (default per-GPU), EXTRA (sumber latih tambahan dari S3 raw, mis. tts_jateng). Marker: T0_VARIAN0_DONE/FAIL-<RUNID>. Butuh /data/manifest dari d1_prep (disk data sama).
# HIPOTESIS (ditulis sebelum jalan, 27 Agu): data asli benar-jenis + KL → kata Jawa/dialek ≤40 % (base 50 %), kata Indonesia ≤10 % (base 8,9 %), WER fold ≈0,22 (base 0,2526).
# DOKCEK (27 Agu 2026): qwen-asr 0.0.6 Qwen3ASRModel.from_pretrained(path, dtype, device_map=None).model/.processor (skrip SFT resmi); transformers 4.57.6 Trainer: resume_from_checkpoint
#  memulihkan optimizer/scheduler/RNG/global_step; group_by_length + length_column_name; TrainerCallback.on_save/on_step_end (control.should_save). torch 2.11 cu128 wheel resmi.
#  Model dasar HF Qwen/Qwen3-ASR-1.7B (Apache-2.0) via huggingface_hub.snapshot_download. Format target 'language X<asr_text>TEKS' (qwen_asr _build_text_prompt).
set -u
RUNID="${RUNID:?RUNID wajib}"; FOLD="${FOLD:-A}"; NAME=t0_varian0; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 fold=$FOLD runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/T0_VARIAN0_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
if mountpoint -q /data || { [ -d /data ] && touch /data/.tulis_ok 2>/dev/null; }; then DEV=""; echo "/data sudah termuat (volume container) — lewati mount"; elif [ -e /dev/disk/by-id/google-data ]; then DEV=/dev/disk/by-id/google-data; else
  ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done; fi
[ -n "$DEV" ] || [ -f /data/.tulis_ok ] || fail no-data-disk; mkdir -p /data; [ -f /data/.tulis_ok ] || mountpoint -q /data || mount "$DEV" /data || fail mount
# BERSIH-CKPT (28 Agu, volume penuh): hapus checkpoint-* dari run yang sudah punya final/.complete (final dipertahankan); juga out_smoke lama
for d in /data/train/*/; do [ -f "$d/final/.complete" ] && rm -rf "$d"/checkpoint-* ; done 2>/dev/null
for d in /data/train/*/; do case "$d" in *"$RUNID"*) : ;; *) [ -f "$d/final/.complete" ] || { echo "buang train yatim tanpa final: $d"; rm -rf "$d"; } ;; esac; done 2>/dev/null   # 31 Agu: bangkai ckpt run gagal memenuhi disk (insiden 112727 os error 28)
if [ -n "${HAPUS_DIRS:-}" ]; then for d in $HAPUS_DIRS; do echo "hapus (env HAPUS_DIRS): /data/train/$d"; rm -rf "/data/train/$d"; done; fi   # 31 Agu: bebaskan ruang eksplisit (insiden disk 224355)
# 1 Sep (insiden mesin bisu 00:42): mesin mati mendadak meninggalkan cache datasets setengah-jadi → load_dataset menolak "Not enough disk space: Unknown size" padahal 27G bebas
[ "${CACHE_SEGAR:-1}" != 0 ] && { echo "CACHE_SEGAR: buang /data/hf/datasets (default ON — cache setengah-jadi pasca mati mendadak menipu load_dataset; rebuild cuma ±7 dtk)"; rm -rf /data/hf/datasets; }
if [ -n "${PRUNE_CKPT:-}" ]; then   # sisakan HANYA checkpoint utuh terbaru run ini (resume butuh 1; sisanya 12,2G/buah)
  PD=/data/train/fold${FOLD}_$RUNID; KEEP=""
  for c in $(ls -d $PD/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do [ -f "$c/.complete" ] && KEEP="$c"; done
  for c in $PD/checkpoint-*; do [ -d "$c" ] && [ "$c" != "$KEEP" ] && { echo "PRUNE_CKPT buang: $c"; rm -rf "$c"; }; done 2>/dev/null
  echo "PRUNE_CKPT sisa: ${KEEP:-tidak-ada}"
fi
rm -rf /data/out_smoke/* 2>/dev/null; df -h /data | tail -1
mkdir -p /data/out /data/out_smoke /data/train /data/models; rm -rf /data/out/eval_fold* /data/out/train_*.log /data/out/eval_*.log   # bersihkan hasil run lain (bug 28 Agu: eval resumable memungut hyp lama)
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge "${DISK_MIN:-25}" ] || fail=disk fail "disk /data ${AVAIL}G<${DISK_MIN:-25}G"   # 1 Sep: DISK_MIN utk resume run yg checkpoint-nya (2x12,2G) sah menghuni volume
TF=train_fold$FOLD; DF=dev_fold$FOLD; [ "$FOLD" = full ] && { TF=train_full; DF=dev_all; }   # full = semua dev (uji dev_all = sanity, bukan gerbang)
[ "$FOLD" = nodev ] && { TF=train_nodev; DF=dev_all; grep -v '"sumber": "dev"' /data/manifest/train_full.jsonl > /data/manifest/train_nodev.jsonl; NR=$(( $(grep -c . /data/manifest/train_full.jsonl) - $(grep -c . /data/manifest/train_nodev.jsonl) )); [ "$NR" -ge 372 ] && [ "$NR" -le 3720 ] && [ $((NR % 372)) = 0 ] && [ "$(grep -c '"sumber": "dev"' /data/manifest/train_nodev.jsonl)" = 0 ] || fail "nodev-filter $NR"; say "nodev: $NR baris dev dibuang"; }   # nodev = TANPA dev sama sekali → uji dev_all 372 = protokol pengukuran v1 (28 Agu, permintaan user)
WEIGHTS="${WEIGHTS:-}"; WTAG=""; [ -n "$WEIGHTS" ] && WTAG="_w$(echo "$WEIGHTS" | tr -dc 'a-z0-9')"
if [ "$FOLD" = nodevval ] || [ -n "$WEIGHTS" ]; then   # 28 Agu: alat ukur ganda (dev_all + val441 tak dilatih) dan/atau bobot sumber (22_bangun_latih)
  [ "$FOLD" = nodevval ] && DF=dev_all; TF=train_${FOLD}${WTAG}
  python3 /root/job/latih/22_bangun_latih.py --fold $FOLD --weights "$WEIGHTS" --out /data/manifest/$TF.jsonl --val /data/manifest/val441.jsonl || fail bangun-manifest
fi
# 9 Sep: blok WEIGHTS dipindah ke ATAS blok BATASI — sebelumnya WEIGHTS membangun ulang TF dari train_full SETELAH BATASI, sehingga pembatasan cv_id hilang
# (bila keduanya dipakai bersama). Kini BATASI membaca $TF hasil WEIGHTS.
# 6 Sep 19:40 (G3 ditolak: cv_id penuh → id +0,27): BATASI_SUMBER=cv_id BATASI_IDS=raw/cv_id_v5_ids.txt → baris sumber itu dipertahankan HANYA bila id ada
# di daftar (kembali ke komposisi fondasi-C tanpa membangun ulang volume). Gerbang: semua id daftar harus ditemukan.
if [ -n "${BATASI_SUMBER:-}" ]; then
  [ -n "${BATASI_IDS:-}" ] || fail batasi-tanpa-ids
  aws s3 cp "$S3/$BATASI_IDS" /data/manifest/batasi_ids.txt $REG --only-show-errors || fail batasi-unduh
  python3 - "$TF" "$BATASI_SUMBER" <<'PY' || fail batasi-saring
import json, sys
tf, sb = sys.argv[1], sys.argv[2]
ids = {l.strip() for l in open('/data/manifest/batasi_ids.txt') if l.strip()}
rows = [json.loads(l) for l in open(f'/data/manifest/{tf}.jsonl') if l.strip()]
out = [r for r in rows if r.get('sumber') != sb or r['id'] in ids]
ada = {r['id'] for r in out if r.get('sumber') == sb}
assert ids <= ada, ('id daftar tidak ditemukan di manifest', len(ids - ada), sorted(ids - ada)[:3])
open(f'/data/manifest/{tf}_batas.jsonl', 'w').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in out)
print(f'BATASI {sb}: {len(rows)} -> {len(out)} baris ({sum(r.get("sumber")==sb for r in rows)} -> {len(ada)} {sb}; daftar {len(ids)})')
PY
  TF=${TF}_batas
fi
[ -f /data/manifest/$TF.jsonl ] || fail "manifest $TF belum ada (jalankan d1_prep)"
# 9 Sep 22:12 (R-C label verbatim): RELABEL=raw/relabel_x.jsonl → baris manifest dasar dgn id di berkas itu diganti ref/text-nya (ref_baru). Gerbang: semua id ketemu, ≥100 baris berubah.
if [ -n "${RELABEL:-}" ]; then
  aws s3 cp "$S3/$RELABEL" /data/manifest/relabel.jsonl $REG --only-show-errors || fail relabel-unduh
  python3 - "/data/manifest/$TF.jsonl" /data/manifest/relabel.jsonl <<'PY' || fail relabel-terap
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
  cp /data/manifest/$TF.jsonl.relabel /data/manifest/${TF}_relabel.jsonl; TF=${TF}_relabel
fi
EXTRA="${EXTRA:-}"; EXTRA="${EXTRA//__/ }"   # '__' = spasi (env peluncur tak bisa membawa spasi dlm nilai). 31 Agu: sumber latih tambahan (tts_jateng) — wav tar + jsonl dari S3 raw, verifikasi isi, gabung aman-restart (cp lalu append, tak menyentuh manifest dasar)
# 5 Sep: EXTRA boleh BEBERAPA nama dipisah spasi (mis. "jatengsin2 tts_bojonegoro"); tiap nama lewat gerbang yang sama, digabung berurutan. Min baris per EXTRA 1000 (dataset MDC 1.253–4.248).
for EX in $EXTRA; do
  if [ ! -f /data/raw/.${EX}.ok ]; then
    mkdir -p /data/raw /data/wav
    aws s3 cp "$S3/raw/${EX}_wav.tar" /data/raw/${EX}_wav.tar $REG --only-show-errors || fail "extra-s3-$EX"
    if [ "$EX" = tts_jateng ]; then sha256sum /data/raw/${EX}_wav.tar | grep -q "^4824af0f22cd51f7" || fail extra-sha; fi
    rm -rf /data/raw/x_$EX /data/wav/$EX; mkdir -p /data/raw/x_$EX
    tar -xf /data/raw/${EX}_wav.tar -C /data/raw/x_$EX || fail "extra-untar-$EX"
    mv /data/raw/x_$EX/wav_$EX /data/wav/$EX || fail "extra-mv-$EX"
    rm -rf /data/raw/${EX}_wav.tar /data/raw/x_$EX; touch /data/raw/.${EX}.ok
  fi
  EXTRA=$EX   # utk blok gerbang di bawah (variabel lama)
  aws s3 cp "$S3/raw/${EXTRA}_train.jsonl" /data/manifest/${EXTRA}_train.jsonl $REG --only-show-errors || fail "extra-jsonl-$EX"
  # 9 Sep 22:05 (R-B dosis 1:1): IDS_<nama>=raw/daftar.txt → baris EXTRA itu dipertahankan HANYA bila id ada di daftar (gerbang: semua id daftar ditemukan).
  IDSVAR="IDS_${EX}"; IDSKEY="${!IDSVAR:-}"
  if [ -n "$IDSKEY" ]; then
    aws s3 cp "$S3/$IDSKEY" /data/manifest/ids_${EX}.txt $REG --only-show-errors || fail "ids-unduh-$EX"
    python3 - "/data/manifest/${EXTRA}_train.jsonl" "/data/manifest/ids_${EX}.txt" <<'PY' || fail "ids-saring-$EX"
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
    python3 - "/data/manifest/${EXTRA}_train.jsonl" <<'PY' || fail "peta-diakritik-$EX"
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
  NX=$(grep -c . /data/manifest/${EXTRA}_train.jsonl); NW=$(ls /data/wav/$EXTRA | wc -l)
  [ "$NX" -ge 1000 ] && [ "$NW" -ge "$NX" ] || fail "extra-count-$EX jsonl=$NX wav=$NW"
  if grep -q '"sumber": "dev"' /data/manifest/${EXTRA}_train.jsonl; then fail extra-dev-bocor; fi
  # 5 Sep: gerbang skema utk SEMUA baris (insiden RUNID 081602: baris sintetis2 tanpa 'duration' lolos karena hanya head -1 dicek → crash pelatih di menit 15, ~$0,5)
  python3 -c "
import json,sys,os,random
rows=[json.loads(l) for l in open('/data/manifest/${EXTRA}_train.jsonl') if l.strip()]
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
  cp /data/manifest/$TF.jsonl /data/manifest/${TF}_$EXTRA.jsonl && cat /data/manifest/${EXTRA}_train.jsonl >> /data/manifest/${TF}_$EXTRA.jsonl || fail extra-gabung
  TF=${TF}_$EXTRA; say "EXTRA $EXTRA: +$NX baris (wav $NW)"
done
say "fold=$FOLD disk $DEV sisa ${AVAIL}G; latih $(grep -c . /data/manifest/$TF.jsonl) baris"
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &   # 6 Sep aturan user: volume selalu dipantau
SYNC=$!
# --- deps (cache di volume) ---
say deps; export DEBIAN_FRONTEND=noninteractive; { apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y ffmpeg python3-venv python3-dev build-essential >/dev/null 2>&1; }; ls /usr/include/python3*/Python.h >/dev/null 2>&1 || fail "python3-dev (Python.h) tak ada"   # 15 Sep: K1 praterbang (triton/torch.compile butuh Python.h)
nvidia-smi -L || fail deps-gpu
# 6 Sep: varian Confidential Computing (RTXPRO .CC) → CUDA "Error 802: system not yet initialized" sampai GPU diset siap (DOKCEK NVIDIA CC:
#  `nvidia-smi conf-compute -srs 1` = set ready state). Tanpa CC perintah ini gagal diam-diam (|| true). Bukti: FAIL saring-nbest 15:23 di 8d491caf.
if nvidia-smi conf-compute -q 2>/dev/null | grep -qiE "CC status.*ON|Confidential Compute.*ON"; then nvidia-smi conf-compute -srs 1 >/dev/null 2>&1 && say "CC: GPU diset ready" || say "CC: srs gagal (lanjut, biar torch yang memutus)"; fi
if [ ! -f /data/venv_train/.ok ]; then
  python3 -m venv /data/venv_train && /data/venv_train/bin/pip install -q --upgrade pip && \
  /data/venv_train/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  /data/venv_train/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" "datasets" "accelerate" "librosa" "soundfile" "numpy" "huggingface_hub" || fail pip
  touch /data/venv_train/.ok
fi
export PATH=/data/venv_train/bin:$PATH; export HF_HOME=/data/hf; export TOKENIZERS_PARALLELISM=false
# 5 Sep (usul user "mungkin kita perlu menyaring semua klipnya"): SARING klip TTS lewat transkripsi-balik model fondasi SEBELUM latih.
# Env: SARING_SUMBER=sintetis3 (nilai kolom 'sumber' yang disaring), CKPT_SARING=s3://.../final_foldnodev (model penyaring), AMBANG_SARING (0,35), EKOR_SARING (3).
# 14 Sep (tuas #3 weighted CE, arXiv 2409.16954): BOBOT_KELAS="jv=2.0,unk=2.0,both=1.5" → 30_sft_qwen --bobot_kelas + leksikon korpus job.tgz; kosong = perilaku lama persis
BOBOT_KELAS="${BOBOT_KELAS:-}"; BOBOT_ARGS=""
[ -n "$BOBOT_KELAS" ] && BOBOT_ARGS="--bobot_kelas $BOBOT_KELAS --leksikon_id /root/job/manifest/cv_id.jsonl --leksikon_jv /root/job/manifest/slr35.jsonl,/root/job/manifest/slr41.jsonl,/root/job/manifest/cv_jv.jsonl"   # jember TIDAK jadi leksikon jv (campur Indonesia → semua 'both')
# 15 Sep (tuas #4 LID inline, survei 2507.07741): LID_TAG=segmen → 30_sft_qwen --lid_tag segmen + leksikon (target berpenanda [jv]/[id]; eval_dev membuang tag); kosong = perilaku lama persis
LID_TAG="${LID_TAG:-}"; LID_ARGS=""
[ -n "$LID_TAG" ] && LID_ARGS="--lid_tag $LID_TAG --leksikon_id /root/job/manifest/cv_id.jsonl --leksikon_jv /root/job/manifest/slr35.jsonl,/root/job/manifest/slr41.jsonl,/root/job/manifest/cv_jv.jsonl"
SARING_SUMBER="${SARING_SUMBER:-}"; SARING_SUMBER="${SARING_SUMBER//__/ }"   # 6 Sep: boleh beberapa sumber dipisah '__' (mis. sintetis3__sintetis4); nbest resume per klip → klip yang sudah disaring run lama di volume yang sama tak diulang
if [ -n "${SARING_SUMBER:-}" ]; then
  [ -n "${CKPT_SARING:-}" ] || fail saring-tanpa-ckpt
  if [ ! -f /data/train/saring_ckpt/.ok ]; then   # 8 Sep 21:30 (g6b FAIL saring-ckpt: IncompleteRead transien dari B2) → coba 4× dgn jeda, baru gagal-nyaring
    mkdir -p /data/train/saring_ckpt; OKS=0
    for u in 1 2 3 4; do aws s3 sync "$CKPT_SARING" /data/train/saring_ckpt $REG --only-show-errors && [ -f /data/train/saring_ckpt/model.safetensors ] && { OKS=1; break; }; say "unduh saring_ckpt gagal (percobaan $u) — ulang 30 dtk"; sleep 30; done
    [ "$OKS" = 1 ] && touch /data/train/saring_ckpt/.ok || fail saring-ckpt
  fi
  # ===== CACHE SARING PER-SUMBER DI B2 (12 Sep 2026) =====
  # MASALAH: klip sintetis (sintetis3 + sintetis5 = 11.809 klip) diulang di SETIAP run t0 selama ±1,5 jam
  # GPU. Komentar lama di blok ini berbunyi "resume per klip → klip yang sudah disaring run lama di volume
  # yang sama tak diulang" — benar, TAPI tiap run memakai volume KLON, jadi resume itu tak pernah terpakai
  # antar-run. Terukur hari ini: gerbang A menyaring 20.809 klip dan gerbang B 22.254 klip, padahal 11.809
  # di antaranya adalah klip yang SAMA PERSIS.
  # PERBAIKAN: nbest disimpan per-sumber dengan kunci (sumber, ckpt). Run berikutnya mengunduh, bukan
  # menghitung ulang. Sekali kerja, dipakai semua run.
  : > /data/manifest/saring_sub.jsonl; : > /data/out/saring_nbest.jsonl
  for SR in $SARING_SUMBER; do
    python3 -c "
import json
rows=[json.loads(l) for l in open('/data/manifest/$TF.jsonl') if l.strip()]
sub=[r for r in rows if r.get('sumber')=='$SR']
open('/data/manifest/_sub_$SR.jsonl','w').writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in sub)
print('  sub $SR', len(sub))" || fail "saring-sub-$SR"
    NS=$(grep -c . /data/manifest/_sub_$SR.jsonl || true)
    [ "${NS:-0}" -ge 1 ] || { say "SARING $SR: 0 klip di manifest ini, dilewati"; continue; }
    KEY=$(printf '%s|%s' "$SR" "$CKPT_SARING" | md5sum | cut -c1-12)
    CACHE="$S3/cache/saring_${SR}_${KEY}.jsonl"
    if aws s3 cp "$CACHE" "/data/out/_nbest_$SR.jsonl" $REG --only-show-errors 2>/dev/null \
       && [ "$(grep -c . /data/out/_nbest_$SR.jsonl || true)" -ge "$NS" ]; then
      say "SARING $SR: CACHE HIT ($NS klip) — transkripsi-balik DILEWATI"
    else
      say "SARING $SR: transkripsi-balik $NS klip (belum ada di cache)"
      python /root/job/latih/40_nbest.py --ckpt /data/train/saring_ckpt --manifest "/data/manifest/_sub_$SR.jsonl" --out "/data/out/_nbest_$SR.jsonl" --lang Indonesian --beams 1 --samples 0 --batch 16 || fail "saring-nbest-$SR"
      aws s3 cp "/data/out/_nbest_$SR.jsonl" "$CACHE" $REG --only-show-errors || say "  (cache $SR gagal diunggah — bukan fatal, kerja tetap sah)"
    fi
    cat "/data/out/_nbest_$SR.jsonl" >> /data/out/saring_nbest.jsonl
    cat "/data/manifest/_sub_$SR.jsonl" >> /data/manifest/saring_sub.jsonl
  done
  NSUB=$(grep -c . /data/manifest/saring_sub.jsonl); [ "$NSUB" -ge 1 ] || fail "saring-sub-kosong ($SARING_SUMBER)"
  python /root/job/latih/43_saring_klip.py --nbest /data/out/saring_nbest.jsonl --manifest /data/manifest/saring_sub.jsonl --keluar /data/manifest/saring_lolos.jsonl --ambang "${AMBANG_SARING:-0.35}" --ekor "${EKOR_SARING:-3}" --laporan /data/out/saring_laporan.json || fail saring-klip
  python3 -c "
import json
keep={json.loads(l)['id'] for l in open('/data/manifest/saring_lolos.jsonl') if l.strip()}
rows=[json.loads(l) for l in open('/data/manifest/$TF.jsonl') if l.strip()]
out=[r for r in rows if r.get('sumber') not in '$SARING_SUMBER'.split() or r['id'] in keep]
open('/data/manifest/${TF}_saring.jsonl','w').writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in out)
print('SARING gabungan', len(rows), '->', len(out))" || fail saring-tulis
  TF=${TF}_saring; say "SARING selesai: $(python3 -c "import json; d=json.load(open('/data/out/saring_laporan.json')); print(f\"lolos {d['lolos']}/{d['n']} (ekor {d['buang_karena_ekor']}) CER p50 {d['cer_persentil']['p50']} p90 {d['cer_persentil']['p90']}\")")"
fi
if [ -n "${GANDAKAN:-}" ]; then   # 7 Sep RENCANA-V7 langkah 3: gandakan baris audio ASLI berkata kelas bentuk-cepat — SETELAH batas/EXTRA/saring (satu-satunya perubahan vs pembanding)
  GT="${TF}_g$(echo "$GANDAKAN" | md5sum | cut -c1-6)"
  python3 /root/job/latih/23_gandakan.py --masuk /data/manifest/$TF.jsonl --keluar /data/manifest/$GT.jsonl --spek "$GANDAKAN" --seed "${SEED:-20260827}" | tee -a /data/out/gandakan.log || fail gandakan
  TF=$GT; say "GANDAKAN aktif: TF=$TF"
fi
python - <<'PY' || fail deps-cuda
import torch, transformers, qwen_asr, datasets; assert torch.cuda.is_available(); print('deps ok', torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))
PY
pip freeze > /data/out/freeze-t0.txt
[ -f /data/models/base/.ok ] || { python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-ASR-1.7B', local_dir='/data/models/base')" || fail hf-model; touch /data/models/base/.ok; }
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); if [ "$MEM" -ge 70000 ]; then BS=8; GA=4; else BS=4; GA=8; fi; BS="${BATCH:-$BS}"; GA="${GRAD_ACC:-$GA}"
if [ -n "${EFF_BATCH:-}" ]; then GA=$(( EFF_BATCH / BS )); [ $((BS * GA)) -eq "$EFF_BATCH" ] || fail "eff-batch $EFF_BATCH tak habis dibagi BS $BS"; fi   # 31 Agu: batch efektif konsisten lintas GPU (run b: 128)
EP="${EPOCHS:-$([ "$FOLD" = full ] && echo 2 || echo 1)}"; say "GPU ${MEM}MiB → batch $BS x acc $GA; epochs $EP"
# --- SMOKE: 4 langkah latih + checkpoint waktu + eval 6 klip (semua komponen nyata) ---
say SMOKE; rm -rf /data/out_smoke/*; head -32 /data/manifest/$TF.jsonl > /data/out_smoke/train.jsonl
python /root/job/latih/30_sft_qwen.py --model_path /data/models/base --train_file /data/out_smoke/train.jsonl --output_dir /data/out_smoke/train --max_steps 4 --batch_size 2 --grad_acc 1 --save_minutes 0.1 --num_workers 2 --log_steps 1 || fail smoke-train
ls /data/out_smoke/train/checkpoint-*/.complete >/dev/null 2>&1 || fail smoke-ckpt; [ -f /data/out_smoke/train/final/.complete ] || fail smoke-final
python /root/job/latih/eval_dev.py --ckpt /data/out_smoke/train/final --dev_file /data/manifest/$DF.jsonl --tag_dev /root/job/latih/tag_dev.tsv --out /data/out_smoke/eval --limit 6 --langs Indonesian || fail smoke-eval
[ -f /data/out_smoke/eval/eval.json ] || fail smoke-eval-json; say "SMOKE lulus"
rm -rf /data/out_smoke/*   # 1 Sep (bedah volume): smoke menulis ±27G (2 ckpt ber-optimizer + final) — dibuang SEBELUM kerja penuh; pernah membuat disk 27G → 0 → load_dataset "Not enough disk space"
# --- KERJA PENUH (resume otomatis dari checkpoint utuh terakhir) ---
say "FULL (disk sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G)"; OUTD=/data/train/fold${FOLD}_$RUNID   # per RUNID: resume hanya dalam run yang sama, run baru tidak memungut checkpoint kode lama
if [ -n "${RESUME_S3:-}${RESUME_DARI:-}" ] && { [ -z "${BATCH:-}" ] || [ -z "${GRAD_ACC:-}" ]; }; then fail "resume-lintas-mesin tanpa BATCH/GRAD_ACC dipaku (pelajaran insiden NaN 31 Agu)"; fi
[ "${RESUME_S3:-}" = wipe ] && { say "RESUME_S3=wipe: buang $OUTD (checkpoint lokal teracuni NaN insiden 11:00)"; rm -rf "$OUTD"; }
if [ -n "${RESUME_S3:-}" ] && [ ! -f "$OUTD/.resume_s3_utuh" ]; then   # 31 Agu: sync SELALU diulang sampai utuh (gusuran saat tarik = tarikan setengah; sync idempoten melengkapinya)
  SRCCKPT="$S3/$NAME/${RESUME_DARI:-$RUNID}/ckpt"
  say "RESUME_S3: sync checkpoint dari $SRCCKPT"; mkdir -p $OUTD
  aws s3 sync "$SRCCKPT" $OUTD $REG --only-show-errors || fail resume-s3-sync
  ls $OUTD/checkpoint-*/.complete >/dev/null 2>&1 || fail resume-s3-tanpa-complete
  NS3=$(aws s3 ls "$SRCCKPT/" --recursive $REG | wc -l); NLOK=$(find $OUTD -type f | grep -vc resume_s3_utuh)
  [ "$NLOK" -ge "$NS3" ] || fail "resume-s3-kurang lokal=$NLOK s3=$NS3"
  touch "$OUTD/.resume_s3_utuh"; say "RESUME_S3: utuh $NLOK berkas; $(ls -d $OUTD/checkpoint-* | tail -1) siap"
fi
python /root/job/latih/30_sft_qwen.py --model_path /data/models/base --train_file /data/manifest/$TF.jsonl --output_dir $OUTD --epochs $EP --batch_size $BS --grad_acc $GA --lr "${LR:-2e-5}" --warmup_ratio 0.05 --kl_alpha0 "${KL0:-0.5}" --kl_alpha_end 0.0 --seed "${SEED:-20260827}" --save_minutes 4.5 --save_total_limit 2 --num_workers 6 --log_steps 20 $BOBOT_ARGS $LID_ARGS 2>&1 | tee -a /data/out/train_fold$FOLD.log; [ ${PIPESTATUS[0]} -eq 0 ] || fail train-rc
[ -f $OUTD/final/.complete ] || fail final-missing; cp $OUTD/train_info.json /data/out/train_info_fold$FOLD.json
say EVAL; python /root/job/latih/eval_dev.py --ckpt $OUTD/final --dev_file /data/manifest/$DF.jsonl --tag_dev /root/job/latih/tag_dev.tsv --out /data/out/eval_fold${FOLD}_$RUNID --langs Indonesian,None 2>&1 | tee -a /data/out/eval_fold${FOLD}_$RUNID.log; [ ${PIPESTATUS[0]} -eq 0 ] || fail eval-rc
[ -f /data/out/eval_fold${FOLD}_$RUNID/eval.json ] || fail eval-json
if [ "$FOLD" = nodevval ]; then say "EVAL val441 (Jember sesi val, tak dilatih)"; python /root/job/latih/eval_dev.py --ckpt $OUTD/final --dev_file /data/manifest/val441.jsonl --tag_dev /root/job/latih/tag_dev.tsv --out /data/out/evalval_fold${FOLD}_$RUNID --langs Indonesian --batch 16 || fail eval-val; [ -f /data/out/evalval_fold${FOLD}_$RUNID/eval.json ] || fail evalval-json; fi
say "sync model final ke S3"; aws s3 sync $OUTD/final "$OUTS3/final_fold$FOLD" $REG --only-show-errors || fail s3-model
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-sync
W=$(python -c "import json;d=json.load(open('/data/out/eval_fold${FOLD}_$RUNID/eval.json'))['hasil'];print(' '.join(f'{k}={v[\"wer\"]}' for k,v in d.items()))")
echo "n=$(grep -c . /data/manifest/$DF.jsonl) fold=$FOLD wer $W runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/T0_VARIAN0_DONE-$RUNID" $REG || fail s3-marker
say "DONE fold=$FOLD n=$(grep -c . /data/manifest/$DF.jsonl) $W"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
