#!/bin/bash
# COHEREFT-ES (1 Okt ±16:20 WIB; user "cari model beda keluarga, uji beberapa") — Cohere Transcribe 03-2026 (2B AED, Apache-2.0) FINE-TUNE PENUH di Bangor non-VAL + DS-3
#   (data = resep Whisper-FT v12: bangun_whisper.py jendela 2–28 dtk + sintetis 1130sb) → dekode dev155 + lengan k4/k8/k18 (pemotong paket ≤28 dtk) per checkpoint CEK.
# HIPOTESIS (SEBELUM latih): ZS 1450z3 dev +pasca 27,53 (A 34,94 · B 16,26) ⇒ FT sendiri ≤ 13 (pola Whisper ZS ±29 → FT ±10–11); > 15 ⇒ resep gagal, tutup.
#   Vonis kolam = harness/ganti_whisperft.py blok K6 (pra-daftar JURNAL 14:50: bobot silang {0,06·0,10·0,14}, gerbang biasa) — job ini HANYA hyp.
# DOKCEK: latih_cohere.py (baru; prompt dari processor NATIVE, loss hanya target, gerbang loss awal < 4, smoke 2 langkah dulu) · dekode_zs3.py = probe 1450z3 (lulus) + --mp ·
#   bangun_whisper.py/ujaran.tsv = SALINAN whisperft_es (v12) · bangun_unit*.py = SALINAN zsbaru3_es · bobot = mirror evewashere (sha256 model.safetensors DIGERBANG = resmi CohereLabs).
#   venv torch 2.11 cu128 + transformers 5.8.1 (Cohere native; FA2 ditolak model ⇒ sdpa, dilaporkan ke user 1 Okt).
# 1 Okt ±19:45 WIB — MODE CSZS (env CSZS_N>0; user: "mungkin berguna meskipun sintesis"): + N ujaran CSZS es-en (ky552/cszs_es_en, MIT, campur-kode SINTETIS ICASSP 2024;
#   kolom correct_* saja; acak benih tetap dari 6 shard) ke data latih; resep lain = 1705cf PERSIS. HIPOTESIS (SEBELUM latih): data campur-kode tambahan (teks baru, 65 % kalimat
#   memuat ES+EN) memperbaiki Cohere-FT di galat yang TAK ditutup keluarga lain ⇒ vonis K6 (gerbang sama) LOLOS; pembanding = 1705cf (dev 9,13 · kolam −0,04 · k18 +0,06).
# Env: RUNID, CSZS_N (0), LANGKAH (600), SIMPAN (200), CEK ("400,600"), SYN_RUNS (20260924T1130sb), LR (1e-5). RESUME: latih lanjut dari langkah_* + optim.pt; dekode skip-done per id.
# Marker COHEREFT_ES_DONE (n=) / COHEREFT_ES_FAIL (alasan=).
set -u -o pipefail
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; NAME=cohereft_es; S3=$LIT_STORE/lomba/es; S3L=$LIT_STORE/lomba
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME/$RUNID; W=$LIT_DATA/coh; VC=$LIT_DATA/venv_coh; MD=$LIT_DATA/models/cohere; P8=$S3/v2/panjang8_es
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
LANGKAH="${LANGKAH:-600}"; SIMPAN="${SIMPAN:-200}"; CEK="${CEK:-400,600}"; LR="${LR:-1e-5}"; SHA_RESMI=987bd3e141c7bfdb5a78f5db11397ee7737308357e6cc0a3f36a4979b158137a
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/COHEREFT_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=$LIT_DATA/hf PYTORCH_ALLOC_CONF=expandable_segments:True
lit_s3 ls "$MARK/COHEREFT_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
source "$JOB/lib_job.sh" || fail lib-job
mkdir -p $OUT $W; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) langkah=$LANGKAH simpan=$SIMPAN cek=$CEK lr=$LR"
lj_disk_gate 100 "venv 10 + model 4 + bobot 3×8 (fp32) + optim 2×16 + miami 3 + jendela 3 + DS-3 2 + lengan 3"
AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AV" -ge 100 ] || fail=disk fail "disk $LIT_DATA ${AV}G<100G"
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
say deps; lj_deps_dasar
[ -f $VC/.ok ] || { rm -rf "${VC:?}"; lit_venv $VC && $VC/bin/pip install -q --upgrade pip && lj_torch_fa2 $VC && \
  $VC/bin/pip install -q "transformers==5.8.1" protobuf sentencepiece accelerate soundfile librosa numpy pyarrow "huggingface_hub[hf_transfer]" && touch $VC/.ok; } || fail deps-pip
# 1 Okt (1630cf: FA2 ImportError — wheel tak terpasang di venv ini): pasang wheel FA2 prebuilt (aturan user); model boleh tetap menolak ⇒ sdpa dilaporkan
$VC/bin/python -c "import flash_attn" 2>/dev/null || $VC/bin/pip install -q --no-deps "$FA_WHL" einops || fail fa2-wheel
$VC/bin/python -c "import torch, transformers; from transformers import CohereAsrForConditionalGeneration; assert torch.cuda.is_available(); print('deps', torch.__version__, transformers.__version__)" | tee -a $LOG || fail deps-impor
$VC/bin/python -m pip freeze > $OUT/freeze_venv_coh.txt
[ -f $MD/.ok ] || { $VC/bin/python -c "from huggingface_hub import snapshot_download as s; s('evewashere/cohere-transcribe-03-2026-ungated', local_dir='$MD', ignore_patterns=['assets/*','demo/*'])" >> $LOG 2>&1 && touch $MD/.ok; } || fail unduh-model
[ "$(sha256sum $MD/model.safetensors | cut -c1-64)" = "$SHA_RESMI" ] || fail sha-bobot-beda-resmi
say "bobot = resmi (sha256 cocok)"
say data
[ -f $LIT_DATA/miami/.ok ] || { lit_s3 cp $S3L/miami/miami.tar.gz $LIT_DATA/miami.tar.gz $REG --only-show-errors && mkdir -p $LIT_DATA/miami && tar -xzf $LIT_DATA/miami.tar.gz -C $LIT_DATA/miami && rm -f $LIT_DATA/miami.tar.gz && touch $LIT_DATA/miami/.ok; } || fail data-miami
[ -f $W/wdata/.ok ] || { $VC/bin/python $JOB/bangun_whisper.py --ujaran $JOB/ujaran.tsv --audio $LIT_DATA/miami --out $W/wdata > $OUT/data.txt 2>&1 && touch $W/wdata/.ok; } || { tail -5 $OUT/data.txt; fail bangun-data; }
grep SELESAI $OUT/data.txt | tee -a $LOG; TB=$W/wdata/train_whisper.jsonl; [ "$(grep -c . $TB)" -ge 3000 ] || fail data-bangor-kurang
DATA=$TB
for SR in $(echo ${SYN_RUNS:-20260924T1130sb} | tr ',' ' '); do
  ST1=$S3/synaudio_siap_$SR.tar
  if [ ! -f $LIT_DATA/synaudio/$SR/.ok ]; then
    SZ=$(lit_s3 ls "$ST1" $REG | awk '{print $3}'); [ -n "$SZ" ] && [ "$SZ" -gt 100000000 ] || fail "syn-tar-b2 $SR sz=${SZ:-kosong}"
    lj_unduh_besar "$ST1" $LIT_DATA/syn.tar "$SZ" "$REG" || fail "unduh-syn $SR"; mkdir -p $LIT_DATA/synaudio && tar -xf $LIT_DATA/syn.tar -C $LIT_DATA/synaudio || fail "syn-ekstrak $SR"; rm -f $LIT_DATA/syn.tar
    touch $LIT_DATA/synaudio/$SR/.ok
  fi
  SM=$LIT_DATA/synaudio/$SR/train_synaudio_qc.jsonl; [ "$(grep -c . $SM)" -ge 1500 ] || fail "syn-manifest-kurang $SR"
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
CSZS_N="${CSZS_N:-0}"
if [ "$CSZS_N" -gt 0 ]; then
  say "CSZS $CSZS_N ujaran (sintetis, MIT)"
  [ -f $W/cszs/.ok ] || { $VC/bin/python $JOB/siapkan_cszs.py $W/cszs --n $CSZS_N > $OUT/cszs.txt 2>&1 && touch $W/cszs/.ok; } || { tail -5 $OUT/cszs.txt | cut -c1-200; fail siapkan-cszs; }
  grep -E "SELESAI|shard" $OUT/cszs.txt | tee -a $LOG; NC=$(grep -c . $W/cszs/cszs.jsonl); [ "$NC" -ge $(( CSZS_N * 9 / 10 )) ] || fail "cszs-kurang $NC"
  DATA=$DATA,$W/cszs/cszs.jsonl
fi
[ -f $LIT_DATA/dev/.ok ] || { lit_s3 cp "$S3/enspa_dev.tar.gz" $LIT_DATA/enspa_dev.tar.gz $REG --only-show-errors && mkdir -p $LIT_DATA/dev && tar -xzf $LIT_DATA/enspa_dev.tar.gz -C $LIT_DATA/dev && rm -f $LIT_DATA/enspa_dev.tar.gz && touch $LIT_DATA/dev/.ok; } || fail unduh-devset
KL=$(dirname "$(find $LIT_DATA/dev -name '*.mp3' | head -1)"); [ "$(ls $KL/*.mp3 | wc -l)" = 155 ] || fail devset-bukan-155
mkdir -p $LIT_DATA/devwav; for f in $KL/*.mp3; do b=$(basename $f .mp3); [ -f $LIT_DATA/devwav/$b.wav ] || ffmpeg -nostdin -loglevel error -y -i $f -ac 1 -ar 16000 $LIT_DATA/devwav/$b.wav || fail "wav $b"; done
[ "$(ls $LIT_DATA/devwav/*.wav | wc -l)" = 155 ] || fail devwav-bukan-155
mkdir -p $W/man
# release (repair R6): the k4/k8/k18 long-audio eval arms read panjang8_es manifests (job not in this release); when they
# are not in $LIT_STORE the arms are skipped (training and dev155 decode unchanged)
KARMS="k4 k8 k18"; for m in 20260923T1429fs4 20260922T1855fs 20260922T2100k18; do lit_s3 ls $P8/$m/out/manifest.jsonl >/dev/null 2>&1 || KARMS=""; done
[ -n "$KARMS" ] || say "panjang8_es manifests not in LIT_STORE: k4/k8/k18 eval arms skipped"
[ -z "$KARMS" ] || lit_s3 cp $P8/20260923T1429fs4/out/manifest.jsonl $W/man/man_k4.jsonl $REG --only-show-errors || fail man-k4
[ -z "$KARMS" ] || lit_s3 cp $P8/20260922T1855fs/out/manifest.jsonl $W/man/man_k8.jsonl $REG --only-show-errors || fail man-k8
[ -z "$KARMS" ] || lit_s3 cp $P8/20260922T2100k18/out/manifest.jsonl $W/man/man_k18.jsonl $REG --only-show-errors || fail man-k18
[ -z "$KARMS" ] || [ -f $W/lengan/peta.json ] || $VC/bin/python $JOB/bangun_unit.py --wav $LIT_DATA/devwav --man $W/man --out $W/lengan --model tanpa-model --potong 28 > $OUT/bangun_lengan.txt 2>&1 || { tail -5 $OUT/bangun_lengan.txt; fail bangun-lengan; }
$VC/bin/python - $W <<'PY' | tee -a $LOG || fail daftar-dekode
import json, os, sys
w = sys.argv[1]; pp = os.path.join(w, 'lengan', 'peta.json'); peta = json.load(open(pp)) if os.path.exists(pp) else {}   # release (R6): no k-arms without peta.json
dev = sorted(f[:-4] for f in os.listdir(os.environ['LIT_DATA'] + '/devwav') if f.endswith('.wav')); assert len(dev) == 155
open(os.path.join(w, 'dev.jsonl'), 'w').write(''.join(json.dumps({'id': i, 'audio': f'{os.environ["LIT_DATA"]}/devwav/{i}.wav'}) + '\n' for i in dev))
for ln in [k for k in ('k4', 'k8', 'k18') if k in peta]:
    rows = []
    for i, us in sorted(peta[ln]['utuh'].items()):
        assert len(us) == 1, (ln, i); rows.append({'id': i, 'audio': us[0]})
    open(os.path.join(w, f'{ln}.jsonl'), 'w').write(''.join(json.dumps(r) + '\n' for r in rows)); print(f'daftar {ln}: {len(rows)} klip utuh')
print('daftar dev: 155 klip')
PY
say "SMOKE latih (2 langkah)"; rm -rf "${W:?}"/smoke
$VC/bin/python $JOB/latih_cohere.py --model $MD --data $DATA --out $W/smoke --langkah 2 --simpan 2 --bs 4 --ga 1 --smoke --lr $LR > $OUT/smoke_latih.txt 2>&1 || { tail -15 $OUT/smoke_latih.txt | cut -c1-300; fail smoke-latih; }
grep -E "prompt|ATENSI|kunci|loss|SELESAI" $OUT/smoke_latih.txt | tee -a $LOG; rm -rf "${W:?}"/smoke
# 1 Okt (1705cf): DENYUT latar ke job.out tiap 5 mnt — latih/dekode menulis ke berkas sendiri ⇒ tanpa ini watchdog MATI-BISU (30 mnt) mengganti mesin sehat (insiden probe 1450z3)
( while sleep 300; do F=$(ls -t $OUT/latih.txt $OUT/dekode_*.txt 2>/dev/null | head -1); say "DENYUT-LATAR $(basename "${F:-none}") $(grep -aE 'DENYUT|SELESAI|SIMPAN' "$F" 2>/dev/null | tail -1 | cut -c1-120)" >> $LOG; done ) & HB=$!
say "LATIH $LANGKAH langkah"
$VC/bin/python $JOB/latih_cohere.py --model $MD --data $DATA --out $W/ft --langkah $LANGKAH --simpan $SIMPAN --lr $LR > $OUT/latih.txt 2>&1 || { tail -15 $OUT/latih.txt | cut -c1-300; fail latih; }
grep -aE "SELESAI|loss langkah pertama" $OUT/latih.txt | tee -a $LOG
for c in $(echo $CEK | tr ',' ' '); do
  CK=$W/ft/langkah_$c; [ -f $CK/config.json ] || fail "checkpoint-$c-tak-ada"
  for f in dev $KARMS; do
    say "DEKODE cft$c $f"
    timeout 3600 $VC/bin/python $JOB/dekode_zs3.py --model cohere_es --mp $CK --daftar $W/$f.jsonl --keluar $OUT/${f}_cft$c.jsonl > $OUT/dekode_cft${c}_$f.txt 2>&1 || { tail -15 $OUT/dekode_cft${c}_$f.txt | cut -c1-300; fail "dekode-cft$c-$f"; }
    grep -E "SELESAI" $OUT/dekode_cft${c}_$f.txt | tee -a $LOG
    [ "$(grep -c . $OUT/${f}_cft$c.jsonl)" = "$(grep -c . $W/$f.jsonl)" ] || fail "cft$c-$f-kurang"
    lit_s3 cp $OUT/${f}_cft$c.jsonl "$OUTS3/out/" $REG --only-show-errors
  done
done
say "unggah 2 checkpoint terakhir (aturan simpan 2) ke B2"
for d in $(ls -d $W/ft/langkah_* | sort -t_ -k2 -n | tail -2); do lit_s3 sync $d "$OUTS3/ckpt/$(basename $d)/" $REG --only-show-errors --exclude optim.pt || fail s3-ckpt; done
N=0; for f in $OUT/*_cft*.jsonl; do N=$((N + $(grep -c . $f))); done
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$N cek=$CEK runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/COHEREFT_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
