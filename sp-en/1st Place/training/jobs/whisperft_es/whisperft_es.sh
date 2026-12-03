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
#   atau per-parameter (29 Sep): W_R W_ALPHA W_ENC W_BS W_GA W_LR. (resep bawaan = resep SENDIRI di latih_whisper.py, 27 Sep; 0100wf = varian awal pembanding: HP="--r 64 --alpha 64 --enc_dari 16 --lr 1e-4 --ga 3 --warmup 50").
# RESUME/skip-done: venv/model/data bertanda .ok; latih lanjut dari adapter+optimizer terakhir; CT2 dilewati bila ada; dekode skip-done per baris.
# Marker WHISPERFT_ES_DONE (n=) / WHISPERFT_ES_FAIL (alasan=).
set -u -o pipefail
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; NAME=whisperft_es; S3=$LIT_STORE/lomba/es; S3L=$LIT_STORE/lomba
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME/$RUNID; W=$LIT_DATA/wft
LANGKAH="${LANGKAH:-450}"; SIMPAN="${SIMPAN:-150}"; SYN="${SYN:-1}"; CEK="${CEK:-300,450}"; HP="${HP:-}"
# 29 Sep (r2, "perkuat anggota berbobot besar"): HP per-parameter lewat env tanpa spasi (--env peluncur menolak nilai berspasi): W_R, W_ALPHA, W_ENC, W_BS, W_GA, W_LR
for kv in "W_R:--r" "W_ALPHA:--alpha" "W_ENC:--enc_dari" "W_BS:--bs" "W_GA:--ga" "W_LR:--lr"; do k=${kv%%:*}; f=${kv#*:}; v="${!k:-}"; [ -n "$v" ] && HP="$HP $f $v"; done
VT=$LIT_DATA/venv_wlatih; VW=$LIT_DATA/venv_whisper; MD=$LIT_DATA/models/whisper-large-v3; P8=$S3/v2/panjang8_es
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/WHISPERFT_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=$LIT_DATA/hf
lit_s3 ls "$MARK/WHISPERFT_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
source "$JOB/lib_job.sh" || fail lib-job
mkdir -p $OUT $W; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) langkah=$LANGKAH simpan=$SIMPAN syn=$SYN cek=$CEK hp=[$HP]"
lj_disk_gate 45 "venv 12 + model 6 + miami 3 + jendela 3 + DS-3 2 + CT2/HF 2×6 + lengan 3"
AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AV" -ge 45 ] || fail=disk fail "disk $LIT_DATA ${AV}G<45G"
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
say deps; lj_deps_dasar
[ -f $VT/.ok ] || { rm -rf "${VT:?}"; lit_venv $VT && $VT/bin/pip install -q --upgrade pip && $VT/bin/pip install -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VT/bin/pip install -q "transformers==4.57.6" "peft==0.17.1" accelerate einops soundfile numpy "huggingface_hub[hf_transfer]" "ctranslate2==4.8.2" && $VT/bin/pip install -q --no-deps "$FA_WHL" && touch $VT/.ok; } || fail deps-venv-latih
$VT/bin/python -c "import torch, transformers, peft, flash_attn, ctranslate2, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6'" || fail deps-cek-latih
[ -f $VW/.ok2 ] || { rm -rf "${VW:?}"; lit_venv $VW && $VW/bin/pip install -q --upgrade pip && $VW/bin/pip install -q "faster-whisper==1.2.1" "ctranslate2==4.8.2" "av==18.1.0" "nvidia-cublas-cu12" "nvidia-cudnn-cu12" && touch $VW/.ok2; } || fail deps-venv-whisper
NVLIB=$(ls -d $VW/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | paste -sd:); [ -n "$NVLIB" ] || fail nvlib-kosong
ls $VW/lib/python*/site-packages/nvidia/cublas/lib/libcublas.so.12 >/dev/null 2>&1 || fail nvlib-cublas12-tak-ada
$VT/bin/python -m pip freeze > $OUT/freeze_venv_wlatih.txt; $VW/bin/python -m pip freeze > $OUT/freeze_venv_whisper.txt
[ -f $MD/.ok ] || { $VT/bin/python -c "from huggingface_hub import snapshot_download as s; s('openai/whisper-large-v3', local_dir='$MD', allow_patterns=['*.json','*.safetensors','*.txt','*.tiktoken'])" >> $LOG 2>&1 && touch $MD/.ok; } || fail unduh-model
# --- data latih: Bangor non-VAL jendela ≤29,5 dtk (+ DS-3) --- (dilewati di mode DEKODE_CT2_B2)
if [ -z "${DEKODE_CT2_B2:-}" ]; then
say data
[ -f $LIT_DATA/miami/.ok ] || { lit_s3 cp $S3L/miami/miami.tar.gz $LIT_DATA/miami.tar.gz $REG --only-show-errors && mkdir -p $LIT_DATA/miami && tar -xzf $LIT_DATA/miami.tar.gz -C $LIT_DATA/miami && rm -f $LIT_DATA/miami.tar.gz && touch $LIT_DATA/miami/.ok; } || fail data-miami
[ -f $W/wdata/.ok ] || { $VT/bin/python $JOB/bangun_whisper.py --ujaran $JOB/ujaran.tsv --audio $LIT_DATA/miami --out $W/wdata > $OUT/data.txt 2>&1 && touch $W/wdata/.ok; } || { tail -5 $OUT/data.txt; fail bangun-data; }
grep SELESAI $OUT/data.txt | tee -a $LOG; TB=$W/wdata/train_whisper.jsonl; [ "$(grep -c . $TB)" -ge 3000 ] || fail data-bangor-kurang
DATA=$TB
if [ "$SYN" = 1 ]; then   # 27 Sep: SYN_RUNS = daftar RUNID sintetis (bawaan DS-3 1130sb; + DS-4 1130sd utk uji data)
 for SR in $(echo ${SYN_RUNS:-20260924T1130sb} | tr ',' ' '); do
  ST1=$S3/synaudio_siap_$SR.tar
  if [ ! -f $LIT_DATA/synaudio/$SR/.ok ]; then
    SZ=$(lit_s3 ls "$ST1" $REG | awk '{print $3}'); [ -n "$SZ" ] && [ "$SZ" -gt 100000000 ] || fail "syn-tar-b2 $SR sz=${SZ:-kosong}"
    lj_unduh_besar "$ST1" $LIT_DATA/syn.tar "$SZ" "$REG" || fail "unduh-syn $SR"; mkdir -p $LIT_DATA/synaudio && tar -xf $LIT_DATA/syn.tar -C $LIT_DATA/synaudio || fail "syn-ekstrak $SR"; rm -f $LIT_DATA/syn.tar
    touch $LIT_DATA/synaudio/$SR/.ok
  fi
  SM=$LIT_DATA/synaudio/$SR/train_synaudio_qc.jsonl; [ "$(grep -c . $SM)" -ge 1500 ] || fail "syn-manifest-kurang $SR"
  # skema sft_es: text = 'language X<asr_text>'+teks (ref opsional) ⇒ ref = bagian sesudah <asr_text>; hanya ≤29,5 dtk; wav wajib >0 bita
  $VT/bin/python - $SM $W/syn_whisper_$SR.jsonl $SR <<'PY' | tee -a $LOG || fail "syn-konversi $SR"
import json, os, sys
n = hil = pj = 0
with open(sys.argv[2], 'w', encoding='utf-8') as fo:
    for r in map(json.loads, open(sys.argv[1], encoding='utf-8')):
        if not (os.path.exists(r['audio']) and os.path.getsize(r['audio']) > 0): hil += 1; continue
        if r.get('duration', 99) > 29.5: pj += 1; continue
        ref = (r.get('ref') or r['text'].split('<asr_text>')[-1]).strip()
        if ref: fo.write(json.dumps({'audio': r['audio'], 'ref': ref, 'tag': 'syn', 'duration': r['duration']}, ensure_ascii=False) + '\n'); n += 1
print(f'sintetis {sys.argv[3]} utk Whisper n={n} · wav hilang {hil} · >29,5 dtk {pj}'); sys.exit(1 if hil or n < 1200 else 0)
PY
  DATA=$DATA,$W/syn_whisper_$SR.jsonl
 done
fi
fi
# --- dev wav 16k + lengan panjang (utuh) dari manifest B2 ---
[ -f $LIT_DATA/dev/.ok ] || { lit_s3 cp "$S3/enspa_dev.tar.gz" $LIT_DATA/enspa_dev.tar.gz $REG --only-show-errors && mkdir -p $LIT_DATA/dev && tar -xzf $LIT_DATA/enspa_dev.tar.gz -C $LIT_DATA/dev && rm -f $LIT_DATA/enspa_dev.tar.gz && touch $LIT_DATA/dev/.ok; } || fail unduh-devset
KL=$(dirname "$(find $LIT_DATA/dev -name '*.mp3' | head -1)"); [ "$(ls $KL/*.mp3 | wc -l)" = 155 ] || fail "devset-klip-bukan-155"
mkdir -p $LIT_DATA/devwav; for f in $KL/*.mp3; do b=$(basename $f .mp3); [ -f $LIT_DATA/devwav/$b.wav ] || ffmpeg -nostdin -loglevel error -y -i $f -ac 1 -ar 16000 $LIT_DATA/devwav/$b.wav || fail "wav $b"; done
[ "$(ls $LIT_DATA/devwav/*.wav | wc -l)" = 155 ] || fail devwav-bukan-155
mkdir -p $W/man
# release (repair R6): the k4/k8/k18 long-audio eval arms read panjang8_es manifests (job not in this release); when they
# are not in $LIT_STORE the arms are skipped (training, dev155 decode and export unchanged)
KARMS="k4 k8 k18"; for m in 20260923T1429fs4 20260922T1855fs 20260922T2100k18; do lit_s3 ls $P8/$m/out/manifest.jsonl >/dev/null 2>&1 || KARMS=""; done
[ -n "$KARMS" ] || say "panjang8_es manifests not in LIT_STORE: k4/k8/k18 eval arms skipped"
if [ -n "$KARMS" ]; then
lit_s3 cp $P8/20260923T1429fs4/out/manifest.jsonl $W/man/man_k4.jsonl $REG --only-show-errors || fail man-k4
lit_s3 cp $P8/20260922T1855fs/out/manifest.jsonl $W/man/man_k8.jsonl $REG --only-show-errors || fail man-k8
lit_s3 cp $P8/20260922T2100k18/out/manifest.jsonl $W/man/man_k18.jsonl $REG --only-show-errors || fail man-k18
[ -f $W/lengan/peta.json ] || { $VT/bin/python $JOB/bangun_unit.py --wav $LIT_DATA/devwav --man $W/man --out $W/lengan --model tanpa-omni --potong 28 > $OUT/bangun_lengan.txt 2>&1; } || { tail -5 $OUT/bangun_lengan.txt; fail bangun-lengan; }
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
fi
export LD_LIBRARY_PATH="$NVLIB:${LD_LIBRARY_PATH:-}"
dekode(){   # $1 dir CT2, $2 tag keluaran — dev + 3 lengan × LANGS (bawaan es,auto); skip-done per baris di dekode_whisper.py
  for lg in $(echo ${LANGS:-es,auto} | tr ',' ' '); do
    $VW/bin/python $JOB/dekode_whisper.py --model $1 --wav $LIT_DATA/devwav --out $OUT/dev_$2_$lg.tsv --lang $lg --beam 5 --compute float16 >> $OUT/dekode_$2.txt 2>&1 || return 1
    for ln in $KARMS; do $VW/bin/python $JOB/dekode_whisper.py --model $1 --wav $W/lengan/wav_$ln --out $OUT/${ln}_$2_$lg.tsv --lang $lg --beam 5 --compute float16 >> $OUT/dekode_$2.txt 2>&1 || return 1; done
  done
}
# 27 Sep: DEKODE_CT2_B2 = "tag=s3uri[,tag=s3uri]" ⇒ TANPA latih: unduh CT2 dari B2 lalu dekode dev + lengan dgn LANGS (mis. en utk uji keragaman es+en).
if [ -n "${DEKODE_CT2_B2:-}" ]; then
  export LD_LIBRARY_PATH="$NVLIB:${LD_LIBRARY_PATH:-}"; say "DEKODE-SAJA $DEKODE_CT2_B2 langs=${LANGS:-es,auto}"
  for pr in $(echo $DEKODE_CT2_B2 | tr ',' ' '); do tg=${pr%%=*}; u=${pr#*=}
    [ -f $W/ct2_$tg/model.bin ] || { mkdir -p $W/ct2_$tg && lit_s3 sync "$u/" $W/ct2_$tg/ $REG --only-show-errors; } || fail "s3-ct2-$tg"
    [ -s $W/ct2_$tg/model.bin ] || fail "ct2-$tg-tanpa-model"
    if [ "${POTONG_WH:-0}" = 1 ]; then   # 28 Sep pra-daftar 11: lengan — klip >60 dtk dipotong 28 dtk (unit L28 bangun_unit), ≤60 dtk utuh; teks potongan digabung
      $VT/bin/python - $W <<'PY' | tee -a $LOG || fail potong-siap
import json, os, sys
w = sys.argv[1]; peta = json.load(open(f'{w}/lengan/peta.json'))
for ln in ('k4', 'k8', 'k18'):
    man = {m['id']: m for m in map(json.loads, open(f'{w}/man/man_{ln}.jsonl', encoding='utf-8'))}; d = f'{w}/wavp_{ln}'; os.makedirs(d, exist_ok=True); n = 0
    for i, m in man.items():
        us = peta[ln]['utuh'][i] if m['dur'] <= 60 else peta[ln]['28'][i]
        for j, u in enumerate(us):
            t = f'{d}/{i}__{j:02d}.wav'
            if not os.path.exists(t): os.symlink(u, t)
        n += len(us) > 1
    print(f'POTONG_WH {ln}: {len(man)} klip, {n} dipotong 28 dtk')
PY
      for lg in $(echo ${LANGS:-es,auto} | tr ',' ' '); do for ln in k4 k8 k18; do
        $VW/bin/python $JOB/dekode_whisper.py --model $W/ct2_$tg --wav $W/wavp_$ln --out $OUT/raw_${ln}_${tg}p_$lg.tsv --lang $lg --beam 5 --compute float16 >> $OUT/dekode_${tg}p.txt 2>&1 || { tail -20 $OUT/dekode_${tg}p.txt; fail "dekode-potong-$ln-$lg"; }
      done; done
      $VT/bin/python - $OUT $tg <<'PY' | tee -a $LOG || fail potong-gabung
import collections, os, sys, glob
o, tg = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(f'{o}/raw_*_{tg}p_*.tsv')):
    u = collections.defaultdict(dict)
    for l in open(f, encoding='utf-8'):
        p = l.rstrip('\n').split('\t', 1); i, j = os.path.splitext(p[0])[0].rsplit('__', 1); u[i][int(j)] = p[1] if len(p) == 2 else ''
    for i in u: assert sorted(u[i]) == list(range(len(u[i]))), (f, i)
    out = f.replace('/raw_', '/')
    open(out, 'w', encoding='utf-8').write(''.join(f'{i}.wav\t' + ' '.join(x for x in (u[i][j] for j in sorted(u[i])) if x.strip()) + '\n' for i in sorted(u)))
    print(f'POTONG_WH gabung {os.path.basename(out)}: {len(u)} klip')
PY
    else
    dekode $W/ct2_$tg $tg || { tail -20 $OUT/dekode_$tg.txt; fail "dekode-$tg"; }
    fi
  done
  N=0; for f in $OUT/*.tsv; do N=$((N + $(grep -c . $f))); done
  kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
  echo "DONE n=$N dekode_saja=$DEKODE_CT2_B2 langs=${LANGS:-es,auto} runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/WHISPERFT_ES_DONE-$RUNID" $REG || fail s3-marker
  say "DONE n=$N"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
fi
# 27 Sep: TAHAP2_B2 = adapter Whisper-FT di B2 (mis. 0230wr adapter_450) ⇒ TAHAP-2 dev per LIPATAN (pola r3ft): model F dilatih dari adapter itu
#   dgn dev train_F (lipatan LAWAN; gerbang tumpang-tindih 0 dgn eval_F) ×3 + jendela Bangor acak sejumlah sama, lr 3e-5, 30 langkah bs 32; A/B = penilaian,
#   full = paket. Dekode: dev eval_F oleh model F; lengan: tiap klip oleh model lipatannya (manifest fold) ⇒ berkas gabungan *_ftd2_{es,auto}.tsv.
if [ -n "${TAHAP2_B2:-}" ]; then
  # release (repair R10): SFT_SHA = sha256 prefix of sft_es.tar (default: the original archive)
  [ -f $LIT_DATA/sft_es/.ok ] || { lit_s3 cp $S3/sft_es.tar $LIT_DATA/sft_es.tar $REG --only-show-errors && sha256sum $LIT_DATA/sft_es.tar | grep -q "^${SFT_SHA:-fec026a7e0ef2745}" && tar xf $LIT_DATA/sft_es.tar -C $LIT_DATA && rm -f $LIT_DATA/sft_es.tar && touch $LIT_DATA/sft_es/.ok; } || fail data-dev-sft
  mkdir -p $W/t2init && lit_s3 sync "$TAHAP2_B2/" $W/t2init/ $REG --only-show-errors || fail s3-t2init; [ -s $W/t2init/adapter_config.json ] || fail t2init-tanpa-config
  $VT/bin/python - $TB $W <<'PY' | tee -a $LOG || fail tahap2-data
import json, os, random, sys
import soundfile as sf
tb, w = sys.argv[1], sys.argv[2]; bangor = [json.loads(l) for l in open(tb, encoding='utf-8')]
ev = {f: {l.split('\t')[0].rsplit('.', 1)[0] for l in open(f'{os.environ["LIT_DATA"]}/sft_es/eval_{f}.tsv', encoding='utf-8') if l.strip()} for f in 'AB'}
assert len(ev['A']) + len(ev['B']) == 155 and not (ev['A'] & ev['B']), 'eval_A/B tak 155 atau tumpang'
for F in ('A', 'B', 'full'):
    rows = []
    for r in map(json.loads, open(f'{os.environ["LIT_DATA"]}/sft_es/train_{F}.jsonl', encoding='utf-8')):
        a = r['audio']; a = a if os.path.exists(a) else os.path.join(os.environ['LIT_DATA'] + '/sft_es/wav', os.path.basename(a)); assert os.path.exists(a), a
        d = r.get('duration') or sf.info(a).duration
        if d > 29.5: continue
        ref = (r.get('ref') or r['text'].split('<asr_text>')[-1]).strip()
        if ref: rows.append({'audio': a, 'ref': ref, 'tag': 'dev', 'duration': round(d, 2)})
    ids = {os.path.basename(x['audio']).rsplit('.', 1)[0] for x in rows}
    if F != 'full': assert not (ids & ev[F]), f'train_{F} memuat klip eval_{F}: {len(ids & ev[F])}'
    rnd = random.Random(20260927 + len(F)); campur = rows * 3 + rnd.sample(bangor, len(rows) * 3); rnd.shuffle(campur)
    with open(os.path.join(w, f't2_{F}.jsonl'), 'w', encoding='utf-8') as fo:
        for x in campur: fo.write(json.dumps(x, ensure_ascii=False) + '\n')
    print(f'TAHAP-2 data {F}: dev {len(rows)} klip ≤29,5 dtk (×3) + Bangor {len(rows)*3} = {len(campur)} · tumpang eval 0')
PY
  export LD_LIBRARY_PATH="$NVLIB:${LD_LIBRARY_PATH:-}"
  for F in A B full; do
    timeout 3600 $VT/bin/python $JOB/latih_whisper.py --model $MD --data $W/t2_$F.jsonl --out $W/t2_$F --init_adapter $W/t2init --langkah 30 --simpan 30 --warmup 5 --lr 3e-5 --bs 16 --ga 2 > $OUT/latih_t2_$F.txt 2>&1 || { tail -20 $OUT/latih_t2_$F.txt; fail "latih-t2-$F"; }
    grep -E "TAHAP-2|loss langkah pertama|SELESAI" $OUT/latih_t2_$F.txt | tee -a $LOG
    timeout 3600 $VT/bin/python $JOB/gabung_ct2.py --model $MD --adapter $W/t2_$F/langkah_30 --out $W/ct2_t2$F > $OUT/ct2_t2$F.txt 2>&1 || { tail -20 $OUT/ct2_t2$F.txt; fail "ct2-t2-$F"; }
  done
  lit_s3 sync $W/ct2_t2full "$OUTS3/ct2_t2full/" $REG --only-show-errors || fail s3-ct2-t2full
  for F in A B; do lit_s3 sync $W/t2_$F/langkah_30 "$OUTS3/adapter_t2$F/" $REG --only-show-errors --exclude optim.pt; done; lit_s3 sync $W/t2_full/langkah_30 "$OUTS3/adapter_t2full/" $REG --only-show-errors --exclude optim.pt
  for F in A B; do
    EV=$LIT_DATA/devwav_$F; mkdir -p $EV; for i in $(cut -f1 $LIT_DATA/sft_es/eval_$F.tsv | sed 's/\.[a-z0-9]*$//'); do [ -e $EV/$i.wav ] || ln -s $LIT_DATA/devwav/$i.wav $EV/$i.wav; done
    for lg in es auto; do
      $VW/bin/python $JOB/dekode_whisper.py --model $W/ct2_t2$F --wav $EV --out $OUT/dev_t2${F}_$lg.tsv --lang $lg --beam 5 --compute float16 >> $OUT/dekode_t2.txt 2>&1 || { tail -20 $OUT/dekode_t2.txt; fail "dekode-t2-dev-$F"; }
      for ln in k4 k8 k18; do $VW/bin/python $JOB/dekode_whisper.py --model $W/ct2_t2$F --wav $W/lengan/wav_$ln --out $OUT/${ln}_t2${F}_$lg.tsv --lang $lg --beam 5 --compute float16 >> $OUT/dekode_t2.txt 2>&1 || { tail -20 $OUT/dekode_t2.txt; fail "dekode-t2-$ln-$F"; }; done
    done
  done
  $VT/bin/python - $OUT $W/man <<'PY' | tee -a $LOG || fail tahap2-gabung
import json, os, sys
o, man = sys.argv[1], sys.argv[2]
def baca(p): return [l.rstrip('\n') for l in open(p, encoding='utf-8') if l.strip()]
for lg in ('es', 'auto'):
    a, b = baca(f'{o}/dev_t2A_{lg}.tsv'), baca(f'{o}/dev_t2B_{lg}.tsv'); assert len(a) + len(b) == 155, (len(a), len(b))
    open(f'{o}/dev_ftd2_{lg}.tsv', 'w', encoding='utf-8').write('\n'.join(a + b) + '\n')
    for ln in ('k4', 'k8', 'k18'):
        fold = {m['id']: m['fold'] for m in map(json.loads, open(f'{man}/man_{ln}.jsonl', encoding='utf-8'))}
        h = {F: {x.split('\t', 1)[0].rsplit('.', 1)[0]: x for x in baca(f'{o}/{ln}_t2{F}_{lg}.tsv')} for F in 'AB'}
        assert set(h['A']) == set(h['B']) == set(fold), ln
        open(f'{o}/{ln}_ftd2_{lg}.tsv', 'w', encoding='utf-8').write('\n'.join(h[fold[i]][i] for i in sorted(fold)) + '\n')
print('TAHAP-2 gabung per lipatan OK (dev 155 + lengan k4/k8/k18, es/auto)')
PY
  N=0; for f in $OUT/*ftd2*.tsv; do N=$((N + $(grep -c . $f))); done
  kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
  echo "DONE n=$N tahap2=$TAHAP2_B2 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/WHISPERFT_ES_DONE-$RUNID" $REG || fail s3-marker
  say "DONE n=$N"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
fi
# --- SMOKE: latih 2 langkah (4 contoh) → gabung → CT2 → dekode 3 klip dev (seluruh rantai sebelum latih penuh) ---
say SMOKE
head -8 $TB > $W/smoke.jsonl
timeout 1800 $VT/bin/python $JOB/latih_whisper.py --model $MD --data $W/smoke.jsonl --out $W/smoke --langkah 2 --simpan 2 $HP --bs 2 --ga 1 --warmup 1 --smoke > $OUT/smoke_latih.txt 2>&1 || { tail -20 $OUT/smoke_latih.txt; fail smoke-latih; }
grep -E "loss langkah pertama|param latih" $OUT/smoke_latih.txt | tee -a $LOG
timeout 1800 $VT/bin/python $JOB/gabung_ct2.py --model $MD --adapter $W/smoke/langkah_2 --out $W/smoke_ct2 > $OUT/smoke_ct2.txt 2>&1 || { tail -20 $OUT/smoke_ct2.txt; fail smoke-ct2; }
timeout 900 $VW/bin/python $JOB/dekode_whisper.py --model $W/smoke_ct2 --wav $LIT_DATA/devwav --out $W/smoke.tsv --lang es --beam 5 --compute float16 --limit 3 > $OUT/smoke_dekode.txt 2>&1 || { tail -20 $OUT/smoke_dekode.txt; fail smoke-dekode; }
[ "$(grep -c . $W/smoke.tsv)" = 3 ] || fail smoke-dekode-bukan-3
rm -rf "${W:?}"/smoke "${W:?}"/smoke_ct2 "${W:?}"/smoke_ct2_hf "${W:?}"/smoke.tsv
# --- LATIH penuh ---
say "LATIH langkah=$LANGKAH data=$DATA"
timeout 21600 $VT/bin/python $JOB/latih_whisper.py --model $MD --data $DATA --out $W/lora --langkah $LANGKAH --simpan $SIMPAN $HP 2>&1 | tee $OUT/latih.txt | grep --line-buffered -E "DENYUT langkah [0-9]*0/|SIMPAN|RESUME" | stdbuf -oL cut -c1-200 >> $LOG   # 29 Sep: denyut latih ke job.out (latih r2 lebih lama)
[ "${PIPESTATUS[0]}" = 0 ] || { tail -20 $OUT/latih.txt; fail latih; }
grep -E "data latih|param latih|loss langkah pertama|SELESAI" $OUT/latih.txt | tee -a $LOG
for s in $(echo $CEK | tr ',' ' '); do lit_s3 sync $W/lora/langkah_$s "$OUTS3/adapter_$s/" $REG --only-show-errors --exclude "optim.pt" || fail "s3-adapter-$s"; done
# --- CT2 + DEKODE tiap checkpoint ---
say DEKODE
for s in $(echo $CEK | tr ',' ' '); do
  [ -d $W/lora/langkah_$s ] || fail "checkpoint-$s-tak-ada"
  timeout 3600 $VT/bin/python $JOB/gabung_ct2.py --model $MD --adapter $W/lora/langkah_$s --out $W/ct2_$s > $OUT/ct2_$s.txt 2>&1 || { tail -20 $OUT/ct2_$s.txt; fail "ct2-$s"; }
  dekode $W/ct2_$s ft${TAGP:-}$s || { tail -20 $OUT/dekode_ft${TAGP:-}$s.txt; fail "dekode-$s"; }   # TAGP = awalan nama keluaran (hindari tabrakan dgn run lain saat dinilai)
  lit_s3 sync $W/ct2_$s "$OUTS3/ct2_$s/" $REG --only-show-errors || fail "s3-ct2-$s"
done
# gerbang hitung: tiap berkas hyp lengkap
N=0; for f in $OUT/dev_ft*_*.tsv $(ls $OUT/k*_ft*_*.tsv 2>/dev/null); do N=$((N + $(grep -c . $f))); done
[ "$(grep -c . $OUT/dev_ft${TAGP:-}$(echo $CEK | cut -d, -f1)_es.tsv)" = 155 ] || fail dev-hyp-bukan-155
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$N cek=$CEK langkah=$LANGKAH syn=$SYN runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/WHISPERFT_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
