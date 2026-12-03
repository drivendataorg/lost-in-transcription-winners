#!/bin/bash
# R3-ES (22 Sep 2026) — inti Qwen BARU: r3 = r2 + latih lanjut di jendela Bangor 15–40 dtk (48 sesi non-VAL) — menambal mismatch durasi latih (2 dtk) vs uji (s/d 4 mnt)
# di SISI LATIH (perintah user: B; "tidak ada kata final atau berhenti sebelum 2 Oktober").
# HIPOTESIS: r3 menangani audio panjang lebih baik → di devpanjang/kontigu (median 26/22 dtk) min(r3 utuh, r3 seg) ≤ r2 seg − 1,0, tanpa merusak dev pendek (≤ +0,3).
# DOKCEK: pelatih = jobs/sft_es/sft_qwen.py (resep resmi qwen3_asr_sft + KL ke guru r2 α 0,5→0, augmentasi, resume ckpt waktu; lulus 5 Sep) + tambalan FA2 (aturan user);
#   data = bangun_qwen.py (pemotong teruji: celah bersih; uji kering 2.540 jendela / 22,3 jam); dekode = jobs/sft_es/dekode_es.py (qwen-asr transcribe, sdpa = jalur runtime);
#   seg12 = split_audio_into_chunks qwen_asr (= inferensi.py). Lengan: dev155 (enspa_dev), devpanjang (77, B2 es/devpanjang.tar), kontigu (396, B2 es/kontigu.tar; 8 sesi VAL).
# Env: RUNID, EPOCHS (1), LR (1e-5). Marker R3_ES_DONE/FAIL. RESUME/skip-done: data per jendela, ckpt waktu, hyp per berkas. SMOKE = 2 step latih + dekode 3 klip.
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; NAME=r3_es; S3=$LIT_STORE/lomba/es; S3L=$LIT_STORE/lomba
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME; VG=$LIT_DATA/venv_gpu; R2=$LIT_DATA/ckpt_r2
EPOCHS="${EPOCHS:-1}"; LR="${LR:-1e-5}"
# 29 Sep r3′ ("perkuat inti"): AWAL_B2 = model awal+guru KL (bawaan kosong = r2 juara = r3 persis); WIN_MIN/WIN_MAX/WIN_CAP = jendela (bawaan 15/40/45 = r3)
AWAL_B2="${AWAL_B2:-}"; WIN_MIN="${WIN_MIN:-15}"; WIN_MAX="${WIN_MAX:-40}"; WIN_CAP="${WIN_CAP:-45}"; QD=$LIT_DATA/qdata; [ "$WIN_MIN/$WIN_MAX/$WIN_CAP" != "15/40/45" ] && QD=$LIT_DATA/qdata_${WIN_MIN}_${WIN_MAX}_${WIN_CAP}
[ -n "$AWAL_B2" ] && R2=$LIT_DATA/ckpt_awal_$(echo "$AWAL_B2" | md5sum | cut -c1-10)
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/R3_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
lit_s3 ls "$MARK/R3_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
mkdir -p $OUT; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname)"; AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); PERLU=40; [ -f $LIT_DATA/qdata/.ok ] && PERLU=15; [ "$AV" -ge $PERLU ] || fail=disk fail "disk $LIT_DATA ${AV}G<${PERLU}G"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
lit_need_pyh; lit_need uv; lit_need ffmpeg gcc g++ make   # release: checks only, installs nothing
[ -f $VG/.ok ] || { rm -rf "${VG:?}"; lit_venv $VG && $VG/bin/pip install -q --upgrade pip && $VG/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VG/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" datasets soundfile librosa sentencepiece safetensors accelerate numpy einops && $VG/bin/pip install -q --no-deps "$FA_WHL" && touch $VG/.ok; } || fail deps-pip
$VG/bin/python -c "import torch, transformers, qwen_asr, datasets, flash_attn; assert torch.cuda.is_available(); print('deps', torch.__version__, transformers.__version__, flash_attn.__version__)" >> $LOG 2>&1 || fail deps-impor
say "bahan"
[ -z "$AWAL_B2" ] || [ -f $R2/model.safetensors ] || { mkdir -p $R2; lit_s3 sync "$AWAL_B2/" $R2/ $REG --only-show-errors; } || fail s3-awal
[ -f $R2/model.safetensors ] || { mkdir -p $R2; lit_s3 sync "$S3L/juara_miami_r2/checkpoint-3198/" $R2/ $REG --only-show-errors --exclude "rng_state.pth" --exclude "scheduler.pt" --exclude "trainer_state.json" --exclude "training_args.bin" --exclude "optimizer.pt"; } || fail unduh-r2
[ "$(stat -c %s $R2/model.safetensors)" -gt 4000000000 ] || fail r2-ukuran
[ -f $LIT_DATA/miami/.ok ] || { lit_s3 cp $S3L/miami/miami.tar.gz $LIT_DATA/miami.tar.gz $REG --only-show-errors && mkdir -p $LIT_DATA/miami && tar -xzf $LIT_DATA/miami.tar.gz -C $LIT_DATA/miami && rm -f $LIT_DATA/miami.tar.gz && touch $LIT_DATA/miami/.ok; } || fail unduh-miami
# release (repair R5): the devpanjang/kontigu eval arms are optional; when either tar is missing from $LIT_STORE they are skipped
LENGAN=1; for t in devpanjang kontigu; do [ -f $LIT_DATA/$t/.ok ] || lit_s3 ls $S3/$t.tar >/dev/null 2>&1 || LENGAN=0; done
[ $LENGAN = 1 ] || say "devpanjang.tar/kontigu.tar not in LIT_STORE: skipping those two eval arms (training and dev155 eval unchanged)"
[ $LENGAN = 1 ] && for t in devpanjang kontigu; do [ -f $LIT_DATA/$t/.ok ] || { lit_s3 cp $S3/$t.tar $LIT_DATA/$t.tar $REG --only-show-errors && mkdir -p $LIT_DATA/$t && tar -xf $LIT_DATA/$t.tar -C $LIT_DATA/$t && rm -f $LIT_DATA/$t.tar && touch $LIT_DATA/$t/.ok; } || fail unduh-$t; done
[ -f $LIT_DATA/dev/.ok ] || { lit_s3 cp "$S3/enspa_dev.tar.gz" $LIT_DATA/enspa_dev.tar.gz $REG --only-show-errors && mkdir -p $LIT_DATA/dev && tar -xzf $LIT_DATA/enspa_dev.tar.gz -C $LIT_DATA/dev && touch $LIT_DATA/dev/.ok; } || fail devset
META=$(find $LIT_DATA/dev -name metadata.tsv -print -quit); KL=$(dirname "$(find $LIT_DATA/dev -name '*.mp3' -print -quit)")
DPM=-; KOM=-; ARMS="dev:$LIT_DATA/devwav"
if [ $LENGAN = 1 ]; then
DPM=$(find $LIT_DATA/devpanjang -name manifest.jsonl -print -quit); KOM=$(find $LIT_DATA/kontigu -name manifest.jsonl -print -quit)
DPW=$(dirname "$(find $LIT_DATA/devpanjang -name '*.wav' -print -quit)"); KOW=$(dirname "$(find $LIT_DATA/kontigu -name '*.wav' -print -quit)")
ARMS="$ARMS dp:$DPW ko:$KOW"
[ -n "$DPM" ] && [ -n "$KOM" ] && [ "$(ls $DPW/*.wav | wc -l)" -ge 77 ] && [ "$(ls $KOW/*.wav | wc -l)" -ge 396 ] || fail lengan-tak-utuh
fi
mkdir -p $LIT_DATA/devwav; for f in $KL/*.mp3; do b=$(basename $f .mp3); [ -f $LIT_DATA/devwav/$b.wav ] || ffmpeg -nostdin -loglevel error -y -i $f -ac 1 -ar 16000 $LIT_DATA/devwav/$b.wav; done
[ "$(ls $LIT_DATA/devwav/*.wav | wc -l)" = 155 ] || fail devwav-bukan-155
say "data latih (jendela $WIN_MIN–$WIN_MAX dtk, batas $WIN_CAP, 48 sesi non-VAL) · awal ${AWAL_B2:-r2 juara}"
[ -f $QD/.ok ] || { $VG/bin/python $JOB/bangun_qwen.py --ujaran $JOB/ujaran.tsv --audio $LIT_DATA/miami --out $QD --tmin $WIN_MIN --tmax $WIN_MAX --cap $WIN_CAP > $OUT/data.txt 2>&1 && touch $QD/.ok; } || { tail -5 $OUT/data.txt; fail bangun-data; }
grep SELESAI $OUT/data.txt | tee -a $LOG; TF=$QD/train_panjang.jsonl; NMIN=2000; [ "$QD" != $LIT_DATA/qdata ] && NMIN=1500; [ "$(grep -c . $TF)" -ge $NMIN ] || fail data-kurang   # 29 Sep: jendela 30–60 dtk = 1.702 jendela / 23,0 jam (jam setara r3 22,3) ⇒ ambang jumlah 1500
cd $JOB
if [ ! -f $OUT/smoke.ok ]; then
  say "SMOKE latih 2 step + dekode 3 klip"; rm -rf "${LIT_DATA:?}"/train/smoke
  $VG/bin/python sft_qwen.py --model_path $R2 --teacher_path $R2 --train_file $TF --output_dir $LIT_DATA/train/smoke --lr $LR --epochs 1 --max_steps 2 --batch_size 2 --grad_acc 1 --p_opus 0 --num_workers 2 --save_minutes 60 > $OUT/smoke_train.txt 2>&1 || { tail -20 $OUT/smoke_train.txt; fail smoke-latih; }
  [ -f $LIT_DATA/train/smoke/final/model.safetensors ] || fail smoke-final
  $VG/bin/python dekode_es.py --model $LIT_DATA/train/smoke/final --wav $LIT_DATA/devwav --out $LIT_DATA/smoke_hyp.tsv --lang none --limit 3 >> $LOG 2>&1 || fail smoke-dekode
  [ "$(grep -c . $LIT_DATA/smoke_hyp.tsv)" = 3 ] || fail smoke-hyp; rm -rf "${LIT_DATA:?}"/train/smoke "${LIT_DATA:?}"/smoke_hyp.tsv; touch $OUT/smoke.ok
fi
R3=$LIT_DATA/train/r3/final
if [ ! -f $R3/model.safetensors ]; then
  say "LATIH r3: $(grep -c . $TF) jendela · epoch $EPOCHS · lr $LR"
  ( while sleep 300; do say "DENYUT-LATIH $(grep -oE "'loss': [0-9.]+|'epoch': [0-9.]+" $OUT/latih.txt 2>/dev/null | tail -2 | tr '\n' ' ')"; done ) & DL=$!
  $VG/bin/python sft_qwen.py --model_path $R2 --teacher_path $R2 --train_file $TF --output_dir $LIT_DATA/train/r3 --lr $LR --epochs $EPOCHS --batch_size 4 --grad_acc 4 --p_opus 0 --num_workers 4 --save_minutes 20 >> $OUT/latih.txt 2>&1 || { kill $DL; tail -20 $OUT/latih.txt; fail latih; }
  kill $DL 2>/dev/null
fi
[ -f $R3/model.safetensors ] || fail r3-final-hilang
for f in chat_template.json preprocessor_config.json; do [ -f $R3/$f ] || cp $R2/$f $R3/; done
lit_s3 sync $R3 "$OUTS3/r3_final/" $REG --only-show-errors || fail s3-r3
say "segmentasi 12 dtk lengan"
for st in $ARMS; do n=${st%%:*}; w=${st#*:}; [ -f $LIT_DATA/seg_$n/peta.json ] || $VG/bin/python potong_seg.py $w $LIT_DATA/seg_$n >> $LOG 2>&1 || fail seg-$n; done
dek(){  # $1 model dir, $2 tag model, $3 set, $4 folder utuh
  F=$OUT/hyp_$3_$2_utuh.tsv; [ -s $F ] && [ "$(grep -c . $F)" -ge "$(ls $4/*.wav | wc -l)" ] || $VG/bin/python dekode_es.py --model $1 --wav $4 --out $F --lang none >> $LOG 2>&1 || fail dek-$3-$2-utuh
  U=$LIT_DATA/unit_$3_$2.tsv; [ -s $U ] && [ "$(grep -c . $U)" -ge "$(ls $LIT_DATA/seg_$3/*.wav | wc -l)" ] || $VG/bin/python dekode_es.py --model $1 --wav $LIT_DATA/seg_$3 --out $U --lang none >> $LOG 2>&1 || fail dek-$3-$2-seg
  $VG/bin/python - $U $LIT_DATA/seg_$3/peta.json $OUT/hyp_$3_$2_seg.tsv <<'PYM' || fail gabung-$3-$2
import json, sys
u = dict(l.rstrip('\n').split('\t', 1) for l in open(sys.argv[1], encoding='utf-8') if '\t' in l); peta = json.load(open(sys.argv[2]))
with open(sys.argv[3], 'w', encoding='utf-8') as f:
    for k, v in peta.items(): f.write(k + '\t' + ' '.join(u.get(x, '').strip() for x in v).strip() + '\n')
PYM
  say "dekode $3 $2 selesai"
}
for m in r2:$R2 r3:$R3; do tg=${m%%:*}; md=${m#*:}; for st in $ARMS; do dek $md $tg ${st%%:*} ${st#*:}; done; done
$VG/bin/python nilai_r3.py $OUT $META $DPM $KOM > $OUT/nilai.txt 2>&1 || fail nilai; cat $OUT/nilai.txt >> $LOG
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=12 $(grep VONIS $OUT/nilai.txt | cut -c1-200) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/R3_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
