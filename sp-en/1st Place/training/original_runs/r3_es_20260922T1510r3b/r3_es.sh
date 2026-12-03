#!/bin/bash
# R3-ES (22 Sep 2026) — inti Qwen BARU: r3 = r2 + latih lanjut di jendela Bangor 15–40 dtk (48 sesi non-VAL) — menambal mismatch durasi latih (2 dtk) vs uji (s/d 4 mnt)
# di SISI LATIH (perintah user: B; "tidak ada kata final atau berhenti sebelum 2 Oktober").
# HIPOTESIS: r3 menangani audio panjang lebih baik → di devpanjang/kontigu (median 26/22 dtk) min(r3 utuh, r3 seg) ≤ r2 seg − 1,0, tanpa merusak dev pendek (≤ +0,3).
# DOKCEK: pelatih = jobs/sft_es/sft_qwen.py (resep resmi qwen3_asr_sft + KL ke guru r2 α 0,5→0, augmentasi, resume ckpt waktu; lulus 5 Sep) + tambalan FA2 (aturan user);
#   data = bangun_qwen.py (pemotong teruji: celah bersih; uji kering 2.540 jendela / 22,3 jam); dekode = jobs/sft_es/dekode_es.py (qwen-asr transcribe, sdpa = jalur runtime);
#   seg12 = split_audio_into_chunks qwen_asr (= inferensi.py). Lengan: dev155 (enspa_dev), devpanjang (77, B2 es/devpanjang.tar), kontigu (396, B2 es/kontigu.tar; 8 sesi VAL).
# Env: RUNID, EPOCHS (1), LR (1e-5). Marker R3_ES_DONE/FAIL. RESUME/skip-done: data per jendela, ckpt waktu, hyp per berkas. SMOKE = 2 step latih + dekode 3 klip.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=r3_es; S3=s3://lomba-arsip-khafid-2026/lomba/es; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME; VG=/data/venv_gpu; R2=/data/ckpt_r2
EPOCHS="${EPOCHS:-1}"; LR="${LR:-1e-5}"
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/R3_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/R3_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || mkfs.ext4 -q -F "$DEV" || fail mkfs; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname)"; AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); PERLU=40; [ -f /data/qdata/.ok ] && PERLU=15; [ "$AV" -ge $PERLU ] || fail=disk fail "disk /data ${AV}G<${PERLU}G"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y ffmpeg python3-venv python3-dev build-essential >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done; [ $ok = 1 ] || fail deps-apt
[ -f $VG/.ok ] || { rm -rf $VG; python3 -m venv $VG && $VG/bin/pip install -q --upgrade pip && $VG/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VG/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" datasets soundfile librosa sentencepiece safetensors accelerate numpy einops && $VG/bin/pip install -q --no-deps "$FA_WHL" && touch $VG/.ok; } || fail deps-pip
$VG/bin/python -c "import torch, transformers, qwen_asr, datasets, flash_attn; assert torch.cuda.is_available(); print('deps', torch.__version__, transformers.__version__, flash_attn.__version__)" >> $LOG 2>&1 || fail deps-impor
say "bahan"
[ -f $R2/model.safetensors ] || { mkdir -p $R2; aws s3 sync "$S3L/juara_miami_r2/checkpoint-3198/" $R2/ $REG --only-show-errors --exclude "rng_state.pth" --exclude "scheduler.pt" --exclude "trainer_state.json" --exclude "training_args.bin" --exclude "optimizer.pt"; } || fail unduh-r2
[ "$(stat -c %s $R2/model.safetensors)" -gt 4000000000 ] || fail r2-ukuran
[ -f /data/miami/.ok ] || { aws s3 cp $S3L/miami/miami.tar.gz /data/miami.tar.gz $REG --only-show-errors && mkdir -p /data/miami && tar -xzf /data/miami.tar.gz -C /data/miami && rm -f /data/miami.tar.gz && touch /data/miami/.ok; } || fail unduh-miami
for t in devpanjang kontigu; do [ -f /data/$t/.ok ] || { aws s3 cp $S3/$t.tar /data/$t.tar $REG --only-show-errors && mkdir -p /data/$t && tar -xf /data/$t.tar -C /data/$t && rm -f /data/$t.tar && touch /data/$t/.ok; } || fail unduh-$t; done
[ -f /data/dev/.ok ] || { aws s3 cp "$S3/enspa_dev.tar.gz" /data/enspa_dev.tar.gz $REG --only-show-errors && mkdir -p /data/dev && tar -xzf /data/enspa_dev.tar.gz -C /data/dev && touch /data/dev/.ok; } || fail devset
META=$(find /data/dev -name metadata.tsv -print -quit); KL=$(dirname "$(find /data/dev -name '*.mp3' -print -quit)")
DPM=$(find /data/devpanjang -name manifest.jsonl -print -quit); KOM=$(find /data/kontigu -name manifest.jsonl -print -quit)
DPW=$(dirname "$(find /data/devpanjang -name '*.wav' -print -quit)"); KOW=$(dirname "$(find /data/kontigu -name '*.wav' -print -quit)")
[ -n "$DPM" ] && [ -n "$KOM" ] && [ "$(ls $DPW/*.wav | wc -l)" -ge 77 ] && [ "$(ls $KOW/*.wav | wc -l)" -ge 396 ] || fail lengan-tak-utuh
mkdir -p /data/devwav; for f in $KL/*.mp3; do b=$(basename $f .mp3); [ -f /data/devwav/$b.wav ] || ffmpeg -nostdin -loglevel error -y -i $f -ac 1 -ar 16000 /data/devwav/$b.wav; done
[ "$(ls /data/devwav/*.wav | wc -l)" = 155 ] || fail devwav-bukan-155
say "data latih (jendela 15–40 dtk, 48 sesi non-VAL)"
[ -f /data/qdata/.ok ] || { $VG/bin/python $JOB/bangun_qwen.py --ujaran $JOB/ujaran.tsv --audio /data/miami --out /data/qdata > $OUT/data.txt 2>&1 && touch /data/qdata/.ok; } || { tail -5 $OUT/data.txt; fail bangun-data; }
grep SELESAI $OUT/data.txt | tee -a $LOG; TF=/data/qdata/train_panjang.jsonl; [ "$(grep -c . $TF)" -ge 2000 ] || fail data-kurang
cd $JOB
if [ ! -f $OUT/smoke.ok ]; then
  say "SMOKE latih 2 step + dekode 3 klip"; rm -rf /data/train/smoke
  $VG/bin/python sft_qwen.py --model_path $R2 --teacher_path $R2 --train_file $TF --output_dir /data/train/smoke --lr $LR --epochs 1 --max_steps 2 --batch_size 2 --grad_acc 1 --p_opus 0 --num_workers 2 --save_minutes 60 > $OUT/smoke_train.txt 2>&1 || { tail -20 $OUT/smoke_train.txt; fail smoke-latih; }
  [ -f /data/train/smoke/final/model.safetensors ] || fail smoke-final
  $VG/bin/python dekode_es.py --model /data/train/smoke/final --wav /data/devwav --out /data/smoke_hyp.tsv --lang none --limit 3 >> $LOG 2>&1 || fail smoke-dekode
  [ "$(grep -c . /data/smoke_hyp.tsv)" = 3 ] || fail smoke-hyp; rm -rf /data/train/smoke /data/smoke_hyp.tsv; touch $OUT/smoke.ok
fi
R3=/data/train/r3/final
if [ ! -f $R3/model.safetensors ]; then
  say "LATIH r3: $(grep -c . $TF) jendela · epoch $EPOCHS · lr $LR"
  ( while sleep 300; do say "DENYUT-LATIH $(grep -oE "'loss': [0-9.]+|'epoch': [0-9.]+" $OUT/latih.txt 2>/dev/null | tail -2 | tr '\n' ' ')"; done ) & DL=$!
  $VG/bin/python sft_qwen.py --model_path $R2 --teacher_path $R2 --train_file $TF --output_dir /data/train/r3 --lr $LR --epochs $EPOCHS --batch_size 4 --grad_acc 4 --p_opus 0 --num_workers 4 --save_minutes 20 >> $OUT/latih.txt 2>&1 || { kill $DL; tail -20 $OUT/latih.txt; fail latih; }
  kill $DL 2>/dev/null
fi
[ -f $R3/model.safetensors ] || fail r3-final-hilang
for f in chat_template.json preprocessor_config.json; do [ -f $R3/$f ] || cp $R2/$f $R3/; done
aws s3 sync $R3 "$OUTS3/r3_final/" $REG --only-show-errors || fail s3-r3
say "segmentasi 12 dtk lengan"
for st in dev:/data/devwav dp:$DPW ko:$KOW; do n=${st%%:*}; w=${st#*:}; [ -f /data/seg_$n/peta.json ] || $VG/bin/python potong_seg.py $w /data/seg_$n >> $LOG 2>&1 || fail seg-$n; done
dek(){  # $1 model dir, $2 tag model, $3 set, $4 folder utuh
  F=$OUT/hyp_$3_$2_utuh.tsv; [ -s $F ] && [ "$(grep -c . $F)" -ge "$(ls $4/*.wav | wc -l)" ] || $VG/bin/python dekode_es.py --model $1 --wav $4 --out $F --lang none >> $LOG 2>&1 || fail dek-$3-$2-utuh
  U=/data/unit_$3_$2.tsv; [ -s $U ] && [ "$(grep -c . $U)" -ge "$(ls /data/seg_$3/*.wav | wc -l)" ] || $VG/bin/python dekode_es.py --model $1 --wav /data/seg_$3 --out $U --lang none >> $LOG 2>&1 || fail dek-$3-$2-seg
  $VG/bin/python - $U /data/seg_$3/peta.json $OUT/hyp_$3_$2_seg.tsv <<'PYM' || fail gabung-$3-$2
import json, sys
u = dict(l.rstrip('\n').split('\t', 1) for l in open(sys.argv[1], encoding='utf-8') if '\t' in l); peta = json.load(open(sys.argv[2]))
with open(sys.argv[3], 'w', encoding='utf-8') as f:
    for k, v in peta.items(): f.write(k + '\t' + ' '.join(u.get(x, '').strip() for x in v).strip() + '\n')
PYM
  say "dekode $3 $2 selesai"
}
for m in r2:$R2 r3:$R3; do tg=${m%%:*}; md=${m#*:}; dek $md $tg dev /data/devwav; dek $md $tg dp $DPW; dek $md $tg ko $KOW; done
$VG/bin/python nilai_r3.py $OUT $META $DPM $KOM > $OUT/nilai.txt 2>&1 || fail nilai; cat $OUT/nilai.txt >> $LOG
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=12 $(grep VONIS $OUT/nilai.txt | cut -c1-200) runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/R3_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
