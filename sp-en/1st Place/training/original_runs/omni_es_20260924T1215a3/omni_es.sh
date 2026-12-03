#!/bin/bash
# OMNI-ES (23 Sep 2026) — PROBE KELAYAKAN inti kedua: Qwen3-Omni-30B-A3B LoRA di jendela Bangor, lalu dekode dev155.
# Perintah user: "gas 1 dan 2. cek jv id karena omni sulit. pakai flashattn2. jika ada yg salah maka cek jv id sebagai rujukan".
# HIPOTESIS (bukti dari sesi jv-id, dibaca 23 Sep di lomba-transkripsi/RENCANA-V2.md): papan jv v10 0,2335 (#5, inti Qwen)
#   → v13 0,2225 (#3, + Omni-30B LoRA) = **−0,0110 papan**, persis jarak kita ke #1. Dan Jawa TIDAK ada di 10 bahasa resmi
#   Qwen3-Omni, sedangkan Spanyol & Inggris KEDUANYA didukung ⇒ kasus kita lebih baik, bukan lebih buruk.
#   REFRAME: ini BUKAN kelas "tambah keluarga" yang kita buktikan jenuh hari ini (NeMo ZS +0,04). Omni jv = INTI KEDUA
#   YANG DILATIH. Seluruh 18 anggota kolam Qwen kita satu garis keturunan (r2→r3→r3ft) ⇒ kelas ini belum pernah kita uji.
# GERBANG KELAYAKAN (pra-daftar, di nilai_omni.py): LoRA ≤20 WER = LAYAK · 20–30 dgn ZS→LoRA ≥5 poin = RAGU-tapi-lanjut ·
#   >30 atau LoRA tak memperbaiki ZS = TUTUP (jangan belanjakan kemas/FP8). Keputusan pakai/tidak tetap di lengan teks bersih.
# DOKCEK — SEMUA dari sesi jv-id (jangan tulis ulang resepnya):
#   sft_omni.py = SALINAN v2/jobs/latih/70_sft_omni.py (hanya INSTR diganti ke es-en) — pagar SKIP-NAN utuh, tanpa KL, LoRA peft.
#   dekode_omni.py = alur v2/jobs/uji_omni30.py (processor→generate→batch_decode slice; enable_audio_output=False;
#     adapter dipasang ke model penuh vs .thinker DIBACA dari kunci safetensors).
#   venv: torch 2.11.0+cu128 + torchaudio + **torchvision** (processor Omni WAJIB torchvision walau audio saja — 3 probe gagal
#     di jv tanpa ini) + **transformers 5.8.1** + peft 0.20; `experts_implementation=grouped_mm` (fwd+bwd 8 klip 0,87 dtk vs eager 6,9).
#   FA2 dari WHEEL PREBUILT mjun0812 v0.9.4 (+cu128torch2.11-cp312) dipasang --no-deps + einops (aturan keras user: sdpa haram).
#   lr: 1e-4 memicu NaN di jv (step ~65) → dipakai **3e-5** (tercatat stabil 0 NaN). LoRA r=64 α=128 dropout 0,05, atensi TEKS saja
#     (regex mengecualikan audio_tower/visual — regex '^(?!...)' TIDAK bekerja di peft utk membekukan audio tower, jadi jangan
#     mengklaim audio tower beku; kita memakai default mereka apa adanya).
#   Model 66 GB → volume ≥300 GB. GPU: RTX PRO 6000 96 GB cukup (aturan user: jangan Hopper bila RTX PRO sanggup).
# Env: RUNID (wajib), EPOCHS (1), LR (3e-5), BS (2), GA (8), LORA_R (64), BATCH_DEK (2), ZS_SAJA (0 = latih+dekode; 1 = ZS saja).
# Marker OMNI_ES_DONE/FAIL-<RUNID>. RESUME: unduhan ber-.ok, jendela data, checkpoint waktu 5 mnt, hyp per klip.
# SMOKE: 2 step latih + dekode 2 klip sebelum kerja penuh.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=omni_es; S3=s3://lomba-arsip-khafid-2026/lomba/es; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME/$RUNID
VO=/data/venv_omni; MO=/data/models/qwen3_omni30b; AD=/data/train/omni_lora_$RUNID
EPOCHS="${EPOCHS:-1}"; LR="${LR:-3e-5}"; BS="${BS:-2}"; GA="${GA:-8}"; LORA_R="${LORA_R:-64}"; BATCH_DEK="${BATCH_DEK:-2}"; ZS_SAJA="${ZS_SAJA:-0}"
# 23 Sep (ronde-2): lengan B jv = LoRA experts r8 + atensi r64, dropout 0, lr 1e-4 (jv: −0,72 inti · −0,13 paket). Default 0 = ronde-1 persis.
LORA_EXPERTS="${LORA_EXPERTS:-0}"; LORA_R_EXP="${LORA_R_EXP:-8}"; LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
XARGS="--lora_dropout $LORA_DROPOUT"; [ "$LORA_EXPERTS" = 1 ] && XARGS="$XARGS --lora_experts 1 --lora_r_experts $LORA_R_EXP"
# OUT & adapter PER-RUNID (23 Sep): volume spg-omni masih memuat adapter+hyp ronde-1 di path lama; path bersama akan membuat job
#   melewati latih (final ada) atau MELANJUTKAN checkpoint ronde-1 dgn resep lain. Hyp ZS (tak bergantung resep) boleh disalin.
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/OMNI_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive HF_HUB_ENABLE_HF_TRANSFER=1 PYTORCH_ALLOC_CONF=expandable_segments:True
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/OMNI_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || mkfs.ext4 -q -F "$DEV" || fail mkfs; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
resize2fs "$DEV" >/dev/null 2>&1
mkdir -p $OUT; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) epochs=$EPOCHS lr=$LR bs=$BS ga=$GA lora_r=$LORA_R zs_saja=$ZS_SAJA lora_experts=$LORA_EXPERTS r_exp=$LORA_R_EXP dropout=$LORA_DROPOUT"
# 24 Sep (1200a3/1200b4 gagal disk 84G/82G<90G): model sudah di volume ⇒ satu latih terukur memakan ±4–8 GB (0725o3→0945ov) ⇒ ambang 40G
AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); PERLU=200; [ -f $MO/.ok ] && PERLU=40; [ "$AV" -ge $PERLU ] || fail=disk fail "disk /data ${AV}G<${PERLU}G"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
nvidia-smi conf-compute -srs 1 2>/dev/null || true   # obat casmi26 utk GPU .CC; tak berefek di GPU biasa
# 24 Sep (omni_es 2321os GAGAL smoke-latih di 2×RTX PRO): >1 GPU terlihat ⇒ HF Trainer membungkus DataParallel ⇒ LoRA experts peft rusak
#   ("no parameter down_proj"). Latih/dekode hanya di GPU 0 (setara runtime juri 1 GPU).
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0 && echo "[$(date -u +%H:%M:%S)] GPU $NGPU terlihat → CUDA_VISIBLE_DEVICES=0"
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); [ "$VRAM" -ge 80000 ] || fail "vram-kurang ${VRAM}MiB (butuh >=80 GB utk 30B bf16)"
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y ffmpeg python3-venv python3-dev build-essential >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done; [ $ok = 1 ] || fail deps-apt
# venv: SATU perintah pip utk torch+torchaudio+torchvision dari indeks yang sama (pelajaran jv: torchvision WAJIB utk processor Omni)
[ -f $VO/.ok ] || { rm -rf $VO; python3 -m venv $VO && $VO/bin/pip install -q --upgrade pip && \
  $VO/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VO/bin/pip install -q "transformers==5.8.1" "peft==0.20.0" accelerate datasets soundfile librosa safetensors numpy "huggingface_hub[hf_transfer]" && \
  $VO/bin/pip install -q --no-deps "$FA_WHL" && $VO/bin/pip install -q einops && touch $VO/.ok; } || fail deps-pip
[ "$LORA_EXPERTS" = 1 ] && { $VO/bin/python -c "import peft,sys; sys.exit(peft.__version__ < '0.21')" || $VO/bin/pip install -q "peft>=0.21" || fail pip-peft021; }
$VO/bin/python -c "import torch, torchvision, transformers, peft, flash_attn; from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor; assert torch.cuda.is_available(); print('deps', torch.__version__, transformers.__version__, peft.__version__, flash_attn.__version__)" >> $LOG 2>&1 || fail deps-impor
cd $JOB; source ./lib_job.sh || fail lib-job
say "bahan: model Omni 30B (±66 GB) + audio Bangor + devset"
[ -f $MO/.ok ] || { $VO/bin/python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-Omni-30B-A3B-Instruct', local_dir='$MO', ignore_patterns=['*.mp4','figures/*'])" >> $LOG 2>&1 && touch $MO/.ok; } || fail unduh-omni
[ -f /data/miami/.ok ] || { MSZ=$(aws s3 ls "$S3L/miami/miami.tar.gz" $REG | awk '{print $3}'); [ -n "$MSZ" ] || fail ukuran-miami; mkdir -p /data/miami && lj_unduh_besar "$S3L/miami/miami.tar.gz" /data/miami.tar.gz "$MSZ" "$REG" && tar -xzf /data/miami.tar.gz -C /data/miami && rm -f /data/miami.tar.gz && touch /data/miami/.ok; } || fail data-miami
[ -f /data/dev/.ok ] || { lj_unduh_besar "$S3/enspa_dev.tar.gz" /data/enspa_dev.tar.gz 17031752 "$REG" && mkdir -p /data/dev && tar -xzf /data/enspa_dev.tar.gz -C /data/dev && touch /data/dev/.ok; } || fail devset
META=$(find /data/dev -name metadata.tsv -print -quit); KL=$(dirname "$(find /data/dev -name '*.mp3' -print -quit)")
[ -n "$META" ] && [ -n "$KL" ] || fail devset-tak-utuh
mkdir -p /data/devwav; for f in $KL/*.mp3; do b=$(basename $f .mp3); [ -f /data/devwav/$b.wav ] || ffmpeg -nostdin -loglevel error -y -i $f -ac 1 -ar 16000 /data/devwav/$b.wav || fail "wav $b"; done
[ "$(ls /data/devwav/*.wav | wc -l)" = 155 ] || fail devwav-bukan-155
say "jendela Bangor 15–40 dtk (48 sesi non-VAL) — data latih yang sama dgn r3"
[ -f /data/qdata/.ok ] || { $VO/bin/python bangun_qwen.py --ujaran $JOB/ujaran.tsv --audio /data/miami --out /data/qdata > $OUT/data.txt 2>&1 && touch /data/qdata/.ok; } || { tail -5 $OUT/data.txt; fail bangun-data; }
grep SELESAI $OUT/data.txt | tee -a $LOG; TB=/data/qdata/train_panjang.jsonl; [ "$(grep -c . $TB)" -ge 2000 ] || fail data-bangor-kurang
# 24 Sep: SYN_TAR (s3://…/synaudio_siap_<RUNID>.tar, lolos QC putar-balik) = teks sintetis berprofil devset (gpt-oss) disuarakan Qwen3-TTS.
#   Tar berisi <RUNID>/train_synaudio_qc.jsonl + <RUNID>/wav/*_16k.wav dgn jalur ABSOLUT /data/synaudio/<RUNID>/… ⇒ diekstrak ke /data/synaudio = jalur cocok.
#   Gerbang: tiap baris manifest punya wav >0 bita; campuran = Bangor + sintetis (trainer mengacak).
if [ -n "${SYN_TAR:-}" ]; then   # 24 Sep: boleh DAFTAR dipisah koma (mis. v2.1 + v2.2 tersesuai); tiap tar diekstrak & digerbang terpisah
  cp $TB /data/qdata/train_syn_$RUNID.jsonl
  for ST1 in $(echo "$SYN_TAR" | tr ',' ' '); do
    SR=$(basename "$ST1" .tar); SR=${SR#synaudio_siap_}
    if [ ! -f /data/synaudio/$SR/.ok ]; then
      SZ=$(aws s3 ls "$ST1" $REG | awk '{print $3}'); [ -n "$SZ" ] && [ "$SZ" -gt 100000000 ] || fail "syn-tar-b2 $SR sz=${SZ:-kosong}"
      lj_unduh_besar "$ST1" /data/syn.tar "$SZ" "$REG" || fail "unduh-syn $SR"; mkdir -p /data/synaudio && tar -xf /data/syn.tar -C /data/synaudio || fail "syn-ekstrak $SR"; rm -f /data/syn.tar
      touch /data/synaudio/$SR/.ok
    fi
    SM=/data/synaudio/$SR/train_synaudio_qc.jsonl; [ "$(grep -c . $SM)" -ge 500 ] || fail "syn-manifest-kurang $SR"
    python3 -c "import json,os,sys; b=[r['audio'] for r in map(json.loads, open('$SM')) if not (os.path.exists(r['audio']) and os.path.getsize(r['audio'])>0)]; print('syn $SR wav hilang', len(b)); sys.exit(1 if b else 0)" | tee -a $LOG || fail "syn-wav-hilang $SR"
    python3 -c "import json; [print(json.dumps(r, ensure_ascii=False)) for r in map(json.loads, open('$SM')) if r['duration'] <= 60]" >> /data/qdata/train_syn_$RUNID.jsonl || fail "gabung-syn $SR"
    say "sintetis $SR: $(grep -c . $SM) klip (durasi ≤60 dtk ikut)"
  done
  TB=/data/qdata/train_syn_$RUNID.jsonl
  say "campuran latih: Bangor $(grep -c . /data/qdata/train_panjang.jsonl) + sintetis = $(grep -c . $TB) baris"
fi
say "dekode ZS (acuan) 155 klip"
ZL=/data/out/$NAME/hyp_dev_omni_zs.tsv; [ ! -s $OUT/hyp_dev_omni_zs.tsv ] && [ -s $ZL ] && [ "$(grep -c . $ZL)" = 155 ] && cp $ZL $OUT/ && say "ZS disalin dari ronde-1 (155 baris)"
[ -s $OUT/hyp_dev_omni_zs.tsv ] && [ "$(grep -c . $OUT/hyp_dev_omni_zs.tsv)" = 155 ] || $VO/bin/python dekode_omni.py --model $MO --wav /data/devwav --out $OUT/hyp_dev_omni_zs.tsv --batch $BATCH_DEK >> $LOG 2>&1 || fail dekode-zs
[ "$(grep -c . $OUT/hyp_dev_omni_zs.tsv)" = 155 ] || fail zs-baris
if [ "$ZS_SAJA" = 1 ]; then cp $OUT/hyp_dev_omni_zs.tsv $OUT/hyp_dev_omni_lora.tsv; say "ZS_SAJA=1 → tahap latih dilewati"; else
  if [ ! -f $OUT/smoke.ok ]; then
    say "SMOKE 2 step latih"; rm -rf /data/train/smoke
    $VO/bin/python sft_omni.py --model_path $MO --train_file $TB --output_dir /data/train/smoke --lr $LR --epochs 1 --max_steps 2 --batch_size 1 --grad_acc 1 --lora_r $LORA_R $XARGS --experts grouped_mm --attn flash_attention_2 --num_workers 2 --save_minutes 60 > $OUT/smoke_train.txt 2>&1 || { tail -30 $OUT/smoke_train.txt; fail smoke-latih; }
    SA=$(dirname "$(find /data/train/smoke -name adapter_model.safetensors -print -quit)"); [ -f "$SA/adapter_model.safetensors" ] || fail smoke-adapter-hilang
    grep -q "LoRA EXPERTS AKTIF" $OUT/smoke_train.txt || [ "$LORA_EXPERTS" != 1 ] || fail smoke-experts-tak-aktif
    $VO/bin/python dekode_omni.py --model $MO --adapter $SA --wav /data/devwav --out $OUT/smoke_dek.tsv --batch 2 --limit 2 --experts grouped_mm > $OUT/smoke_dek.txt 2>&1 || { tail -30 $OUT/smoke_dek.txt; fail smoke-dekode-merge; }
    [ "$(grep -c . $OUT/smoke_dek.tsv)" = 2 ] || fail smoke-dekode-baris; rm -f $OUT/smoke_dek.tsv
    rm -rf /data/train/smoke; touch $OUT/smoke.ok
  fi
  if [ ! -f $AD/final/adapter_model.safetensors ]; then
    say "LATIH LoRA Omni ($(grep -c . $TB) jendela · $EPOCHS ep · lr $LR · bs $BS × ga $GA)"
    ( while sleep 300; do say "DENYUT-LATIH $(grep -oE 'DENYUT step [0-9]+/[0-9]+[^|]*' $OUT/latih.txt 2>/dev/null | tail -1)"; done ) & DL=$!
    $VO/bin/python sft_omni.py --model_path $MO --train_file $TB --output_dir $AD --lr $LR --epochs $EPOCHS --batch_size $BS --grad_acc $GA --lora_r $LORA_R $XARGS --experts grouped_mm --attn flash_attention_2 --num_workers 4 --save_minutes 5 > $OUT/latih.txt 2>&1 || { kill $DL; tail -30 $OUT/latih.txt; fail latih; }
    kill $DL 2>/dev/null
  fi
  [ -f $AD/final/adapter_model.safetensors ] || fail adapter-hilang
  aws s3 sync $AD/final "$OUTS3/omni_lora/" $REG --only-show-errors || fail s3-adapter
  say "dekode LoRA 155 klip"
  [ -s $OUT/hyp_dev_omni_lora.tsv ] && [ "$(grep -c . $OUT/hyp_dev_omni_lora.tsv)" = 155 ] || $VO/bin/python dekode_omni.py --model $MO --adapter $AD/final --wav /data/devwav --out $OUT/hyp_dev_omni_lora.tsv --batch $BATCH_DEK --experts grouped_mm >> $LOG 2>&1 || fail dekode-lora
  [ "$(grep -c . $OUT/hyp_dev_omni_lora.tsv)" = 155 ] || fail lora-baris
fi
$VO/bin/python nilai_omni.py $OUT "$META" > $OUT/nilai.txt 2>&1 || { tail -10 $OUT/nilai.txt; fail nilai; }
cat $OUT/nilai.txt >> $LOG
NH=$(ls $OUT/hyp_dev_omni_*.tsv | wc -l); [ "$NH" = 2 ] || fail "hyp-kurang n=$NH"
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$NH $(grep VONIS $OUT/nilai.txt | cut -c1-200) runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/OMNI_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NH"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
