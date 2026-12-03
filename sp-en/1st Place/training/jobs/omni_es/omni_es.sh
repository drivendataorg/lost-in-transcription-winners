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
# Env: RUNID (wajib), KODEK (0; 30 Sep U13: 1 ⇒ augmentasi kodek WhatsApp, P_OPUS 0,5), DEV_FOLD (A|B|full, 26 Sep), DEV_X (3), EPOCHS (1), LR (3e-5), BS (2), GA (8), LORA_R (64), BATCH_DEK (2), ZS_SAJA (0 = latih+dekode; 1 = ZS saja).
# Marker OMNI_ES_DONE/FAIL-<RUNID>. RESUME: unduhan ber-.ok, jendela data, checkpoint waktu 5 mnt, hyp per klip.
# SMOKE: 2 step latih + dekode 2 klip sebelum kerja penuh.
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; NAME=omni_es; S3=$LIT_STORE/lomba/es; S3L=$LIT_STORE/lomba
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME/$RUNID
VO=$LIT_DATA/venv_omni; MO=$LIT_DATA/models/qwen3_omni30b; AD=$LIT_DATA/train/omni_lora_$RUNID
EPOCHS="${EPOCHS:-1}"; LR="${LR:-3e-5}"; BS="${BS:-2}"; GA="${GA:-8}"; LORA_R="${LORA_R:-64}"; BATCH_DEK="${BATCH_DEK:-2}"; ZS_SAJA="${ZS_SAJA:-0}"
# 23 Sep (ronde-2): lengan B jv = LoRA experts r8 + atensi r64, dropout 0, lr 1e-4 (jv: −0,72 inti · −0,13 paket). Default 0 = ronde-1 persis.
LORA_EXPERTS="${LORA_EXPERTS:-0}"; LORA_R_EXP="${LORA_R_EXP:-8}"; LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
# 24 Sep: SEED (bawaan 20260913 = sft_omni.py lama persis) — ulangan run dgn benih lain utk mengukur derau antar-run (A 1215a3 vs ulangan).
SEED="${SEED:-20260913}"
XARGS="--lora_dropout $LORA_DROPOUT"; [ "$LORA_EXPERTS" = 1 ] && XARGS="$XARGS --lora_experts 1 --lora_r_experts $LORA_R_EXP"; XARGS="$XARGS --seed $SEED"
# OUT & adapter PER-RUNID (23 Sep): volume spg-omni masih memuat adapter+hyp ronde-1 di path lama; path bersama akan membuat job
#   melewati latih (final ada) atau MELANJUTKAN checkpoint ronde-1 dgn resep lain. Hyp ZS (tak bergantung resep) boleh disalin.
FA_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/OMNI_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTORCH_ALLOC_CONF=expandable_segments:True
lit_s3 ls "$MARK/OMNI_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
mkdir -p $OUT; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) & SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) seed=$SEED epochs=$EPOCHS lr=$LR bs=$BS ga=$GA lora_r=$LORA_R zs_saja=$ZS_SAJA lora_experts=$LORA_EXPERTS r_exp=$LORA_R_EXP dropout=$LORA_DROPOUT"
# 24 Sep (1200a3/1200b4 gagal disk 84G/82G<90G): model sudah di volume ⇒ satu latih terukur memakan ±4–8 GB (0725o3→0945ov) ⇒ ambang 40G
AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); PERLU=200; [ -f $MO/.ok ] && PERLU=40
# 24 Sep: model GABUNGAN bf16 (omni_merged_*, ±60 GB, buatan omnipak) tak dipakai latih & bisa dibuat ulang dari adapter (FP8-nya di B2) ⇒ dibuang HANYA bila disk kurang
if [ "$AV" -lt $PERLU ]; then for d in $LIT_DATA/omni_merged_*; do [ -d "$d" ] || continue; say "BERSIH gabungan $(basename $d) $(du -sh $d | cut -f1) (disk ${AV}G<${PERLU}G)"; rm -rf "${d:?}"; done; AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); fi
[ "$AV" -ge $PERLU ] || fail=disk fail "disk $LIT_DATA ${AV}G<${PERLU}G"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
# 24 Sep (omni_es 2321os GAGAL smoke-latih di 2×RTX PRO): >1 GPU terlihat ⇒ HF Trainer membungkus DataParallel ⇒ LoRA experts peft rusak
#   ("no parameter down_proj"). Latih/dekode hanya di GPU 0 (setara runtime juri 1 GPU).
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0 && echo "[$(date -u +%H:%M:%S)] GPU $NGPU terlihat → CUDA_VISIBLE_DEVICES=0"
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); [ "$VRAM" -ge 80000 ] || fail "vram-kurang ${VRAM}MiB (butuh >=80 GB utk 30B bf16)"
lit_need_pyh; lit_need uv; lit_need ffmpeg gcc g++ make   # release: checks only, installs nothing
# venv: SATU perintah pip utk torch+torchaudio+torchvision dari indeks yang sama (pelajaran jv: torchvision WAJIB utk processor Omni)
[ -f $VO/.ok ] || { rm -rf "${VO:?}"; lit_venv $VO && $VO/bin/pip install -q --upgrade pip && \
  $VO/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128 && \
  $VO/bin/pip install -q "transformers==5.8.1" "peft==0.20.0" accelerate datasets soundfile librosa safetensors numpy "huggingface_hub[hf_transfer]" && \
  $VO/bin/pip install -q --no-deps "$FA_WHL" && $VO/bin/pip install -q einops && touch $VO/.ok; } || fail deps-pip
[ "$LORA_EXPERTS" = 1 ] && { $VO/bin/python -c "import peft,sys; sys.exit(peft.__version__ < '0.21')" || $VO/bin/pip install -q "peft>=0.21" || fail pip-peft021; }
$VO/bin/python -c "import torch, torchvision, transformers, peft, flash_attn; from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor; assert torch.cuda.is_available(); print('deps', torch.__version__, transformers.__version__, peft.__version__, flash_attn.__version__)" >> $LOG 2>&1 || fail deps-impor
# 24 Sep (ledger reproduksi, celah §8.1 REPRODUKSI-V9): pip freeze penuh diarsipkan di out/ (tersinkron B2), pola jv-id freeze-*.txt
$VO/bin/python -m pip freeze > $OUT/freeze_venv_omni.txt || fail freeze
cd $JOB; source ./lib_job.sh || fail lib-job
say "bahan: model Omni 30B (±66 GB) + audio Bangor + devset"
[ -f $MO/.ok ] || { $VO/bin/python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-Omni-30B-A3B-Instruct', local_dir='$MO', ignore_patterns=['*.mp4','figures/*'])" >> $LOG 2>&1 && touch $MO/.ok; } || fail unduh-omni
[ -f $LIT_DATA/miami/.ok ] || { MSZ=$(lit_s3 ls "$S3L/miami/miami.tar.gz" $REG | awk '{print $3}'); [ -n "$MSZ" ] || fail ukuran-miami; mkdir -p $LIT_DATA/miami && lj_unduh_besar "$S3L/miami/miami.tar.gz" $LIT_DATA/miami.tar.gz "$MSZ" "$REG" && tar -xzf $LIT_DATA/miami.tar.gz -C $LIT_DATA/miami && rm -f $LIT_DATA/miami.tar.gz && touch $LIT_DATA/miami/.ok; } || fail data-miami
[ -f $LIT_DATA/dev/.ok ] || { lj_unduh_besar "$S3/enspa_dev.tar.gz" $LIT_DATA/enspa_dev.tar.gz 17031752 "$REG" && mkdir -p $LIT_DATA/dev && tar -xzf $LIT_DATA/enspa_dev.tar.gz -C $LIT_DATA/dev && touch $LIT_DATA/dev/.ok; } || fail devset
META=$(find $LIT_DATA/dev -name metadata.tsv -print -quit); KL=$(dirname "$(find $LIT_DATA/dev -name '*.mp3' -print -quit)")
[ -n "$META" ] && [ -n "$KL" ] || fail devset-tak-utuh
mkdir -p $LIT_DATA/devwav; for f in $KL/*.mp3; do b=$(basename $f .mp3); [ -f $LIT_DATA/devwav/$b.wav ] || ffmpeg -nostdin -loglevel error -y -i $f -ac 1 -ar 16000 $LIT_DATA/devwav/$b.wav || fail "wav $b"; done
[ "$(ls $LIT_DATA/devwav/*.wav | wc -l)" = 155 ] || fail devwav-bukan-155
say "jendela Bangor 15–40 dtk (48 sesi non-VAL) — data latih yang sama dgn r3"
[ -f $LIT_DATA/qdata/.ok ] || { $VO/bin/python bangun_qwen.py --ujaran $JOB/ujaran.tsv --audio $LIT_DATA/miami --out $LIT_DATA/qdata > $OUT/data.txt 2>&1 && touch $LIT_DATA/qdata/.ok; } || { tail -5 $OUT/data.txt; fail bangun-data; }
grep SELESAI $OUT/data.txt | tee -a $LOG; TB=$LIT_DATA/qdata/train_panjang.jsonl; [ "$(grep -c . $TB)" -ge 2000 ] || fail data-bangor-kurang
# 24 Sep: SYN_TAR (s3://…/synaudio_siap_<RUNID>.tar, lolos QC putar-balik) = teks sintetis berprofil devset (gpt-oss) disuarakan Qwen3-TTS.
#   Tar berisi <RUNID>/train_synaudio_qc.jsonl + <RUNID>/wav/*_16k.wav dgn jalur ABSOLUT $LIT_DATA/synaudio/<RUNID>/… ⇒ diekstrak ke $LIT_DATA/synaudio = jalur cocok.
#   Gerbang: tiap baris manifest punya wav >0 bita; campuran = Bangor + sintetis (trainer mengacak).
if [ -n "${SYN_TAR:-}" ]; then   # 24 Sep: boleh DAFTAR dipisah koma (mis. v2.1 + v2.2 tersesuai); tiap tar diekstrak & digerbang terpisah
  cp $TB $LIT_DATA/qdata/train_syn_$RUNID.jsonl
  for ST1 in $(echo "$SYN_TAR" | tr ',' ' '); do
    SR=$(basename "$ST1" .tar); SR=${SR#synaudio_siap_}
    if [ ! -f $LIT_DATA/synaudio/$SR/.ok ]; then
      SZ=$(lit_s3 ls "$ST1" $REG | awk '{print $3}'); [ -n "$SZ" ] && [ "$SZ" -gt 100000000 ] || fail "syn-tar-b2 $SR sz=${SZ:-kosong}"
      lj_unduh_besar "$ST1" $LIT_DATA/syn.tar "$SZ" "$REG" || fail "unduh-syn $SR"; mkdir -p $LIT_DATA/synaudio && tar -xf $LIT_DATA/syn.tar -C $LIT_DATA/synaudio || fail "syn-ekstrak $SR"; rm -f $LIT_DATA/syn.tar
      touch $LIT_DATA/synaudio/$SR/.ok
    fi
    SM=$LIT_DATA/synaudio/$SR/train_synaudio_qc.jsonl; [ "$(grep -c . $SM)" -ge 500 ] || fail "syn-manifest-kurang $SR"
    python3 -c "import json,os,sys; b=[r['audio'] for r in map(json.loads, open('$SM')) if not (os.path.exists(r['audio']) and os.path.getsize(r['audio'])>0)]; print('syn $SR wav hilang', len(b)); sys.exit(1 if b else 0)" | tee -a $LOG || fail "syn-wav-hilang $SR"
    python3 -c "import json; [print(json.dumps(r, ensure_ascii=False)) for r in map(json.loads, open('$SM')) if r['duration'] <= 60]" >> $LIT_DATA/qdata/train_syn_$RUNID.jsonl || fail "gabung-syn $SR"
    say "sintetis $SR: $(grep -c . $SM) klip (durasi ≤60 dtk ikut)"
  done
  TB=$LIT_DATA/qdata/train_syn_$RUNID.jsonl
  say "campuran latih: Bangor $(grep -c . $LIT_DATA/qdata/train_panjang.jsonl) + sintetis = $(grep -c . $TB) baris"
fi
# 30 Sep (U13, perintah user "gas tuas besar"): KODEK=1 ⇒ salinan BERKODEK tiap baris latih (Bangor + sintetis) lewat buat_kodek.py
#   (rantai wav→opus 24k VoIP→mp3 64k 48 kHz→wav 16k = nota suara WhatsApp uji; nama unik hash jalur) ⇒ kolom audio_aug; latih --p_opus P_OPUS (0,5).
KARGS=""
if [ "${KODEK:-0}" = 1 ]; then
  KM=$LIT_DATA/qdata/train_kodek_$RUNID.jsonl
  [ -s $KM ] || $VO/bin/python $JOB/buat_kodek.py --manifest $TB --out $KM --dir $LIT_DATA/kodek_omni > $OUT/kodek.txt 2>&1 || { tail -8 $OUT/kodek.txt; fail buat-kodek; }
  grep -E "jendela|GAGAL|SELESAI|byt|MB|GB" $OUT/kodek.txt | tail -3 | tee -a $LOG
  [ "$(grep -c . $KM)" = "$(grep -c . $TB)" ] || fail kodek-baris-beda
  TB=$KM; KARGS="--p_opus ${P_OPUS:-0.5}"; say "KODEK: $(grep -c . $TB) baris ber-audio_aug · p_opus ${P_OPUS:-0.5}"
fi
# 26 Sep (perintah user "segala cara"): DEV_FOLD = A|B|full ⇒ tambah contoh devset (sft_es.tar, sha fec026a7…; skema sama dgn r3ft) × DEV_X ke campuran.
#   train_F.jsonl = klip dev penutur LAIN dari eval_F (resep r3ft lipat) ⇒ model DEV_FOLD=F dinilai HANYA di klip eval_F (validasi silang lipatan).
if [ -n "${DEV_FOLD:-}" ]; then
  [ -f $LIT_DATA/sft_es/.ok ] || { lit_s3 cp $S3/sft_es.tar $LIT_DATA/sft_es.tar $REG --only-show-errors && sha256sum $LIT_DATA/sft_es.tar | grep -q "^fec026a7e0ef2745" && tar xf $LIT_DATA/sft_es.tar -C $LIT_DATA && rm -f $LIT_DATA/sft_es.tar && touch $LIT_DATA/sft_es/.ok; } || fail data-dev-sft
  DJ=$LIT_DATA/sft_es/train_$DEV_FOLD.jsonl; [ -s $DJ ] || fail "dev-jsonl-$DEV_FOLD-tak-ada"
  python3 -c "import json,os,sys; b=[r['audio'] for r in map(json.loads, open('$DJ')) if not os.path.exists(r['audio'])]; print('dev wav hilang', len(b)); sys.exit(1 if b else 0)" | tee -a $LOG || fail dev-wav-hilang
  # skema baris = baris Bangor (audio, text, prompt, ref, tag, duration) — load_dataset json menolak kolom campur; ref = teks sesudah <asr_text>
  python3 - $DJ $LIT_DATA/qdata/dev_omni_$DEV_FOLD.jsonl <<'PYD' || fail dev-konversi
import json, sys
n = 0
with open(sys.argv[2], 'w', encoding='utf-8') as f:
    for r in map(json.loads, open(sys.argv[1], encoding='utf-8')):
        ref = (r.get('ref') or r.get('text', '').split('<asr_text>')[-1]).strip(); assert ref and r.get('duration'), 'baris dev tanpa ref/duration'
        f.write(json.dumps({'audio': r['audio'], 'text': 'language English<asr_text>' + ref, 'prompt': '', 'ref': ref, 'tag': 'dev', 'duration': round(float(r['duration']), 2)}, ensure_ascii=False) + '\n'); n += 1
print('dev baris', n)
PYD
  cp $TB $LIT_DATA/qdata/train_dev_$RUNID.jsonl; for k in $(seq 1 ${DEV_X:-3}); do cat $LIT_DATA/qdata/dev_omni_$DEV_FOLD.jsonl >> $LIT_DATA/qdata/train_dev_$RUNID.jsonl; done
  TB=$LIT_DATA/qdata/train_dev_$RUNID.jsonl; say "DEV_FOLD $DEV_FOLD × ${DEV_X:-3}: +$(( $(grep -c . $DJ) * ${DEV_X:-3} )) baris → total $(grep -c . $TB)"
fi
# 26 Sep (resep tahap-2 jv-id): INIT_B2 = adapter awal di B2 (mis. Omni A 1215a3/omni_lora) · DEV_ONLY=1 ⇒ data latih = baris dev lipatan SAJA
#   (jv: dev saja, 8 ep, lr 1e-5, lanjut dari inti tahap-1). Tanpa env = perilaku lama persis.
IARGS=""
if [ -n "${INIT_B2:-}" ]; then
  IA=$LIT_DATA/init_adapter_$(echo "$INIT_B2" | md5sum | cut -c1-10)
  [ -f $IA/adapter_config.json ] || { mkdir -p $IA && lit_s3 sync "$INIT_B2/" $IA/ $REG --only-show-errors; } || fail s3-init-adapter
  [ -f $IA/adapter_config.json ] && [ -f $IA/adapter_model.safetensors ] || fail init-adapter-tak-utuh
  IARGS="--init_adapter $IA"; say "INIT adapter $INIT_B2"
fi
if [ "${DEV_ONLY:-0}" = 1 ]; then
  [ -n "${DEV_FOLD:-}" ] || fail dev-only-tanpa-dev-fold
  TB=$LIT_DATA/qdata/dev_only_$RUNID.jsonl; : > $TB; for k in $(seq 1 ${DEV_X:-1}); do cat $LIT_DATA/qdata/dev_omni_$DEV_FOLD.jsonl >> $TB; done
  say "DEV_ONLY: data latih = dev $DEV_FOLD × ${DEV_X:-1} = $(grep -c . $TB) baris"
fi
say "dekode ZS (acuan) 155 klip"
ZL=$LIT_DATA/out/$NAME/hyp_dev_omni_zs.tsv; [ ! -s $OUT/hyp_dev_omni_zs.tsv ] && [ -s $ZL ] && [ "$(grep -c . $ZL)" = 155 ] && cp $ZL $OUT/ && say "ZS disalin dari ronde-1 (155 baris)"
[ -s $OUT/hyp_dev_omni_zs.tsv ] && [ "$(grep -c . $OUT/hyp_dev_omni_zs.tsv)" = 155 ] || $VO/bin/python dekode_omni.py --model $MO --wav $LIT_DATA/devwav --out $OUT/hyp_dev_omni_zs.tsv --batch $BATCH_DEK >> $LOG 2>&1 || fail dekode-zs
[ "$(grep -c . $OUT/hyp_dev_omni_zs.tsv)" = 155 ] || fail zs-baris
if [ "$ZS_SAJA" = 1 ]; then cp $OUT/hyp_dev_omni_zs.tsv $OUT/hyp_dev_omni_lora.tsv; say "ZS_SAJA=1 → tahap latih dilewati"; else
  if [ ! -f $OUT/smoke.ok ]; then
    say "SMOKE 2 step latih"; rm -rf "${LIT_DATA:?}"/train/smoke
    $VO/bin/python sft_omni.py --model_path $MO --train_file $TB --output_dir $LIT_DATA/train/smoke --lr $LR --epochs 1 --max_steps 2 --batch_size 1 --grad_acc 1 --lora_r $LORA_R $XARGS $KARGS --experts grouped_mm --attn flash_attention_2 --num_workers 2 --save_minutes 60 > $OUT/smoke_train.txt 2>&1 || { tail -30 $OUT/smoke_train.txt; fail smoke-latih; }
    SA=$(dirname "$(find $LIT_DATA/train/smoke -name adapter_model.safetensors -print -quit)"); [ -f "$SA/adapter_model.safetensors" ] || fail smoke-adapter-hilang
    grep -q "LoRA EXPERTS AKTIF" $OUT/smoke_train.txt || [ "$LORA_EXPERTS" != 1 ] || fail smoke-experts-tak-aktif
    $VO/bin/python dekode_omni.py --model $MO --adapter $SA --wav $LIT_DATA/devwav --out $OUT/smoke_dek.tsv --batch 2 --limit 2 --experts grouped_mm > $OUT/smoke_dek.txt 2>&1 || { tail -30 $OUT/smoke_dek.txt; fail smoke-dekode-merge; }
    [ "$(grep -c . $OUT/smoke_dek.tsv)" = 2 ] || fail smoke-dekode-baris; rm -f $OUT/smoke_dek.tsv
    rm -rf "${LIT_DATA:?}"/train/smoke; touch $OUT/smoke.ok
  fi
  if [ ! -f $AD/final/adapter_model.safetensors ]; then
    say "LATIH LoRA Omni ($(grep -c . $TB) jendela · $EPOCHS ep · lr $LR · bs $BS × ga $GA)"
    ( while sleep 300; do say "DENYUT-LATIH $(grep -oE 'DENYUT step [0-9]+/[0-9]+[^|]*' $OUT/latih.txt 2>/dev/null | tail -1)"; done ) & DL=$!
    $VO/bin/python sft_omni.py --model_path $MO --train_file $TB --output_dir $AD $IARGS --lr $LR --epochs $EPOCHS --batch_size $BS --grad_acc $GA --lora_r $LORA_R $XARGS $KARGS --experts grouped_mm --attn flash_attention_2 --num_workers 4 --save_minutes 5 > $OUT/latih.txt 2>&1 || { kill $DL; tail -30 $OUT/latih.txt; fail latih; }
    kill $DL 2>/dev/null
  fi
  [ -f $AD/final/adapter_model.safetensors ] || fail adapter-hilang
  lit_s3 sync $AD/final "$OUTS3/omni_lora/" $REG --only-show-errors || fail s3-adapter
  say "dekode LoRA 155 klip"
  [ -s $OUT/hyp_dev_omni_lora.tsv ] && [ "$(grep -c . $OUT/hyp_dev_omni_lora.tsv)" = 155 ] || $VO/bin/python dekode_omni.py --model $MO --adapter $AD/final --wav $LIT_DATA/devwav --out $OUT/hyp_dev_omni_lora.tsv --batch $BATCH_DEK --experts grouped_mm >> $LOG 2>&1 || fail dekode-lora
  [ "$(grep -c . $OUT/hyp_dev_omni_lora.tsv)" = 155 ] || fail lora-baris
fi
$VO/bin/python nilai_omni.py $OUT "$META" > $OUT/nilai.txt 2>&1 || { tail -10 $OUT/nilai.txt; fail nilai; }
cat $OUT/nilai.txt >> $LOG
NH=$(ls $OUT/hyp_dev_omni_*.tsv | wc -l); [ "$NH" = 2 ] || fail "hyp-kurang n=$NH"
kill $SYNC 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$NH $(grep VONIS $OUT/nilai.txt | cut -c1-200) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/OMNI_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NH"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
