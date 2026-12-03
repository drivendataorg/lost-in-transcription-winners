#!/bin/bash
# SFT-OMNI — GERBANG 1 LoRA Qwen3-Omni-30B-A3B-Instruct (thinker) utk ASR jv-id, di volume lit-v2-omni30 (model 66 GB + venv_omni + wav/manifest d1_prep).
# HIPOTESIS (ditulis sebelum terbang, 13 Sep 12:15): zero-shot dev varian jvid **0,2182** (resmi 0,2404); 1.7B SFT fondasi-D 0,2082.
#   LoRA atensi r=32, 1 epoch pada ±24 rb klip ASLI (jember slr35 slr41 cv_jv + cv_id dibatasi v5), prompt = jvid → VONIS dev (k3k4, varian jvid):
#   ≤0,2000 → lead 30B KUAT (≥0,8 poin di bawah fondasi-D): lanjut data penuh (jatengsin3/u0b/podcast/sintetis tersaring) 2–3 epoch + buka audio tower;
#   0,2000–0,2150 → sedang: satu putaran lagi (audio tower dibuka, lr) sebelum vonis; >0,2150 → SFT tak menambah apa pun di atas zero-shot → DITUTUP.
# Juga diukur: laju dekode batch (BS_EVAL) utk kelayakan runtime 2 jam (2.118 klip).
# Env: RUNID (wajib), EPOCHS (1), LR (1e-4), BS (2), GA (4), LORA_R (32), MAX_ROWS (0=semua), BS_EVAL (4), SUMBER_LATIH (jember__slr35__slr41__cv_jv__cv_id).
# Marker SFT_OMNI_DONE/FAIL-<RUNID>. Resume: checkpoint waktu 5 mnt (.complete, buka-isi) + eval per klip (uji_omni30.py).
# DOKCEK (13 Sep): lihat kepala latih/70_sft_omni.py dan uji_omni30.sh (processor/generate/enable_audio_output); peft get_peft_model +
#   PeftModel.from_pretrained(...).merge_and_unload() (docs peft "merge_and_unload"); manifest d1_prep: kolom audio($LIT_DATA/wav/<sumber>/…), ref, duration, sumber.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; EPOCHS="${EPOCHS:-1}"; LR="${LR:-1e-4}"; BS="${BS:-2}"; GA="${GA:-4}"; LORA_R="${LORA_R:-32}"; MAX_ROWS="${MAX_ROWS:-0}"; BS_EVAL="${BS_EVAL:-4}"
SUMBER_LATIH="${SUMBER_LATIH:-jember__slr35__slr41__cv_jv__cv_id}"; SUMBER_LATIH="${SUMBER_LATIH//__/ }"
NAME=sft_omni; S3=$LIT_STORE/lomba/v2; REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out/sft_omni_$RUNID; M=$LIT_DATA/models/omni30; TR=$LIT_DATA/train/omni_$RUNID
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/SFT_OMNI_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
mkdir -p $OUT $LIT_DATA/out $TR; AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<25G"
say "volume $LIT_DATA, sisa ${AVAIL}G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
# --- deps: venv_omni dari probe + peft + datasets ---
say deps; nvidia-smi -L || fail deps-gpu
[ -x $LIT_DATA/venv_omni/bin/python ] || fail venv-omni-tidak-ada
export PATH=$LIT_DATA/venv_omni/bin:$PATH; export HF_HOME=$LIT_DATA/hf
python -c "import peft, datasets" 2>/dev/null || pip install -q "peft" "datasets" || fail pip-peft
python - <<'PY' || fail deps-cek
import torch, torchvision, transformers, peft, datasets, soundfile
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
assert torch.cuda.is_available() and transformers.__version__ == '4.57.6'
print('deps ok torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, torch.cuda.get_device_name(0))
PY
pip freeze > $OUT/freeze-sft-omni.txt
[ -f $M/.complete ] || fail model-omni30-belum-ada
# --- manifest latih: train_full d1_prep → buang dev → pilih sumber → BATASI cv_id (daftar v5, sama dgn t0) ---
[ -f $LIT_DATA/manifest/train_full.jsonl ] || fail "manifest train_full belum ada (jalankan d1_prep di volume ini)"
lit_s3 cp $S3/raw/cv_id_v5_ids.txt $LIT_DATA/manifest/batasi_ids.txt $REG --only-show-errors || fail batasi-unduh
python - "$SUMBER_LATIH" <<'PY' || fail manifest-latih
import json, sys, os
D = os.environ['LIT_DATA']
sumber = set(sys.argv[1].split()); ids = {l.strip() for l in open(f'{D}/manifest/batasi_ids.txt') if l.strip()}
rows = [json.loads(l) for l in open(f'{D}/manifest/train_full.jsonl', encoding='utf-8') if l.strip()]
assert not any(r.get('sumber') == 'dev' and 'dev' in sumber for r in rows)
out = []; per = {}
for r in rows:
    s = r.get('sumber');
    if s == 'dev' or s not in sumber: continue
    if s == 'cv_id' and r['id'] not in ids: continue
    assert (r.get('ref') or '').strip(), ('ref kosong', r['id']); assert os.path.exists(r['audio']), r['audio']
    out.append(r); per[s] = per.get(s, 0) + 1
assert len(out) >= 1000, len(out)
open(f'{D}/manifest/omni_latih.jsonl', 'w', encoding='utf-8').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in out)
print('manifest latih omni:', len(out), 'baris', per)
PY
NL=$(grep -c . $LIT_DATA/manifest/omni_latih.jsonl); say "latih $NL baris (MAX_ROWS=$MAX_ROWS)"
# --- dev (untuk eval): dev_all.jsonl + wav dev (dari probe) ---
lit_s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev; [ -f $LIT_DATA/wav/dev/.ok ] || fail wav-dev-tidak-ada
# --- SMOKE: 4 langkah latih (8 baris) + eval 2 klip dgn adapter ---
say SMOKE; rm -rf "${TR:?}"/smoke "${OUT:?}"/smoke; mkdir -p $OUT/smoke
python $JOB/latih/70_sft_omni.py --model_path $M --train_file $LIT_DATA/manifest/omni_latih.jsonl --output_dir $TR/smoke --max_steps 4 --max_rows 8 --batch_size 1 --grad_acc 1 --save_minutes 0.05 --log_steps 1 --lora_r "$LORA_R" >> $LOG 2>&1 || fail smoke-latih
[ -f $TR/smoke/final/.complete ] && [ -f $TR/smoke/final/adapter_config.json ] || fail smoke-adapter
python $JOB/uji_omni30.py --model $M --adapter $TR/smoke/final --dev $OUT/dev_all.jsonl --out $OUT/smoke --limit 2 --varian jvid --bs 2 >> $LOG 2>&1 || fail smoke-eval
[ -f $OUT/smoke/eval_omni30.json ] || fail smoke-eval-json
say "SMOKE lulus"
# --- FULL latih (resume otomatis dari checkpoint utuh) ---
if [ -f $TR/full/final/.complete ]; then say "skip-done: adapter final sudah ada"; else
  say "FULL latih epochs=$EPOCHS lr=$LR bs=$BS ga=$GA r=$LORA_R max_rows=$MAX_ROWS"
  python $JOB/latih/70_sft_omni.py --model_path $M --train_file $LIT_DATA/manifest/omni_latih.jsonl --output_dir $TR/full --epochs "$EPOCHS" --lr "$LR" --batch_size "$BS" --grad_acc "$GA" --lora_r "$LORA_R" --max_rows "$MAX_ROWS" --save_minutes 5 --log_steps 10 >> $LOG 2>&1 || fail full-latih
fi
[ -f $TR/full/final/.complete ] || fail final-tidak-utuh
cp -r $TR/full/final $OUT/adapter_final; cp $TR/full/train_info.json $OUT/ 2>/dev/null
# --- EVAL dev 372 dgn adapter, varian resmi, batch BS_EVAL (juga mengukur laju) ---
say "EVAL dev bs=$BS_EVAL"; mkdir -p $OUT/eval
python $JOB/uji_omni30.py --model $M --adapter $TR/full/final --dev $OUT/dev_all.jsonl --out $OUT/eval --varian jvid --bs "$BS_EVAL" >> $LOG 2>&1 || fail eval-rc
[ -f $OUT/eval/eval_omni30.json ] || fail eval-json
RINGKAS=$(python -c "
import json; e=json.load(open('$OUT/eval/eval_omni30.json')); v=e['varian']['jvid']; print(f\"n={v['n']} wer_resmi={v['wer_resmi']:.4f} wer_polos={v['wer_polos']:.4f} sec_total={v['sec_total']} bs={e['bs']}\")")
N=$(python -c "import json; print(json.load(open('$OUT/eval/eval_omni30.json'))['n'])"); [ "$N" -ge 300 ] || fail "eval hanya $N klip"
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "$RINGKAS latih=$NL epochs=$EPOCHS lr=$LR r=$LORA_R runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/SFT_OMNI_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N $RINGKAS"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
