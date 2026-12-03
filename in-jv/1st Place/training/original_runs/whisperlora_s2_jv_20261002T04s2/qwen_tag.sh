#!/bin/bash
# QWEN-TAG (26 Sep 2026; pra-registrasi RENCANA-V2 "UJI TAG BAHASA QWEN") — dekode Qwen3-ASR per unit di jalur RUNTIME (123_qwen_tag.py) utk 3 tag
# (Indonesian = runtime, Javanese, auto) × model bahan evaluator 97: s2l2 (klip C2), s2l5 (klip C5), pod (372 klip). Blok deps/dev = nbest_qwen.sh (teruji).
# Env: RUNID. Marker QWEN_TAG_DONE/FAIL-<RUNID> (DONE bawa jumlah unit per berkas).
# DOKCEK: 123_qwen_tag.py = salinan tahap_qwen() main_kolam3b.py (qwen-asr 0.0.6 Qwen3ASRModel.from_pretrained + processor + generate greedy, lulus k1 23k1Q);
#   awalan "language X<asr_text>" = format prompt Qwen3-ASR (README QwenLM/Qwen3-ASR: parameter language / None = deteksi otomatis); smoke CPU 3 tag lulus 26 Sep 12:1x.
RUNID="${RUNID:?RUNID wajib}"; NAME=qwen_tag; S3=s3://lomba-arsip-khafid-2026/lomba/v2; S3N=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out/qwen_tag_$RUNID
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/QWEN_TAG_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; [ -d /data/out ] && aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""
for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV (volume baru)"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT /data/out /data/models
aws s3 ls "$MARK/QWEN_TAG_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 30 ] || fail=disk fail "disk ${AVAIL}G<30G (3 model 11,7 GB + venv 8 + dev 0,1)"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -o DPkg::Lock::Timeout=600 -qq update >/dev/null 2>&1; apt-get -o DPkg::Lock::Timeout=600 -qq install -y ffmpeg python3-venv python3-dev >/dev/null 2>&1 || fail apt
nvidia-smi -L || fail deps-gpu
if [ ! -f /data/venv_train/.ok ]; then
  python3 -m venv /data/venv_train && /data/venv_train/bin/pip install -q --upgrade pip && \
  /data/venv_train/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128 && \
  /data/venv_train/bin/pip install -q "transformers==4.57.6" "qwen-asr==0.0.6" "accelerate" "librosa" "soundfile" "numpy" || fail pip
  touch /data/venv_train/.ok
fi
export PATH=/data/venv_train/bin:$PATH; export HF_HOME=/data/hf; export TOKENIZERS_PARALLELISM=false
python -c "import torch, qwen_asr, transformers, librosa; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6'; print('deps ok', torch.__version__)" || fail deps-cuda
python -m pip freeze > $OUT/freeze.txt
# 28 Sep 2026: dump SETIA jalur paket v23-A2-ulang (main_kolam3w): ATTN=flash_attention_2 (wheel prebuilt cu128torch2.11 utk venv ini; di juri +cu130 dari zip) · QB=32 · SORT=1 · TAGS="Indonesian Javanese".
#   Bawaan (kosong) = jalur lama PERSIS (batch 16, tak diurutkan, attn bawaan, 3 tag) → keluaran identik dgn 12qt.
ATTN="${ATTN:-}"; QB="${QB:-16}"; SORT="${SORT:-0}"; TAGS="${TAGS:-Indonesian Javanese auto}"; TAGS="${TAGS//__/ }"   # --env peluncur tanpa spasi → pemisah "__"
FA_WHL="${FA_WHL:-https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl}"
if [ "$ATTN" = flash_attention_2 ]; then
  python -c "import flash_attn" 2>/dev/null || { say "pasang flash-attn wheel prebuilt $FA_WHL"; python -m pip install -q --no-deps "$FA_WHL" && python -m pip install -q einops || fail pip-flash-attn; }
  python -c "import flash_attn, torch; from flash_attn import flash_attn_func; q=torch.randn(1,8,4,64,device='cuda',dtype=torch.bfloat16); flash_attn_func(q,q,q); print('flash_attn', flash_attn.__version__, 'kernel OK')" >> $LOG 2>&1 || fail impor-flash-attn
fi
say "jalur dekode: attn=${ATTN:-bawaan} batch=$QB sort=$SORT tag=$TAGS"
declare -A M=( [s2l2]=$S3/s2_devakhir/20260919T1635q2/final [s2l5]=$S3/s2_devakhir/20260919T1635q5/final [pod]=$S3/t1_teks/20260914T0720t1/final_foldnodev )
for k in s2l2 s2l5 pod; do
  if [ ! -f /data/models/$k/.ok ]; then aws s3 sync "${M[$k]}" /data/models/$k $REG --only-show-errors || fail s3-model-$k; [ -f /data/models/$k/config.json ] || fail model-config-$k; touch /data/models/$k/.ok; fi
done
if [ ! -d /data/dev/indonesian_dev/clips ]; then
  aws s3 cp "$S3N/devset.tar.gz" /data/devset.tar.gz $REG --only-show-errors || fail s3-devset
  mkdir -p /data/dev && tar -xzf /data/devset.tar.gz -C /data/dev || fail untar-devset
fi
[ "$(ls /data/dev/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
J=/root/job/kemas
declare -A IDS=( [s2l2]=$J/ids_lipat2.txt [s2l5]=$J/ids_lipat5.txt [pod]=$J/ids_dev_all.txt )
RINGKAS=""; NTOT=0
for k in s2l2 s2l5 pod; do for t in $TAGS; do
  f=$OUT/${k}_${t}.jsonl
  if [ -s $f ] && [ "$(grep -c . $f)" = "$(grep -c . ${IDS[$k]})" ]; then say "resume: $f ada"; else
    python $J/123_qwen_tag.py --clips /data/dev/indonesian_dev/clips --ids ${IDS[$k]} --model /data/models/$k --tag $t --out $f.tmp --lib $J --qb $QB --attn "$ATTN" $([ "$SORT" = 1 ] && echo --sort) 2>&1 | grep -v -E "^\s*$" | tail -4 >> $LOG
    [ "$(grep -c . $f.tmp)" = "$(grep -c . ${IDS[$k]})" ] || fail "baris-$k-$t"; mv $f.tmp $f
  fi
  NU=$(python -c "import json;print(sum(len(json.loads(l)['u']) for l in open('$f')))"); RINGKAS="$RINGKAS ${k}_${t}=$NU"; NTOT=$((NTOT+NU)); say "$k $t unit $NU"
done; done
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "DONE n=$NTOT$RINGKAS runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/QWEN_TAG_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NTOT$RINGKAS"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
