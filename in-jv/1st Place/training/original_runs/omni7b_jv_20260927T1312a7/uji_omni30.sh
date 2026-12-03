#!/bin/bash
# UJI-OMNI30 — probe ZERO-SHOT Qwen3-Omni-30B-A3B-Instruct (Apache-2.0) pada dev 372 klip (perintah user 13 Sep: "uji model 30b").
# HIPOTESIS (ditulis SEBELUM terbang): model dasar kelas 30B (MoE, 3B aktif) yang mendukung Indonesia (Jawa tidak resmi)
#   zero-shot memberi WER dev ≤0,2526 (= Qwen3-ASR-1.7B base zero-shot). VONIS: ≤0,2526 → layak SFT/LoRA (lead 30B hidup);
#   0,2526–0,30 → hanya kandidat anggota kolam; >0,30 → lead 30B DITUTUP. Angka dibandingkan pada normalisasi resmi
#   (hyp normalize_text(k4(k3)), ref normalize_text) DAN normalisasi polos, keduanya dicatat.
# Env: RUNID (wajib). Marker UJI_OMNI30_DONE/FAIL-<RUNID>. Perkiraan: unduh 70 GB + 372 klip greedy ≈ 45–75 mnt RTXPRO 96 GB.
# Volume: baru (lit-v2-omni30, 200 GB) — semua volume lama sudah dihapus 13 Sep; job ini MANDIRI (venv + devset + model sendiri).
#
# DOKCEK (13 Sep 2026, dibaca dari sumber sebelum menulis berkas ini):
#  - Kartu HF Qwen/Qwen3-Omni-30B-A3B-Instruct: Apache-2.0; kelas Qwen3OmniMoeForConditionalGeneration + Qwen3OmniMoeProcessor;
#    alur resmi: text=processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False); audios,_,_=process_mm_info(conv,
#    use_audio_in_video=...) (paket qwen-omni-utils); inputs=processor(text=text, audio=audios, return_tensors='pt', padding=True);
#    model.generate(**inputs, ...); decode text_ids.sequences[:, input_len:]. Bahasa suara masuk: Indonesia YA, Jawa TIDAK terdaftar.
#    VRAM BF16 ≥78,85 GB (audio 15 dtk) → RTX PRO 6000 96 GB dipilih (A100 80 GB terlalu mepet).
#  - Dokumen HF transformers model_doc/qwen3_omni_moe: enable_audio_output=False saat from_pretrained (hemat ±2 GB, tanpa talker);
#    generate(..., return_audio=False) → hanya teks. Rilis transformers v4.57.0: "Adding support for Qwen3Omni (#41025)" →
#    transformers 4.57.6 (pin runtime resmi) SUDAH memuat kelas ini; job memakai pin yang sama demi uji kelayakan runtime.
#  - Runtime resmi (docs/mdc/format-kode.txt 13 Sep): Python 3.12, 1×A100 80 GB, 24 vCPU, 220 GB RAM, 2 jam, tanpa jaringan,
#    tanpa batas ukuran zip tertulis. Feasibility submisi dinilai TERPISAH setelah probe (muat 60 GB bobot di 80 GB).
#  - Dev set: s3://lomba-arsip-khafid-2026/lomba/devset.tar.gz (sha256 prefix effcb1b34991e3ba; f1_base_dev.sh), isi
#    indonesian_dev/clips/*.mp3 (372). Referensi + id: s3 lomba/v2/uji_pemilih/dev_all.jsonl {id, audio=/data/wav/dev/<id>.wav, ref, duration}.
#  - Struktur mount/disk/marker/DENYUT-DISK/poweroff disalin dari jobs/uji_q06_nbest.sh (terbang 13 Sep 03:00).
set -u
RUNID="${RUNID:?RUNID wajib}"; LIMIT="${LIMIT:-0}"; MID="${MID:-Qwen/Qwen3-Omni-30B-A3B-Instruct}"
NAME=uji_omni30; S3=s3://lomba-arsip-khafid-2026/lomba/v2; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out/uji_omni30
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/UJI_OMNI30_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
# --- volume data ---
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""
for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk
blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV (volume baru, blkid kosong)"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT /data/out; AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk /data ${AVAIL}G<25G"
say "volume $DEV di /data, sisa ${AVAIL}G"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
# --- deps (venv mandiri; pin transformers = runtime resmi) ---
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y ffmpeg python3-venv python3-dev >/dev/null 2>&1 || fail apt
nvidia-smi -L || fail deps-gpu
cek_venv(){ /data/venv_omni/bin/python -c "import torch, torchvision, transformers, soundfile, numpy; from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor; from transformers import AutoVideoProcessor; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; print('deps ok torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"; }
if ! cek_venv; then
  say "venv_omni belum sah → pasang"; rm -rf /data/venv_omni; python3 -m venv /data/venv_omni && /data/venv_omni/bin/pip install -q --upgrade pip && \
  /data/venv_omni/bin/pip install -q "torch==2.11.0" "torchaudio==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128 && \
  # 13 Sep run 1040om FAIL smoke-rc: Qwen3OmniMoeProcessor.from_pretrained memuat AutoVideoProcessor yang MEWAJIBKAN torchvision
  # (walau kita hanya memberi audio). DOKCEK 13 Sep 11:00 (permintaan user "cek internet"): tabel kompatibilitas README pytorch/vision:
  # torch 2.11 ↔ torchvision 0.26; indeks cu128 memuat 0.26.0+cu128 cp312 → DIPIN 0.26.0 (bukan dibiarkan pip memilih).
  /data/venv_omni/bin/pip install -q "transformers==4.57.6" "accelerate" "soundfile" "librosa" "numpy" "huggingface_hub" || fail pip
  # 13 Sep (run 0950om FAIL: audioread; run 1000om FAIL: torchvision): paket `qwen-omni-utils` mengimpor dependensi yang tidak
  # dideklarasikannya (audioread, torchvision, av …) → DIBUANG. Audio dibaca sendiri dengan soundfile (wav 16 kHz mono) dan diberikan
  # ke processor sebagai array numpy — persis bentuk yang dikembalikan process_mm_info menurut kartu model. Nol dependensi liar.
  cek_venv || fail deps-versi
fi
export PATH=/data/venv_omni/bin:$PATH; export HF_HOME=/data/hf
pip freeze > $OUT/freeze-omni30.txt
# --- dev set: mp3 → wav 16k mono di /data/wav/dev/<id>.wav (path yang dipakai dev_all.jsonl) ---
aws s3 cp $S3/uji_pemilih/dev_all.jsonl $OUT/dev_all.jsonl $REG --only-show-errors || fail unduh-dev-jsonl
if [ ! -f /data/wav/dev/.ok ]; then
  mkdir -p /data/raw /data/wav/dev
  aws s3 cp $S3L/devset.tar.gz /data/raw/devset.tar.gz $REG --only-show-errors || fail s3-devset
  echo "$(sha256sum /data/raw/devset.tar.gz | cut -c1-16)" | grep -q effcb1b34991e3ba || fail devset-sha
  rm -rf /data/raw/devset && mkdir -p /data/raw/devset && tar xzf /data/raw/devset.tar.gz -C /data/raw/devset || fail untar
  CL=/data/raw/devset/indonesian_dev/clips; [ "$(ls $CL/*.mp3 | wc -l)" = 372 ] || fail devset-count
  for f in $CL/*.mp3; do b=$(basename "$f" .mp3); ffmpeg -nostdin -loglevel error -y -i "$f" -ac 1 -ar 16000 -c:a pcm_s16le "/data/wav/dev/$b.wav" || fail "ffmpeg-$b"; done
  [ "$(ls /data/wav/dev/*.wav | wc -l)" = 372 ] || fail wav-count
  python - <<'PY' || fail wav-path-cocok
import json, os
rows=[json.loads(l) for l in open('/data/out/uji_omni30/dev_all.jsonl', encoding='utf-8') if l.strip()]
hilang=[r['audio'] for r in rows if not os.path.exists(r['audio'])]
assert not hilang, ('path audio dev_all tidak ada di /data/wav/dev', len(hilang), hilang[:2])
print('wav dev cocok dgn dev_all.jsonl:', len(rows))
PY
  touch /data/wav/dev/.ok; rm -f /data/raw/devset.tar.gz
fi
# --- model (unduh sekali; resume lintas instance lewat snapshot_download) ---
M=/data/models/omni30
if [ ! -f $M/.complete ]; then
  AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 90 ] || fail=disk fail "disk /data ${AVAIL}G<90G utk model 30B"
  say "unduh $MID → $M"; mkdir -p $M
  python - <<PY || fail unduh-model
from huggingface_hub import snapshot_download
p = snapshot_download("$MID", local_dir="$M", max_workers=16)
print('unduh selesai', p)
PY
  [ -f $M/config.json ] || fail model-config; touch $M/.complete
fi
say "model: $(du -sh $M | cut -f1) $(ls $M | wc -l) berkas"
# --- SMOKE 2 klip, semua tahap (muat model + dekode + eval) ---
say SMOKE; rm -rf $OUT/smoke; mkdir -p $OUT/smoke
python /root/job/uji_omni30.py --model $M --dev $OUT/dev_all.jsonl --out $OUT/smoke --limit 2 >> $LOG 2>&1 || fail smoke-rc
[ -f $OUT/smoke/eval_omni30.json ] || fail smoke-eval
python -c "
import json; e=json.load(open('$OUT/smoke/eval_omni30.json')); assert e['n']==2, e; assert all(v['n']==2 for v in e['varian'].values()), e; print('smoke OK', {k:(v['wer_resmi'],v['wer_polos']) for k,v in e['varian'].items()})
" >> $LOG 2>&1 || fail smoke-isi
# --- FULL (resume per klip per varian di dalam skrip python) ---
say FULL; [ "$LIMIT" != 0 ] && LIM="--limit $LIMIT" || LIM=""
python /root/job/uji_omni30.py --model $M --dev $OUT/dev_all.jsonl --out $OUT $LIM >> $LOG 2>&1 || fail full-rc
[ -f $OUT/eval_omni30.json ] || fail full-eval
N=$(python -c "import json; print(json.load(open('$OUT/eval_omni30.json'))['n'])"); [ "$N" -ge 300 ] || fail "hasil hanya $N klip"
RINGKAS=$(python -c "
import json; e=json.load(open('$OUT/eval_omni30.json')); print(' '.join(f\"{k}:resmi={v['wer_resmi']:.4f}/polos={v['wer_polos']:.4f}\" for k,v in e['varian'].items()))")
kill $SYNC 2>/dev/null
aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$N model=$MID $RINGKAS runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/UJI_OMNI30_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N $RINGKAS"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
