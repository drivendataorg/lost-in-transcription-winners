#!/bin/bash
# DUMP-OMNI7B-SEG (17 Sep 2026 23:45 WIB, goal ≤0,2175) — pembanding omniASR-LLM-7B_v2 vs 3B (v1) sbg anggota ROVER, jalur paket (unit ≤28 dtk).
# Alasan: 3B dipilih krn SATU-SATUNYA varian omniASR yang pernah diukur di dev (o1 28 Agu) + rujukan dev = draf 3B; 7B_v2 BELUM PERNAH diukur → ukur, jangan asumsikan.
# Bahan: port 7B_v2 Nahuatl (akun sama; fidelitas 6/6; B2 lomba/nah/hf_omni7b, 15,6 GB) + tokenizer written_v2 (job dir). lang_ids port hanya azz/nhw/nhi →
#   jav_Latn = 623 dari languges_lookup_table.parquet omnilingual-asr 0.2.0 (index+1; tabel yang SAMA memberi azz 104 · nhw 1073 · nhi 1069 = cocok config port).
# Volume lit-v2-fw (sesudah UJI_FW 2305fw DONE: wav dev 16k + manifest). venv_port torch 2.8 cu128 + transformers 4.57.6 (= port_omni3b).
# DOKCEK: omnilingual-asr 0.2.0 factory.py (lang_mapping = lookup parquet index+1), config.py (_7b_llama_v2), kartu rc_models_v2 (tokenizer written_v2).
# Env: RUNID. Marker DUMP_OMNI7B_SEG_DONE/FAIL-<RUNID>.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=dump_omni7b_seg; S3=s3://lomba-arsip-khafid-2026/lomba/v2; S3N=s3://lomba-arsip-khafid-2026/lomba/nah
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out/dump_omni7b_seg_$RUNID; PORT=/data/models/hf_omni7b; J=/root/job/port_omni3b
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/DUMP_OMNI7B_SEG_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
source /root/job/lib_job.sh
lj_mount
mkdir -p $OUT /data/out /data/models
aws s3 ls "$MARK/DUMP_OMNI7B_SEG_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
lj_disk_gate 25 "port 7B bf16 15,6 GB + venv"
say deps; lj_deps_dasar; nvidia-smi -L || fail deps-gpu
DEVM=/data/manifest/dev_all_nbest.jsonl   # 19 Sep: volume baru → dibangun sendiri di bawah (blok nbest_omni_vllm.sh), bukan syarat volume lama
# 19 Sep 11:45: gerbang wav dipindah ke SESUDAH blok penyiapan devset (1140o7 FAIL wav dev 0<372 di volume baru)
[ -f /root/job/kemas/lib_segmen.py ] || fail lib-segmen-tak-ada
SPM=$J/omniASR_tokenizer_written_v2.model; [ -f $SPM ] || fail spm-tak-ada
cek_port(){ /data/venv_port/bin/python -c "import torch, transformers, safetensors, sentencepiece, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; print('deps port ok', torch.__version__, transformers.__version__)"; }
if ! cek_port 2>/dev/null; then
  say "venv_port → pasang"; rm -rf /data/venv_port; python3 -m venv /data/venv_port && /data/venv_port/bin/pip install -q --upgrade pip || fail venv-port
  /data/venv_port/bin/pip install -q "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch-port
  lj_pip /data/venv_port "transformers==4.57.6" "safetensors" "sentencepiece" "soundfile" "numpy"
  cek_port || fail deps-port
fi
# 19 Sep (wasit-lipat, jalan paralel di volume sendiri): devset + manifest + wav 16k (salinan blok nbest_omni_vllm.sh 17 Sep; SEMUA wav dibuka)
S3N0=s3://lomba-arsip-khafid-2026/lomba; mkdir -p /data/manifest /data/wav/dev
if [ "$(ls /data/raw_devset/indonesian_dev/clips 2>/dev/null | wc -l)" != 372 ]; then
  aws s3 cp "$S3N0/devset.tar.gz" /data/devset.tar.gz $REG --only-show-errors || fail s3-devset
  rm -rf /data/raw_devset; mkdir -p /data/raw_devset; tar -xzf /data/devset.tar.gz -C /data/raw_devset || fail untar-devset; rm -f /data/devset.tar.gz
fi
[ -f $DEVM ] || aws s3 cp "$S3/uji_pemilih/dev_all.jsonl" $DEVM $REG --only-show-errors || fail s3-manifest
command -v ffmpeg >/dev/null || { export DEBIAN_FRONTEND=noninteractive; apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y ffmpeg >/dev/null 2>&1 || fail apt-ffmpeg; }
/data/venv_port/bin/python - <<'PYW' || fail konversi-wav
import json, os, subprocess, soundfile as sf
rows = [json.loads(l) for l in open('/data/manifest/dev_all_nbest.jsonl') if l.strip()]
src = {os.path.splitext(f)[0]: os.path.join('/data/raw_devset/indonesian_dev/clips', f) for f in os.listdir('/data/raw_devset/indonesian_dev/clips')}
for r in rows:
    dst = r['audio']; k = os.path.splitext(os.path.basename(dst))[0]; assert dst.startswith('/data/wav/dev/'), dst
    if not (os.path.exists(dst) and os.path.getsize(dst) > 1000): subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src[k], '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', dst], check=True)
for r in rows: i_ = sf.info(r['audio']); assert i_.samplerate == 16000 and i_.channels == 1 and i_.frames > 16000, r['audio']
print('wav dev', len(rows), 'dibuka OK', flush=True)
PYW
NW=$(ls /data/wav/dev/*.wav 2>/dev/null | wc -l); [ "$NW" -ge 372 ] || fail "wav dev $NW<372"
if [ ! -f $PORT/.complete ]; then
  say "unduh port 7B_v2 dari B2"; mkdir -p $PORT; aws s3 sync $S3N/hf_omni7b $PORT $REG --only-show-errors || fail unduh-port
  UK=$(du -sb $PORT | cut -f1); [ "$UK" -gt 15600000000 ] || fail "port-kecil $UK"; touch $PORT/.complete
fi
# lang_ids: tambah jav_Latn 623 (tabel resmi) — asersi silang: id Nahuatl di config HARUS sama dgn tabel
/data/venv_port/bin/python - $PORT/omni_config.json <<'PY' || fail lang-id
import json, sys
p = sys.argv[1]; c = json.load(open(p)); tabel = {'azz_Latn': 104, 'nhw_Latn': 1073, 'nhi_Latn': 1069}
for k, v in tabel.items(): assert c['lang_ids'][k] == v, (k, c['lang_ids'][k], v)
assert c['n_langs'] == 1694, c['n_langs']; c['lang_ids']['jav_Latn'] = 623; c['lang_ids']['ind_Latn'] = 601
json.dump(c, open(p, 'w'), indent=1); print('lang_ids', c['lang_ids'])
PY
# 18 Sep (zip bf16 7B ≈60 GB > gerbang 58 GB): INT8=1 → bobot Linear besar dikuantisasi int8 + skala per baris (omni_hf.kuantisasi_int8, ±½ ukuran),
#   hasil disimpan sbg port TERPISAH + dump dev-nya diukur (harus setara bf16 sebelum dipakai di paket).
if [ "${INT8:-0}" = 1 ]; then
  PORT8=/data/models/hf_omni7b_int8_${INT8_TAG:-v1}   # 18 Sep: tag WAJIB berubah bila resep kuantisasi berubah — 0525q9 memakai ulang bobot 0515q8 → hasil identik menyesatkan
  if [ ! -f $PORT8/omni_config.json ]; then
    say "kuantisasi int8 → $PORT8"; mkdir -p $PORT8
    /data/venv_port/bin/python - "$PORT" "$PORT8" <<'PYQ' >> $LOG 2>&1 || fail kuantisasi
import json, os, shutil, sys, torch
sys.path.insert(0, '/root/job/port_omni3b')
from omni_hf import kuantisasi_int8
from safetensors.torch import load_file, save_file
src, dst = sys.argv[1:3]; sd = {}
for f in sorted(x for x in os.listdir(src) if x.endswith('.safetensors')): sd.update(load_file(os.path.join(src, f)))
q = kuantisasi_int8(sd); n_q = sum(1 for k in q if k.endswith('.q'))
byte_s = sum(v.numel() * v.element_size() for v in sd.values()); byte_q = sum(v.numel() * v.element_size() for v in q.values())
assert n_q > 0 and byte_q < 0.62 * byte_s, (n_q, byte_s, byte_q)
shard, size, n, = {}, 0, 0
for k, v in q.items():
    if size + v.numel() * v.element_size() > 4e9 and shard: save_file(shard, os.path.join(dst, f'model-{n:05d}.safetensors')); n += 1; shard, size = {}, 0
    shard[k] = v.contiguous(); size += v.numel() * v.element_size()
if shard: save_file(shard, os.path.join(dst, f'model-{n:05d}.safetensors'))
c = json.load(open(os.path.join(src, 'omni_config.json'))); c['int8'] = True; json.dump(c, open(os.path.join(dst, 'omni_config.json'), 'w'), indent=1)
for f in os.listdir(src):
    if f.endswith('.model'): shutil.copy(os.path.join(src, f), dst)
print(f'INT8: {n_q} tensor dikuantisasi · {byte_s/1e9:.1f} GB → {byte_q/1e9:.1f} GB · shard {n+1}', flush=True)
PYQ
  fi
  say "port int8: $(du -sh $PORT8 | cut -f1)"
  /data/venv_port/bin/python $J/dump_dev.py --port $PORT8 --spm $SPM --dev $DEVM --out $OUT/int8 --lang jav_Latn --segmen 28 --batch 32 --int8 >> $LOG 2>&1 || fail dump-int8
  N8=$(grep -c . $OUT/int8/hyp_port_jav_Latn_seg28_b32.jsonl); [ "$N8" -ge 372 ] || fail "hyp int8 $N8<372"
  say "unggah port int8 ke B2"; aws s3 sync $PORT8 "$OUTS3/hf_omni7b_int8_${INT8_TAG:-v1}" $REG --only-show-errors || fail s3-int8
  LAJU8=$(grep -a "^HASIL-PORT" $LOG | tail -1 | cut -c12-300)
  kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
  echo "n=$N8 int8=1 port=$OUTS3/hf_omni7b_int8_${INT8_TAG:-v1} laju=$LAJU8 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/DUMP_OMNI7B_SEG_DONE-$RUNID" $REG || fail s3-marker
  say "DONE int8 n=$N8 $LAJU8"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 0
fi
say "dump dev jav_Latn segmen 28 (SMOKE 3 lalu FULL)"
/data/venv_port/bin/python $J/dump_dev.py --port $PORT --spm $SPM --dev $DEVM --out $OUT/smoke --lang jav_Latn --segmen 28 --limit 3 >> $LOG 2>&1 || fail smoke-dump
/data/venv_port/bin/python $J/dump_dev.py --port $PORT --spm $SPM --dev $DEVM --out $OUT --lang jav_Latn --segmen 28 --batch 32 >> $LOG 2>&1 || fail full-dump-batch
/data/venv_port/bin/python $J/dump_dev.py --port $PORT --spm $SPM --dev $DEVM --out $OUT --lang jav_Latn --segmen 28 >> $LOG 2>&1 || fail full-dump-bs1
F=$OUT/hyp_port_jav_Latn_seg28_b32.jsonl; N=$(grep -c . $F); [ "$N" -ge 372 ] || fail "hyp batch $N<372"; [ "$(grep -c . $OUT/hyp_port_jav_Latn_seg28.jsonl)" -ge 372 ] || fail "hyp bs1 <372"
SAMA=$(python3 -c "import json; a={json.loads(l)['id']: json.loads(l)['text'] for l in open('$F')}; b={json.loads(l)['id']: json.loads(l)['text'] for l in open('$OUT/hyp_port_jav_Latn_seg28.jsonl')}; print(sum(a[k]==b[k] for k in b), '/', len(b))"); say "batch vs bs1 teks identik $SAMA"
NU=$(python3 -c "import json; print(sum(json.loads(l)['n_unit'] for l in open('$F')))"); say "unit total $NU"
LAJU=$(grep -a "^HASIL-PORT" $LOG | tail -2 | tr -d "\n" | cut -c12-400)
kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$N unit=$NU batch_vs_bs1=$SAMA laju=$LAJU runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/DUMP_OMNI7B_SEG_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N unit=$NU $LAJU"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
