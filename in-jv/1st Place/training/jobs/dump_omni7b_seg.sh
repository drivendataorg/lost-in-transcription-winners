#!/bin/bash
# DUMP-OMNI7B-SEG (17 Sep 2026 23:45 WIB, goal ≤0,2175) — pembanding omniASR-LLM-7B_v2 vs 3B (v1) sbg anggota ROVER, jalur paket (unit ≤28 dtk).
# Alasan: 3B dipilih krn SATU-SATUNYA varian omniASR yang pernah diukur di dev (o1 28 Agu) + rujukan dev = draf 3B; 7B_v2 BELUM PERNAH diukur → ukur, jangan asumsikan.
# Bahan: port 7B_v2 Nahuatl (akun sama; fidelitas 6/6; B2 lomba/nah/hf_omni7b, 15,6 GB) + tokenizer written_v2 (job dir). lang_ids port hanya azz/nhw/nhi →
#   jav_Latn = 623 dari languges_lookup_table.parquet omnilingual-asr 0.2.0 (index+1; tabel yang SAMA memberi azz 104 · nhw 1073 · nhi 1069 = cocok config port).
# Volume lit-v2-fw (sesudah UJI_FW 2305fw DONE: wav dev 16k + manifest). venv_port torch 2.8 cu128 + transformers 4.57.6 (= port_omni3b).
# DOKCEK: omnilingual-asr 0.2.0 factory.py (lang_mapping = lookup parquet index+1), config.py (_7b_llama_v2), kartu rc_models_v2 (tokenizer written_v2).
# Env: RUNID. Marker DUMP_OMNI7B_SEG_DONE/FAIL-<RUNID>.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=dump_omni7b_seg; S3=$LIT_STORE/lomba/v2; S3N=$LIT_STORE/lomba/nah
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out/dump_omni7b_seg_$RUNID; PORT=$LIT_DATA/models/hf_omni7b; J=$JOB/port_omni3b
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/DUMP_OMNI7B_SEG_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; exit 1; }
source $JOB/lib_job.sh
mkdir -p $OUT $LIT_DATA/out $LIT_DATA/models
lit_s3 ls "$MARK/DUMP_OMNI7B_SEG_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
lj_disk_gate 25 "port 7B bf16 15,6 GB + venv"
say deps; lj_deps_dasar; nvidia-smi -L || fail deps-gpu
DEVM=$LIT_DATA/manifest/dev_all_nbest.jsonl   # 19 Sep: volume baru → dibangun sendiri di bawah (blok nbest_omni_vllm.sh), bukan syarat volume lama
# 19 Sep 11:45: gerbang wav dipindah ke SESUDAH blok penyiapan devset (1140o7 FAIL wav dev 0<372 di volume baru)
[ -f $JOB/kemas/lib_segmen.py ] || fail lib-segmen-tak-ada
SPM=$J/omniASR_tokenizer_written_v2.model; [ -f $SPM ] || fail spm-tak-ada
cek_port(){ $LIT_DATA/venv_port/bin/python -c "import torch, transformers, safetensors, sentencepiece, soundfile; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; print('deps port ok', torch.__version__, transformers.__version__)"; }
if ! cek_port 2>/dev/null; then
  say "venv_port → pasang"; rm -rf "${LIT_DATA:?}"/venv_port; lit_venv $LIT_DATA/venv_port && $LIT_DATA/venv_port/bin/pip install -q --upgrade pip || fail venv-port
  $LIT_DATA/venv_port/bin/pip install -q "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch-port
  lj_pip $LIT_DATA/venv_port "transformers==4.57.6" "safetensors" "sentencepiece" "soundfile" "numpy"
  cek_port || fail deps-port
fi
# 19 Sep (wasit-lipat, jalan paralel di volume sendiri): devset + manifest + wav 16k (salinan blok nbest_omni_vllm.sh 17 Sep; SEMUA wav dibuka)
S3N0=$LIT_STORE/lomba; mkdir -p $LIT_DATA/manifest $LIT_DATA/wav/dev
if [ "$(ls $LIT_DATA/raw_devset/indonesian_dev/clips 2>/dev/null | wc -l)" != 372 ]; then
  lit_s3 cp "$S3N0/devset.tar.gz" $LIT_DATA/devset.tar.gz $REG --only-show-errors || fail s3-devset
  rm -rf "${LIT_DATA:?}"/raw_devset; mkdir -p $LIT_DATA/raw_devset; tar -xzf $LIT_DATA/devset.tar.gz -C $LIT_DATA/raw_devset || fail untar-devset; rm -f $LIT_DATA/devset.tar.gz
fi
[ -f $DEVM ] || lit_s3 cp "$S3/uji_pemilih/dev_all.jsonl" $DEVM $REG --only-show-errors || fail s3-manifest
lit_need ffmpeg   # system packages are checked, not installed
$LIT_DATA/venv_port/bin/python - <<'PYW' || fail konversi-wav
import json, os, subprocess, soundfile as sf
D = os.environ['LIT_DATA']
rows = [json.loads(l) for l in open(f'{D}/manifest/dev_all_nbest.jsonl') if l.strip()]
src = {os.path.splitext(f)[0]: os.path.join(f'{D}/raw_devset/indonesian_dev/clips', f) for f in os.listdir(f'{D}/raw_devset/indonesian_dev/clips')}
for r in rows:
    dst = r['audio']; k = os.path.splitext(os.path.basename(dst))[0]; assert dst.startswith(f'{D}/wav/dev/'), dst
    if not (os.path.exists(dst) and os.path.getsize(dst) > 1000): subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src[k], '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', dst], check=True)
for r in rows: i_ = sf.info(r['audio']); assert i_.samplerate == 16000 and i_.channels == 1 and i_.frames > 16000, r['audio']
print('wav dev', len(rows), 'dibuka OK', flush=True)
PYW
NW=$(ls $LIT_DATA/wav/dev/*.wav 2>/dev/null | wc -l); [ "$NW" -ge 372 ] || fail "wav dev $NW<372"
if [ ! -f $PORT/.complete ]; then
  say "unduh port 7B_v2 dari B2"; mkdir -p $PORT; lit_s3 sync $S3N/hf_omni7b $PORT $REG --only-show-errors || fail unduh-port
  UK=$(du -sb $PORT | cut -f1); [ "$UK" -gt 15600000000 ] || fail "port-kecil $UK"; touch $PORT/.complete
fi
# lang_ids: tambah jav_Latn 623 (tabel resmi) — asersi silang: id Nahuatl di config HARUS sama dgn tabel
$LIT_DATA/venv_port/bin/python - $PORT/omni_config.json <<'PY' || fail lang-id
import json, sys
p = sys.argv[1]; c = json.load(open(p)); tabel = {'azz_Latn': 104, 'nhw_Latn': 1073, 'nhi_Latn': 1069}
for k, v in tabel.items(): assert c['lang_ids'][k] == v, (k, c['lang_ids'][k], v)
assert c['n_langs'] == 1694, c['n_langs']; c['lang_ids']['jav_Latn'] = 623; c['lang_ids']['ind_Latn'] = 601
json.dump(c, open(p, 'w'), indent=1); print('lang_ids', c['lang_ids'])
PY
# 18 Sep (zip bf16 7B ≈60 GB > gerbang 58 GB): INT8=1 → bobot Linear besar dikuantisasi int8 + skala per baris (omni_hf.kuantisasi_int8, ±½ ukuran),
#   hasil disimpan sbg port TERPISAH + dump dev-nya diukur (harus setara bf16 sebelum dipakai di paket).
if [ "${INT8:-0}" = 1 ]; then
  PORT8=$LIT_DATA/models/hf_omni7b_int8_${INT8_TAG:-v1}   # 18 Sep: tag WAJIB berubah bila resep kuantisasi berubah — 0525q9 memakai ulang bobot 0515q8 → hasil identik menyesatkan
  if [ ! -f $PORT8/omni_config.json ]; then
    say "kuantisasi int8 → $PORT8"; mkdir -p $PORT8
    $LIT_DATA/venv_port/bin/python - "$PORT" "$PORT8" <<'PYQ' >> $LOG 2>&1 || fail kuantisasi
import json, os, shutil, sys, torch
sys.path.insert(0, os.path.join(os.environ['LIT_TOOLS'], 'port_omni3b'))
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
  $LIT_DATA/venv_port/bin/python $J/dump_dev.py --port $PORT8 --spm $SPM --dev $DEVM --out $OUT/int8 --lang jav_Latn --segmen 28 --batch 32 --int8 >> $LOG 2>&1 || fail dump-int8
  N8=$(grep -c . $OUT/int8/hyp_port_jav_Latn_seg28_b32.jsonl); [ "$N8" -ge 372 ] || fail "hyp int8 $N8<372"
  say "unggah port int8 ke B2"; lit_s3 sync $PORT8 "$OUTS3/hf_omni7b_int8_${INT8_TAG:-v1}" $REG --only-show-errors || fail s3-int8
  LAJU8=$(grep -a "^HASIL-PORT" $LOG | tail -1 | cut -c12-300)
  kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
  echo "n=$N8 int8=1 port=$OUTS3/hf_omni7b_int8_${INT8_TAG:-v1} laju=$LAJU8 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/DUMP_OMNI7B_SEG_DONE-$RUNID" $REG || fail s3-marker
  say "DONE int8 n=$N8 $LAJU8"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
fi
say "dump dev jav_Latn segmen 28 (SMOKE 3 lalu FULL)"
$LIT_DATA/venv_port/bin/python $J/dump_dev.py --port $PORT --spm $SPM --dev $DEVM --out $OUT/smoke --lang jav_Latn --segmen 28 --limit 3 >> $LOG 2>&1 || fail smoke-dump
$LIT_DATA/venv_port/bin/python $J/dump_dev.py --port $PORT --spm $SPM --dev $DEVM --out $OUT --lang jav_Latn --segmen 28 --batch 32 >> $LOG 2>&1 || fail full-dump-batch
$LIT_DATA/venv_port/bin/python $J/dump_dev.py --port $PORT --spm $SPM --dev $DEVM --out $OUT --lang jav_Latn --segmen 28 >> $LOG 2>&1 || fail full-dump-bs1
F=$OUT/hyp_port_jav_Latn_seg28_b32.jsonl; N=$(grep -c . $F); [ "$N" -ge 372 ] || fail "hyp batch $N<372"; [ "$(grep -c . $OUT/hyp_port_jav_Latn_seg28.jsonl)" -ge 372 ] || fail "hyp bs1 <372"
SAMA=$(python3 -c "import json; a={json.loads(l)['id']: json.loads(l)['text'] for l in open('$F')}; b={json.loads(l)['id']: json.loads(l)['text'] for l in open('$OUT/hyp_port_jav_Latn_seg28.jsonl')}; print(sum(a[k]==b[k] for k in b), '/', len(b))"); say "batch vs bs1 teks identik $SAMA"
NU=$(python3 -c "import json; print(sum(json.loads(l)['n_unit'] for l in open('$F')))"); say "unit total $NU"
LAJU=$(grep -a "^HASIL-PORT" $LOG | tail -2 | tr -d "\n" | cut -c12-400)
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-out
echo "n=$N unit=$NU batch_vs_bs1=$SAMA laju=$LAJU runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/DUMP_OMNI7B_SEG_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N unit=$NU $LAJU"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
