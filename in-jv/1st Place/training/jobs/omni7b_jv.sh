#!/bin/bash
# OMNI7B-JV (27 Sep 2026; v23 LENGAN A; izin user "ok go"; rancangan docs/V23-RANCANGAN-20260927.md §4A) — omniASR-LLM-7B v2 (port HF murni, akun sama)
#   di-LoRA pada data Jawa INTI B (omni_latih 52.025 baris 120 jam TANPA dev; salinan aman B2 arsip_volume/lit-v2-intiF1/fullft) dgn resep TERVALIDASI track Nahuatl
#   (LoRA encoder r32/α64 q/k/v/out+FFN lr 2e-4 · decoder penuh lr 1e-5 · 1 epoch), lalu LEBUR ke port → dump dev 372 jalur PAKET (unit ≤28 dtk, batch 32, jav_Latn)
#   = bahan anggota OA untuk 128_hyp_paket.py + alat 129.
# PRASYARAT volume: d1_prep sudah jalan di volume yang SAMA (manifest/train_full + wav jember/slr35/slr41/cv_id/cv_jv) — rantai_omni7b_jv.sh menjalankannya dulu.
# ATENSI: OMNI_ATTN=flash_attention_2 (aturan user 19 Sep: sdpa haram) → encoder & decoder; wheel FA2 prebuilt mjun0812 (cu128 torch2.11 cp312, teruji gemma4_zs/bangku_attn).
# GERBANG (di latih_omni7b_jv.py): SMOKE 50 langkah → loss turun & WER 20 klip < ZS, gagal → FAIL "gerbang-smoke" (rc 3/4) = pembatal murah sebelum ±4 jam latih.
# RESUME ≤5 mnt di semua fase: .ok per EXTRA, manifest cek-ulang, port .complete, latih state.pt tiap 10 mnt, lebur .complete, dump berkas ≥372 baris.
# DOKCEK: latih_encoder.py (nah, salinan apa adanya: pasang_lora/lora_state/encoder_forward), omni_hf.py (muat, transcribe_batch, atur_atensi),
#   gabung_lora_omni7b.py --uji (lebur terbukti: selisih encoder 4,8e-7), dump_dev.py (--segmen 28 --batch 32 menulis 'u' per unit), kemas_v14.sh (lang_ids 623/601).
# Env: RUNID (wajib), PORSI (subsampel per sumber, bawaan "jatengsin3:0.5"), SMOKE (50). Marker OMNI7B_JV_DONE/FAIL-<RUNID> (DONE bawa WER dev & unit).
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; PORSI="${PORSI:-jatengsin3:0.5}"; SMOKE="${SMOKE:-50}"; NAME=omni7b_jv
S3=$LIT_STORE/lomba/v2; S3N=$LIT_STORE/lomba/nah; S3N0=$LIT_STORE/lomba
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out/omni7b_jv_$RUNID; PORT=$LIT_DATA/models/hf_omni7b; PORTJ=$LIT_DATA/models/hf_omni7b_jv_$RUNID
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
J=$JOB/port_omni3b; A7=$JOB/omni7b; PY=$LIT_DATA/venv_a7/bin/python; DEVM=$LIT_DATA/manifest/dev_all_nbest.jsonl; MAN=$LIT_DATA/manifest/omni_latih_B.jsonl
FA_WHL="${FA_WHL:-https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl}"
export OMNI_ATTN=flash_attention_2
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/OMNI7B_JV_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; [ -d $OUT ] && lit_s3 sync $LIT_DATA/out/omni7b_jv_$RUNID "$OUTS3/out" $REG --only-show-errors; exit 1; }
source $JOB/lib_job.sh
mkdir -p $OUT $LIT_DATA/out $LIT_DATA/models $LIT_DATA/manifest $LIT_DATA/raw $LIT_DATA/wav
lit_s3 ls "$MARK/OMNI7B_JV_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out/omni7b_jv_$RUNID "$OUTS3/out" $REG --only-show-errors --exclude "latih/state.pt*"; echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; sleep 120; done ) & SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
lj_disk_gate 90 "port 7B 15,6 GB + port lebur 15,6 GB + wav ±18 GB + tar EXTRA + venv"
# --- deps: venv_a7 = torch 2.11 cu128 + transformers 4.57.6 (versi uji kesetiaan port) + FA2 wheel prebuilt ---
say deps; lj_deps_dasar; nvidia-smi -L || fail deps-gpu
lit_need ffmpeg   # system packages are checked, not installed
cek_a7(){ $PY -c "import torch, transformers, safetensors, sentencepiece, soundfile, flash_attn; assert torch.cuda.is_available(); assert transformers.__version__=='4.57.6', transformers.__version__; print('deps a7 OK torch', torch.__version__, 'fa', flash_attn.__version__)"; }
if ! cek_a7 >> $LOG 2>&1; then
  say "venv_a7 → pasang"; rm -rf "${LIT_DATA:?}"/venv_a7; lit_venv $LIT_DATA/venv_a7 && $PY -m pip install -q --upgrade pip || fail venv-a7
  $PY -m pip install -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch-a7
  lj_pip $LIT_DATA/venv_a7 "transformers==4.57.6" "safetensors" "sentencepiece" "soundfile" "numpy" "einops"
  $PY -m pip install -q --no-deps "$FA_WHL" || fail pip-flash-attn
  cek_a7 >> $LOG 2>&1 || fail deps-a7
fi
# --- data latih: prasyarat d1_prep + EXTRA (blok sft_omni_tf5.sh 13–14 Sep, teruji) + manifest inti B dari B2 ---
[ -f $LIT_DATA/manifest/train_full.jsonl ] || fail "manifest train_full belum ada (jalankan d1_prep di volume ini dulu)"
for EX in podcast jatengsin3 u0b; do
  for coba in 1 2; do
    if [ ! -f $LIT_DATA/raw/.${EX}.ok ]; then
      lit_s3 cp "$S3/raw/${EX}_wav.tar" $LIT_DATA/raw/${EX}_wav.tar $REG --only-show-errors || fail "extra-s3-$EX"
      say "EXTRA $EX: tar $(stat -c %s $LIT_DATA/raw/${EX}_wav.tar) bita"
      rm -rf "${LIT_DATA:?}"/raw/x_$EX "${LIT_DATA:?}"/wav/$EX; mkdir -p $LIT_DATA/raw/x_$EX
      tar -xf $LIT_DATA/raw/${EX}_wav.tar -C $LIT_DATA/raw/x_$EX || fail "extra-untar-$EX"
      mv $LIT_DATA/raw/x_$EX/wav_$EX $LIT_DATA/wav/$EX || fail "extra-mv-$EX"
      rm -rf "${LIT_DATA:?}"/raw/${EX}_wav.tar "${LIT_DATA:?}"/raw/x_$EX
    fi
    NF=$(ls $LIT_DATA/wav/$EX | wc -l); NZ=$(find $LIT_DATA/wav/$EX -maxdepth 1 -name '*.wav' -size 0 | wc -l)
    if [ "$NZ" -eq 0 ] && [ "$NF" -ge 1000 ] && $PY -c "
import soundfile as sf, glob, random; fs=sorted(glob.glob('$LIT_DATA/wav/$EX/*.wav')); random.seed(0)
for p in random.sample(fs, 3): i=sf.info(p); assert i.samplerate==16000 and i.frames>0, p
print('EXTRA $EX utuh: sampel 3 OK')" >> $LOG 2>&1; then touch $LIT_DATA/raw/.${EX}.ok; break; fi
    say "EXTRA $EX TIDAK UTUH: $NZ dari $NF berkas 0 bita / sampel gagal (percobaan $coba)"; rm -f $LIT_DATA/raw/.${EX}.ok
    [ "$coba" -eq 2 ] && fail "extra-kosong-$EX"
  done
done
[ -f $MAN ] || lit_s3 cp "$S3/arsip_volume/lit-v2-intiF1/fullft/omni_latih.jsonl" $MAN $REG --only-show-errors || fail s3-manifest-latih
$PY - $MAN <<'PYM' >> $LOG 2>&1 || fail manifest-latih-tak-utuh
import json, os, sys
R = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
assert len(R) == 52025, len(R); assert not any(r['sumber'] == 'dev' for r in R), 'dev di manifest latih'
hilang = [r['audio'] for r in R if not os.path.exists(r['audio'])]
print('manifest latih', len(R), 'baris · wav hilang', len(hilang), hilang[:3]); assert not hilang, 'wav latih hilang'
PYM
say "manifest latih utuh: $(grep -c . $MAN) baris"
# --- devset + wav 16k (blok dump_omni7b_seg.sh 19 Sep, teruji) ---
mkdir -p $LIT_DATA/wav/dev
if [ "$(ls $LIT_DATA/raw_devset/indonesian_dev/clips 2>/dev/null | wc -l)" != 372 ]; then
  lit_s3 cp "$S3N0/devset.tar.gz" $LIT_DATA/devset.tar.gz $REG --only-show-errors || fail s3-devset
  rm -rf "${LIT_DATA:?}"/raw_devset; mkdir -p $LIT_DATA/raw_devset; tar -xzf $LIT_DATA/devset.tar.gz -C $LIT_DATA/raw_devset || fail untar-devset; rm -f $LIT_DATA/devset.tar.gz
fi
[ -f $DEVM ] || lit_s3 cp "$S3/uji_pemilih/dev_all.jsonl" $DEVM $REG --only-show-errors || fail s3-manifest-dev
$PY - <<'PYW' >> $LOG 2>&1 || fail konversi-wav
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
# --- port 7B_v2 + lang_ids (blok dump_omni7b_seg.sh, asersi silang tabel resmi) ---
if [ ! -f $PORT/.complete ]; then
  say "unduh port 7B_v2 dari B2"; mkdir -p $PORT; lit_s3 sync $S3N/hf_omni7b $PORT $REG --only-show-errors || fail unduh-port
  UK=$(du -sb $PORT | cut -f1); [ "$UK" -gt 15600000000 ] || fail "port-kecil $UK"; touch $PORT/.complete
fi
$PY - $PORT/omni_config.json <<'PY' >> $LOG 2>&1 || fail lang-id
import json, sys
p = sys.argv[1]; c = json.load(open(p)); tabel = {'azz_Latn': 104, 'nhw_Latn': 1073, 'nhi_Latn': 1069}
for k, v in tabel.items(): assert c['lang_ids'][k] == v, (k, c['lang_ids'][k], v)
assert c['n_langs'] == 1694, c['n_langs']; c['lang_ids']['jav_Latn'] = 623; c['lang_ids']['ind_Latn'] = 601
json.dump(c, open(p, 'w'), indent=1); print('lang_ids', c['lang_ids'])
PY
SPM=$J/omniASR_tokenizer_written_v2.model; [ -f $SPM ] || fail spm-tak-ada; [ -f $JOB/kemas/lib_segmen.py ] || fail lib-segmen-tak-ada
# 27 Sep 16:2x: PORTJ_ADA=<dir port lebur yang sudah ada di volume> → LATIH & LEBUR dilewati, hanya DUMP ulang (cacat _ulang omni_hf memotong keluaran; port tak berubah)
if [ -n "${PORTJ_ADA:-}" ]; then [ -f "$PORTJ_ADA/.complete" ] || fail "PORTJ_ADA $PORTJ_ADA tak utuh"; PORTJ=$PORTJ_ADA; say "DUMP ULANG dari $PORTJ (OMNI_ULANG=${OMNI_ULANG:-baru})"; mkdir -p $OUT/latih; cp $PORTJ/../../out/omni7b_jv_${PORTJ##*_}/latih/metrics.json $OUT/latih/ 2>/dev/null || echo '{"akhir_dev": -1, "zs20": -1}' > $OUT/latih/metrics.json; fi
# --- LATIH (resume state.pt; gerbang smoke di dalam) ---
if [ -z "${PORTJ_ADA:-}" ] && [ ! -f $OUT/latih/decoder.safetensors ]; then
  say "LATIH lengan A: PORSI=$PORSI SMOKE=$SMOKE OMNI_ATTN=$OMNI_ATTN"
  $PY $A7/latih_omni7b_jv.py --omni $PORT --spm $SPM --manifest $MAN --dev $DEVM --dev-wav $LIT_DATA/wav/dev --out $OUT/latih --porsi "$PORSI" --smoke-steps $SMOKE >> $LOG 2>&1
  RC=$?; [ $RC -eq 3 ] && fail "gerbang-smoke-loss-tak-turun"; [ $RC -eq 4 ] && fail "gerbang-smoke-wer20-tak-lebih-baik-dari-ZS"; [ $RC -eq 0 ] || fail "latih-rc-$RC"
fi
[ -n "${PORTJ_ADA:-}" ] || { [ -f $OUT/latih/lora.safetensors ] && [ -f $OUT/latih/decoder.safetensors ] || fail latih-keluaran-tak-lengkap; }
# --- LEBUR ke port baru (uji numerik lokal lulus) ---
if [ -z "${PORTJ_ADA:-}" ] && [ ! -f $PORTJ/.complete ]; then
  say "LEBUR LoRA+decoder → $PORTJ"; rm -rf "${PORTJ:?}"
  $PY $A7/gabung_lora_omni7b.py --omni $PORT --latih $OUT/latih --out $PORTJ >> $LOG 2>&1 || fail lebur
  touch $PORTJ/.complete
fi
# --- DUMP dev jalur paket (SMOKE 3 lalu FULL batch 32), jav_Latn = LID paket v14; ind_Latn = informasi (kandidat tag kedua) ---
for L in jav_Latn ind_Latn; do
  F=$OUT/dump/hyp_port_${L}_seg28_b32.jsonl
  if [ "$(grep -c . $F 2>/dev/null)" != 372 ]; then
    $PY $J/dump_dev.py --port $PORTJ --spm $SPM --dev $DEVM --out $OUT/dump_smoke --lang $L --segmen 28 --batch 32 --limit 3 >> $LOG 2>&1 || fail "smoke-dump-$L"
    $PY $J/dump_dev.py --port $PORTJ --spm $SPM --dev $DEVM --out $OUT/dump --lang $L --segmen 28 --batch 32 >> $LOG 2>&1 || fail "full-dump-$L"
  fi
  N=$(grep -c . $F); [ "$N" -ge 372 ] || fail "hyp $L $N<372"
done
NU=$(python3 -c "import json; print(sum(json.loads(l)['n_unit'] for l in open('$OUT/dump/hyp_port_jav_Latn_seg28_b32.jsonl')))")
WER=$(python3 -c "import json; m=json.load(open('$OUT/latih/metrics.json')); print(f\"dev372_kasar={m['akhir_dev']:.2f} zs20={m['zs20']:.2f} smoke={m.get('smoke',{}).get('wer20')}\")")
[ -n "${PORTJ_ADA:-}" ] || { say "unggah port lebur ke B2"; lit_s3 sync $PORTJ "$OUTS3/hf_omni7b_jv" $REG --only-show-errors || fail s3-port-lebur; }
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out/omni7b_jv_$RUNID "$OUTS3/out" $REG --only-show-errors --exclude "latih/state.pt*" || fail s3-out
echo "n=372 unit=$NU $WER porsi=$PORSI runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/OMNI7B_JV_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=372 unit=$NU $WER"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
