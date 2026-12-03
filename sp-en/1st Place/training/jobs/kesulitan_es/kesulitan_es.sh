#!/bin/bash
# KESULITAN-ES (24 Sep 2026) — KALIBRASI KESULITAN audio sintetis ke tingkat devset (gema ruangan + suara latar manusia), diukur dgn Omni v9 (FP8, jalur paket).
# Asal: pertanyaan user "dataset sintesis seharusnya wer tinggi atau rendah? … ketika wer tinggi itu paket yg paling tepat utk model belajar?" + hard mining 0745hs:
#   Omni v9 membaca sintetis tersesuai median 2,9 (p90 12,1) vs DEVSET median 7,9 (p75 12,5 · p90 18,3 · 17 % ≥15) ⇒ sintetis TERLALU MUDAH walau statistik cocok.
# HIPOTESIS: sintetis yang sama SULITnya dgn devset (label tetap benar) memberi sinyal belajar lebih besar dari sintetis mudah (Omni+v2.1 rata = pembanding).
# ATURAN PRA-DAFTAR: K ∈ {0,1,2,3} pada 240 klip (K=0 = kontrol, harus ≈2,9); pilih K yg meminimalkan |median−7,9| + 0,5·|p90−18,3|; produksi penuh dgn K itu;
#   verifikasi: median penuh dlm 7,9 ± 2,0 (bila meleset ⇒ tetap dikemas, DICATAT, tak dipakai latih sampai dikalibrasi ulang).
# DOKCEK: pengolah = sesuaikan_audio.py (KESULITAN=0 identik byte dgn tersesuai lama — diuji lokal); dekode = tahap_omni.py (lolos 1955pk & 0745hs, apt python3-dev WAJIB);
#   sumber = B2 es/synaudio_siap_20260924T0515a2.tar (TTS v2.1 MENTAH, lolos QC); latar = klip sintetis lain dari sumber yg sama; tata letak tar = synaudio (SYN_TAR).
# Env: RUNID (wajib), SUMBER (20260924T0515a2), K_TETAP (opsional: lewati kalibrasi). Marker KESULITAN_ES_DONE/FAIL-<RUNID>. RESUME: sesuaikan & tahap_omni skip-done. SMOKE: K=0 pada 240 klip = kalibrasi pertama.
set -u -o pipefail
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # release: job folder = this script's folder; LIT_DATA/LIT_STORE checks
RUNID="${RUNID:?RUNID wajib}"; NAME=kesulitan_es; S3=$LIT_STORE/lomba/es; SUMBER="${SUMBER:-20260924T0515a2}"
REG=""   # release: cloud-only aws options removed (lit_s3 needs none)
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out/$NAME/$RUNID
FP=$LIT_DATA/omni_fp8_20260923T1658oB; VL=$LIT_DATA/venv_vllm; DST=$LIT_DATA/synaudio/$RUNID; KAL=$LIT_DATA/kal_$RUNID
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/KESULITAN_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "*.json"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
lit_s3 ls "$MARK/KESULITAN_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; exit 0; }
mkdir -p $OUT; ( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "*.json"; sleep 120; done ) & SYNC=$!
( while sleep 300; do F=$(ls -t $OUT/*.txt 2>/dev/null | head -1); say "DENYUT $(basename "${F:-none}") $(tail -c 100 "${F:-/dev/null}" 2>/dev/null | tr -d '\n' | tail -c 80)"; done ) & HB=$!
say "BOOT runid=$RUNID host=$(hostname) inti=$(nproc) sumber=$SUMBER"; AV=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AV" -ge 15 ] || fail=disk fail "disk $LIT_DATA ${AV}G<15G"
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
say deps; lit_need_pyh; lit_need ffmpeg gcc g++ make   # release: checks only, installs nothing
# release (repair R11): with K_TETAP set the Omni FP8 model only reports the WER of the produced audio (README), so it is
# optional then; without K_TETAP it is required (the calibration decodes with it)
[ -x $VL/bin/python ] || fail "volume-tak-lengkap (venv_vllm)"
[ -f $FP/.complete ] || { [ -n "${K_TETAP:-}" ] && say "Omni FP8 ($FP) not found: K_TETAP=$K_TETAP, so the WER report of the produced audio is skipped"; } || fail "volume-tak-lengkap (fp8)"
$VL/bin/python -c "import vllm, soundfile, numpy, psutil" || fail deps-vllm
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libopus || fail ffmpeg-tanpa-opus
export PATH=$VL/bin:/usr/local/cuda/bin:$PATH MAX_JOBS=4 FLASHINFER_NVCC_THREADS=1 VLLM_CACHE_ROOT=$LIT_DATA/cache/vllm
cd $JOB; source ./lib_job.sh || fail lib-job
[ -f $LIT_DATA/dev/.ok ] || { lit_s3 cp $S3/enspa_dev.tar.gz $LIT_DATA/dev.tgz $REG --only-show-errors && mkdir -p $LIT_DATA/dev && tar xzf $LIT_DATA/dev.tgz -C $LIT_DATA/dev && touch $LIT_DATA/dev/.ok; } || fail devset
META=$(find $LIT_DATA/dev -name metadata.tsv -print -quit); [ -n "$META" ] && [ "$(ls $LIT_DATA/devwav/*.wav 2>/dev/null | wc -l)" = 155 ] || fail devwav
if [ ! -f $LIT_DATA/synaudio/$SUMBER/.ok ]; then
  SZ=$(lit_s3 ls "$S3/synaudio_siap_$SUMBER.tar" $REG | awk '{print $3}'); [ -n "$SZ" ] || fail syn-tar
  lj_unduh_besar "$S3/synaudio_siap_$SUMBER.tar" $LIT_DATA/syn.tar "$SZ" "$REG" || fail unduh-syn; mkdir -p $LIT_DATA/synaudio && tar -xf $LIT_DATA/syn.tar -C $LIT_DATA/synaudio && rm -f $LIT_DATA/syn.tar && touch $LIT_DATA/synaudio/$SUMBER/.ok || fail syn-ekstrak
fi
SM=$LIT_DATA/synaudio/$SUMBER/train_synaudio_qc.jsonl; [ "$(grep -c . $SM)" -ge 1000 ] || fail syn-manifest
python3 -c "import json; [print(json.dumps(r, ensure_ascii=False)) for r in map(json.loads, open('$SM')) if r['duration'] <= 60]" > $OUT/sumber.jsonl || fail saring
python3 -c "import json; [print(json.loads(l)['audio']) for l in open('$OUT/sumber.jsonl')]" > $OUT/latar.txt
awk 'NR % 10 == 1' $OUT/sumber.jsonl | head -240 > $OUT/kal.jsonl; [ "$(grep -c . $OUT/kal.jsonl)" -ge 200 ] || fail kal-kurang
dekode(){   # $1 manifest $2 label → $OUT/omni_$2.json + baris KES
  python3 -c "import json; [print(json.loads(l)['audio']) for l in open('$1') if l.strip()]" > $OUT/wav_$2.txt
  python3 -c "import json; json.dump({'model':'$FP','keluar':'$OUT/omni_$2.json','units':[l.strip() for l in open('$OUT/wav_$2.txt') if l.strip()],'maxseq':16,'gpu_util':0.85,'maxlen':8192,'maxnew':448,'chunk':64}, open('$OUT/spec_$2.json','w'))"
  timeout 5400 $VL/bin/python tahap_omni.py $OUT/spec_$2.json > $OUT/dek_$2.txt 2>&1 || { tail -20 $OUT/dek_$2.txt; fail "dekode-$2"; }
  sleep 3; [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" = 0 ] || fail "gpu-tak-bebas-$2"
  $VL/bin/python nilai_kesulitan.py $1 $OUT/wav_$2.txt $OUT/omni_$2.json $2 | tee -a $OUT/kalibrasi.txt | tee -a $LOG || fail "nilai-$2"
}
: > $OUT/kalibrasi.txt
# 24 Sep: kisi bernama (GRID_NAMA). v1 = K 0–3 (rumus lama). v2 = kenop TERPISAH (0800ks: K=1 p90 120, latar 8–20 dB ikut ditranskripsi; devset SNR 35 dB):
#   baris = label KESULITAN KES_GEMA KES_LATAR ('-' = rumus lama). Pilihan & aturan skor SAMA: min |median−7,9| + 0,5·|p90−18,3|;
#   TAMBAHAN pra-daftar: konfigurasi dgn sisip >0,05 (hipotesis >1,5× rujukan) GUGUR (latar ikut dibaca = label salah).
#   K_TETAP=<label> ⇒ lewati kalibrasi, langsung produksi + verifikasi median (sumber baru, mis. v2.2-Meksiko).
case "${GRID_NAMA:-v1}" in
  v1) GRID="k0 0 0 -
k1 1 1 -
k2 2 2 -
k3 3 3 -" ;;
  v2) GRID="k0 0 0 -
g05 1 0.5 0
g1 1 1 0
g2 1 2 0
g1l25 1 1 20,30
g1l15 1 1 12,20
g2l25 1 2 20,30" ;;
  *) fail "grid-tak-dikenal-${GRID_NAMA}" ;;
esac
echo "$GRID" > $OUT/grid.txt
konf(){ awk -v L="$1" '$1==L' $OUT/grid.txt; }
olah(){   # $1 label  $2 manifest masuk  $3 dir wav keluar  $4 manifest keluar  $5 log
  local L KK GG LL; read -r L KK GG LL <<< "$(konf $1)"; [ -n "$KK" ] || fail "label-tak-ada-$1"
  if [ "$LL" = "-" ]; then env -u KES_LATAR KESULITAN=$KK KES_GEMA=$GG LATAR_LIST=$OUT/latar.txt $VL/bin/python sesuaikan_audio.py $LIT_DATA/devwav "$META" $2 $3 $4 --jobs $(( $(nproc) - 2 )) > $5 2>&1
  else KES_LATAR=$LL KESULITAN=$KK KES_GEMA=$GG LATAR_LIST=$OUT/latar.txt $VL/bin/python sesuaikan_audio.py $LIT_DATA/devwav "$META" $2 $3 $4 --jobs $(( $(nproc) - 2 )) > $5 2>&1; fi
}
for K in $([ -n "${K_TETAP:-}" ] || cut -d' ' -f1 $OUT/grid.txt); do
  say "KALIBRASI $K = $(konf $K) (240 klip)"
  olah $K $OUT/kal.jsonl $KAL/$K $OUT/kal_$K.jsonl $OUT/sesuai_$K.txt || { tail -10 $OUT/sesuai_$K.txt; fail "sesuai-$K"; }
  dekode $OUT/kal_$K.jsonl $K
done
if [ -n "${K_TETAP:-}" ]; then KP=$K_TETAP; else KP=$(python3 -c "
b=None
for l in open('$OUT/kalibrasi.txt'):
    p=l.split()
    if p[0]!='KES': continue
    si=float(p[-1].split('=')[1]) if p[-1].startswith('sisip=') else 0.0
    if si>0.05: continue   # 24 Sep pra-daftar: >5 % klip ber-sisipan (latar ikut ditranskripsi) = label tak cocok audio ⇒ gugur
    s=abs(float(p[2])-7.9)+0.5*abs(float(p[4])-18.3)
    if b is None or s<b[0]: b=(s,p[1])
print(b[1])") || fail pilih-k; fi
say "K TERPILIH = $KP [$(konf $KP)] (aturan: min |median−7,9| + 0,5·|p90−18,3|)"; echo "K=$KP" > $OUT/k_terpilih.txt
say "PRODUKSI penuh K=$KP"
olah $KP $OUT/sumber.jsonl $DST/wav $OUT/penuh.jsonl $OUT/sesuai_penuh.txt || { tail -10 $OUT/sesuai_penuh.txt; fail sesuai-penuh; }
cp $OUT/penuh.jsonl $DST/train_synaudio_qc.jsonl
if [ -f $FP/.complete ]; then   # release (repair R11)
dekode $DST/train_synaudio_qc.jsonl penuh
MED=$(grep "^KES penuh" $OUT/kalibrasi.txt | awk '{print $3}'); VER=$(python3 -c "print('OK' if abs($MED-7.9)<=2.0 else 'MELESET')")
say "verifikasi median penuh $MED vs 7,9 ± 2,0 → $VER"
else MED=na; VER=skipped; fi
NQ=$(grep -c . $DST/train_synaudio_qc.jsonl)
( cd $LIT_DATA/synaudio && tar -cf $LIT_DATA/kes.tar $RUNID/train_synaudio_qc.jsonl $RUNID/wav ) || fail tar
lit_s3 cp $LIT_DATA/kes.tar "$S3/synaudio_siap_$RUNID.tar" $REG --only-show-errors || fail s3-tar; rm -f $LIT_DATA/kes.tar
kill $SYNC $HB 2>/dev/null; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "*.json" || fail s3-out
echo "DONE n=$NQ K=$KP median=$MED verifikasi=$VER $(tr '\n' ' ' < $OUT/kalibrasi.txt | cut -c1-200) runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt
lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/KESULITAN_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NQ K=$KP"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
