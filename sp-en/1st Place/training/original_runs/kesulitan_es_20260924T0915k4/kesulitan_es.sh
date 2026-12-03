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
RUNID="${RUNID:?RUNID wajib}"; NAME=kesulitan_es; S3=s3://lomba-arsip-khafid-2026/lomba/es; SUMBER="${SUMBER:-20260924T0515a2}"
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/v2/markers"; OUTS3="$S3/v2/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=/data/out/$NAME/$RUNID
FP=/data/omni_fp8_20260923T1658oB; VL=/data/venv_vllm; DST=/data/synaudio/$RUNID; KAL=/data/kal_$RUNID
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/KESULITAN_ES_FAIL-$RUNID" $REG; [ -d $OUT ] && aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "*.json"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
aws s3 ls "$MARK/KESULITAN_ES_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "skip-done"; poweroff; exit 0; }
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || fail volume-kosong-bukan-spg-omni; mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT; ( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "*.json"; sleep 120; done ) & SYNC=$!
( while sleep 300; do F=$(ls -t $OUT/*.txt 2>/dev/null | head -1); say "DENYUT $(basename "${F:-none}") $(tail -c 100 "${F:-/dev/null}" 2>/dev/null | tr -d '\n' | tail -c 80)"; done ) & HB=$!
say "BOOT runid=$RUNID host=$(hostname) inti=$(nproc) sumber=$SUMBER"; AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AV" -ge 15 ] || fail=disk fail "disk /data ${AV}G<15G"
nvidia-smi conf-compute -srs 1 2>/dev/null || true   # obat casmi26 utk GPU .CC; tak berefek di GPU biasa
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU); [ "${NGPU:-1}" -gt 1 ] && export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail nvidia-smi
say deps; ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y ffmpeg python3-dev build-essential >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done; [ $ok = 1 ] || fail deps-apt
[ -f $FP/.complete ] && [ -x $VL/bin/python ] || fail "volume-tak-lengkap (fp8/venv_vllm)"
$VL/bin/python -c "import vllm, soundfile, numpy, psutil" || fail deps-vllm
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libopus || fail ffmpeg-tanpa-opus
export PATH=$VL/bin:/usr/local/cuda/bin:$PATH MAX_JOBS=4 FLASHINFER_NVCC_THREADS=1 VLLM_CACHE_ROOT=/data/cache/vllm
cd $JOB; source ./lib_job.sh || fail lib-job
[ -f /data/dev/.ok ] || { aws s3 cp $S3/enspa_dev.tar.gz /data/dev.tgz $REG --only-show-errors && mkdir -p /data/dev && tar xzf /data/dev.tgz -C /data/dev && touch /data/dev/.ok; } || fail devset
META=$(find /data/dev -name metadata.tsv -print -quit); [ -n "$META" ] && [ "$(ls /data/devwav/*.wav 2>/dev/null | wc -l)" = 155 ] || fail devwav
if [ ! -f /data/synaudio/$SUMBER/.ok ]; then
  SZ=$(aws s3 ls "$S3/synaudio_siap_$SUMBER.tar" $REG | awk '{print $3}'); [ -n "$SZ" ] || fail syn-tar
  lj_unduh_besar "$S3/synaudio_siap_$SUMBER.tar" /data/syn.tar "$SZ" "$REG" || fail unduh-syn; mkdir -p /data/synaudio && tar -xf /data/syn.tar -C /data/synaudio && rm -f /data/syn.tar && touch /data/synaudio/$SUMBER/.ok || fail syn-ekstrak
fi
SM=/data/synaudio/$SUMBER/train_synaudio_qc.jsonl; [ "$(grep -c . $SM)" -ge 1000 ] || fail syn-manifest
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
  if [ "$LL" = "-" ]; then env -u KES_LATAR KESULITAN=$KK KES_GEMA=$GG LATAR_LIST=$OUT/latar.txt $VL/bin/python sesuaikan_audio.py /data/devwav "$META" $2 $3 $4 --jobs $(( $(nproc) - 2 )) > $5 2>&1
  else KES_LATAR=$LL KESULITAN=$KK KES_GEMA=$GG LATAR_LIST=$OUT/latar.txt $VL/bin/python sesuaikan_audio.py /data/devwav "$META" $2 $3 $4 --jobs $(( $(nproc) - 2 )) > $5 2>&1; fi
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
dekode $DST/train_synaudio_qc.jsonl penuh
MED=$(grep "^KES penuh" $OUT/kalibrasi.txt | awk '{print $3}'); VER=$(python3 -c "print('OK' if abs($MED-7.9)<=2.0 else 'MELESET')")
say "verifikasi median penuh $MED vs 7,9 ± 2,0 → $VER"
NQ=$(grep -c . $DST/train_synaudio_qc.jsonl)
( cd /data/synaudio && tar -cf /data/kes.tar $RUNID/train_synaudio_qc.jsonl $RUNID/wav ) || fail tar
aws s3 cp /data/kes.tar "$S3/synaudio_siap_$RUNID.tar" $REG --only-show-errors || fail s3-tar; rm -f /data/kes.tar
kill $SYNC $HB 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors --exclude "*.json" || fail s3-out
echo "DONE n=$NQ K=$KP median=$MED verifikasi=$VER $(tr '\n' ' ' < $OUT/kalibrasi.txt | cut -c1-200) runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
aws s3 cp /tmp/done.txt "$MARK/KESULITAN_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$NQ K=$KP"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
