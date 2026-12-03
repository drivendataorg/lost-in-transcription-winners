#!/bin/bash
# D1 — persiapan data varian 0 di VM CPU (spot) dengan disk data persisten $LIT_DATA (dipakai lagi oleh job latih). Marker: D1_PREP_DONE/FAIL-<RUNID>.
# DOKCEK (27 Agu 2026): sumber S3 lomba/: devset.tar.gz (sha effcb1b34991e3ba), latih_paket.tar.gz + val_paket.tar.gz (Jember segmen wav), prep_jbr/data_jawa.tar (SLR35 flac),
#  v2/raw/slr41.tar, v2/raw/cv_id_26.tar.gz (cv-corpus-26.0 id, clips mp3), v2/raw/cv_jv_spontan_4.tar.gz (audios mp3). ffmpeg libopus tersedia di Ubuntu 22.04 (paket ffmpeg).
#  soundfile membaca wav PCM.
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=d1_prep; S3=$LIT_STORE/lomba/v2; REG=""; S3L=$LIT_STORE/lomba
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/D1_PREP_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
# --- disk data ---
mkdir -p $LIT_DATA/out $LIT_DATA/raw $LIT_DATA/manifest
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<25G"
say "disk $LIT_DATA, sisa ${AVAIL}G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background sync loop when the job ends
# --- deps ---
say deps; lit_need ffmpeg pigz; lit_need_pyh   # system packages are checked, not installed   # 15 Sep K1
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libopus || fail deps-libopus
[ -f $LIT_DATA/venv_prep/.ok ] || { lit_venv $LIT_DATA/venv_prep && $LIT_DATA/venv_prep/bin/pip install -q --upgrade pip && $LIT_DATA/venv_prep/bin/pip install -q soundfile numpy || fail pip; touch $LIT_DATA/venv_prep/.ok; }
export PATH=$LIT_DATA/venv_prep/bin:$PATH
# --- ambil & ekstrak (idempoten: marker .ok per sumber) ---
ambil(){ # nama url_s3 [sha16]
  [ -f $LIT_DATA/raw/.$1.ok ] && { say "$1 sudah ada"; return 0; }
  # 2 Okt 13:3x (kelas 13wt: B2 IncompleteRead) → ulang 4× + cek ukuran = objek B2 (job ini tak memuat lib_job)
  say "ambil $1"; _sz=$(lit_s3 ls "$2" $REG | awk -v k="$(basename "$2")" '$4==k{print $3}'); [ -n "$_sz" ] || fail "s3-ukuran-$1"
  for _c in 1 2 3 4; do lit_s3 cp "$2" $LIT_DATA/raw/$1.arsip $REG --only-show-errors && [ "$(stat -c %s $LIT_DATA/raw/$1.arsip)" = "$_sz" ] && break; say "ambil $1: gagal/ukuran beda (percobaan $_c) → ulang 20 dtk"; rm -f $LIT_DATA/raw/$1.arsip; sleep 20; [ $_c = 4 ] && fail "s3-$1"; done
  if [ -n "${3:-}" ]; then echo "$(sha256sum $LIT_DATA/raw/$1.arsip | cut -c1-16)" | grep -q "$3" || fail "sha-$1"; fi
  mkdir -p $LIT_DATA/raw/$1; case "$2" in *.tar.gz|*.tgz) tar -I pigz -xf $LIT_DATA/raw/$1.arsip -C $LIT_DATA/raw/$1 || fail "untar-$1";; *.tar) tar -xf $LIT_DATA/raw/$1.arsip -C $LIT_DATA/raw/$1 || fail "untar-$1";; esac
  rm -f $LIT_DATA/raw/$1.arsip; touch $LIT_DATA/raw/.$1.ok; say "$1 selesai: $(find $LIT_DATA/raw/$1 -type f | wc -l) berkas"
}
ambil devset "$S3L/devset.tar.gz" effcb1b34991e3ba
ambil jember_latih "$S3L/latih_paket.tar.gz"
ambil jember_val "$S3L/val_paket.tar.gz"
ambil cv_jv "$S3/raw/cv_jv_spontan_4.tar.gz"
ambil slr41 "$S3/raw/slr41.tar"
ambil cv_id "$S3/raw/cv_id_26.tar.gz"
ambil slr35 "$S3L/prep_jbr/data_jawa.tar"
[ -f $JOB/manifest/sintetis.jsonl ] && ambil sintetis "$S3/raw/sin_batch1.tar" || say "sintetis dilewati (tanpa manifest)"   # v5: 6.958 wav 16k pabrik VoxCPM2 (indeks per-basename, dir sin_rescue/)
[ "$(ls $LIT_DATA/raw/devset/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
# --- SMOKE: 18 baris ---
say SMOKE; python $JOB/d1_prep.py --manifest $JOB/manifest --raw $LIT_DATA/raw --out $LIT_DATA/out_smoke --limit 18 --jobs 4 || fail smoke-rc
[ "$(grep -c . $LIT_DATA/out_smoke/manifest/train_full.jsonl)" -ge 15 ] || fail smoke-count
# --- KERJA PENUH (resume: wav yang sudah ada dilewati) ---
rm -f $LIT_DATA/raw/*.arsip   # v5: disk 96GB — arsip mentah dibuang setelah ekstraksi (hemat ±25G)
say FULL; python $JOB/d1_prep.py --manifest $JOB/manifest --raw $LIT_DATA/raw --out $LIT_DATA --jobs $(nproc) || fail full-rc
N=$(grep -c . $LIT_DATA/manifest/train_full.jsonl); [ "$N" -ge 20000 ] || fail "final-count n=$N"
rm -rf "${LIT_DATA:?}"/raw   # v5: raw dibuang setelah konversi lulus gerbang (wav 16k sudah jadi); build ulang = unduh ulang S3
cp $LIT_DATA/manifest/*.jsonl $LIT_DATA/manifest/STATS.json $LIT_DATA/out/ && kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=$N runid=$RUNID $(cat $LIT_DATA/manifest/STATS.json | tr -d '\n' | cut -c1-400) $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt; lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/D1_PREP_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
