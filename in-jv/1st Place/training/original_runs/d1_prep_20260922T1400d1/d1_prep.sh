#!/bin/bash
# D1 — persiapan data varian 0 di VM CPU (spot) dengan disk data persisten /data (dipakai lagi oleh job latih). Marker: D1_PREP_DONE/FAIL-<RUNID>.
# DOKCEK (27 Agu 2026): sumber S3 lomba/: devset.tar.gz (sha effcb1b34991e3ba), latih_paket.tar.gz + val_paket.tar.gz (Jember segmen wav), prep_jbr/data_jawa.tar (SLR35 flac),
#  v2/raw/slr41.tar, v2/raw/cv_id_26.tar.gz (cv-corpus-26.0 id, clips mp3), v2/raw/cv_jv_spontan_4.tar.gz (audios mp3). ffmpeg libopus tersedia di Ubuntu 22.04 (paket ffmpeg).
#  Disk GCE device-name=data → /dev/disk/by-id/google-data; Verda: disk non-root (lsblk). soundfile membaca wav PCM.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=d1_prep; S3=s3://lomba-arsip-khafid-2026/lomba/v2; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"; S3L=s3://lomba-arsip-khafid-2026/lomba
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/D1_PREP_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
# --- disk data ---
if mountpoint -q /data || { [ -d /data ] && touch /data/.tulis_ok 2>/dev/null; }; then DEV=""; echo "/data sudah termuat (volume container) — lewati mount"; elif [ -e /dev/disk/by-id/google-data ]; then DEV=/dev/disk/by-id/google-data; else
  ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done; fi
[ -n "$DEV" ] || [ -f /data/.tulis_ok ] || fail no-data-disk
[ -z "$DEV" ] || blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; [ -f /data/.tulis_ok ] || mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p /data/out /data/raw /data/manifest
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 25 ] || fail=disk fail "disk /data ${AVAIL}G<25G"
say "disk $DEV di /data, sisa ${AVAIL}G"
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
# --- deps ---
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y ffmpeg python3-venv python3-pip python3-dev pigz >/dev/null 2>&1 || fail apt   # 15 Sep K1
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libopus || fail deps-libopus
[ -f /data/venv_prep/.ok ] || { python3 -m venv /data/venv_prep && /data/venv_prep/bin/pip install -q --upgrade pip && /data/venv_prep/bin/pip install -q soundfile numpy || fail pip; touch /data/venv_prep/.ok; }
export PATH=/data/venv_prep/bin:$PATH
# --- ambil & ekstrak (idempoten: marker .ok per sumber) ---
ambil(){ # nama url_s3 [sha16]
  [ -f /data/raw/.$1.ok ] && { say "$1 sudah ada"; return 0; }
  say "ambil $1"; aws s3 cp "$2" /data/raw/$1.arsip $REG --only-show-errors || fail "s3-$1"
  if [ -n "${3:-}" ]; then echo "$(sha256sum /data/raw/$1.arsip | cut -c1-16)" | grep -q "$3" || fail "sha-$1"; fi
  mkdir -p /data/raw/$1; case "$2" in *.tar.gz|*.tgz) tar -I pigz -xf /data/raw/$1.arsip -C /data/raw/$1 || fail "untar-$1";; *.tar) tar -xf /data/raw/$1.arsip -C /data/raw/$1 || fail "untar-$1";; esac
  rm -f /data/raw/$1.arsip; touch /data/raw/.$1.ok; say "$1 selesai: $(find /data/raw/$1 -type f | wc -l) berkas"
}
ambil devset "$S3L/devset.tar.gz" effcb1b34991e3ba
ambil jember_latih "$S3L/latih_paket.tar.gz"
ambil jember_val "$S3L/val_paket.tar.gz"
ambil cv_jv "$S3/raw/cv_jv_spontan_4.tar.gz"
ambil slr41 "$S3/raw/slr41.tar"
ambil cv_id "$S3/raw/cv_id_26.tar.gz"
ambil slr35 "$S3L/prep_jbr/data_jawa.tar"
[ -f /root/job/manifest/sintetis.jsonl ] && ambil sintetis "$S3/raw/sin_batch1.tar" || say "sintetis dilewati (tanpa manifest)"   # v5: 6.958 wav 16k pabrik VoxCPM2 (indeks per-basename, dir sin_rescue/)
[ "$(ls /data/raw/devset/indonesian_dev/clips | wc -l)" = 372 ] || fail devset-count
# --- SMOKE: 18 baris ---
say SMOKE; python /root/job/d1_prep.py --manifest /root/job/manifest --raw /data/raw --out /data/out_smoke --limit 18 --jobs 4 || fail smoke-rc
[ "$(grep -c . /data/out_smoke/manifest/train_full.jsonl)" -ge 15 ] || fail smoke-count
# --- KERJA PENUH (resume: wav yang sudah ada dilewati) ---
rm -f /data/raw/*.arsip   # v5: disk 96GB — arsip mentah dibuang setelah ekstraksi (hemat ±25G)
say FULL; python /root/job/d1_prep.py --manifest /root/job/manifest --raw /data/raw --out /data --jobs $(nproc) || fail full-rc
N=$(grep -c . /data/manifest/train_full.jsonl); [ "$N" -ge 20000 ] || fail "final-count n=$N"
rm -rf /data/raw   # v5: raw dibuang setelah konversi lulus gerbang (wav 16k sudah jadi); build ulang = unduh ulang S3
cp /data/manifest/*.jsonl /data/manifest/STATS.json /data/out/ && kill $SYNC 2>/dev/null; aws s3 sync /data/out "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=$N runid=$RUNID $(cat /data/manifest/STATS.json | tr -d '\n' | cut -c1-400) $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/D1_PREP_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=$N"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
