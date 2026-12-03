#!/bin/bash
# C4 — siapkan dua korpus podcast MDC (Hari Minggoean + Homostoria) sbg sumber latih ASLI utk t0.
# ALASAN (terukur): audit 10 Sep menamai plafon = DATA, khususnya "nol jam percakapan Jawa-Tengah sedomain".
#   kedua korpus = 23,6 jam ujaran spontan penutur beraksen Jawa; LISENSI CC-BY-SA-4.0 (bukan NC → lolos
#   syarat MPL) dan SUDAH ada di MDC → kewajiban "publikasikan data eksternal" otomatis terpenuhi.
#   task resmi kedua dataset = ASR (memang diperuntukkan latih).
# DOKCEK: (1) halaman dataset MDC membuka lisensi CC-BY-SA-4.0 utk keduanya (mozilladatacollection.com/datasets/
#   cmhlvswz200fio007c7szypw8 = Hari Minggoean; cmiepnyu1001jo207hzslvb5m = Homostoria); (2) transkrip ada di
#   EKOR arsip sbg Transcript_*.tsv berkolom sama dgn Jember (Audio file/Start/End/Text) — sesi 5 Sep memeriksa
#   KEPALA arsip lalu menyimpulkan "tanpa transkrip", itu keliru; (3) ffmpeg tersedia di image Verda (apt).
# RESUME (skip-done): klip yang sudah ada di <out>/manifest.jsonl dilewati → relaunch MELANJUTKAN.
# Env: RUNID (wajib). Keluaran: B2 raw/podcast_wav.tar + raw/podcast_train.jsonl + run dir. Marker: C4_PODCAST_DONE/FAIL-<RUNID>.
set -u
RUNID="${RUNID:?RUNID wajib}"
NAME=c4_podcast; S3=s3://lomba-arsip-khafid-2026/lomba/v2; MDC=s3://lomba-arsip-khafid-2026/lomba/mdc_raw
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out; OUT=/data/out_podcast
TARA="1762320200795-Hari Minggoean.tar.gz"; TARB="1763685862325-homostoria.tar.gz"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/C4_PODCAST_FAIL-$RUNID" $REG; aws s3 sync /data/out_podcast "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
if [ -e /dev/disk/by-id/google-data ]; then DEV=/dev/disk/by-id/google-data; else
  ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done; fi
[ -n "$DEV" ] || fail no-data-disk; blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
mkdir -p $OUT
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 20 ] || { fail=disk; fail "disk ${AVAIL}G<20G"; }
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G" >> $LOG; aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out_podcast "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
say deps; export DEBIAN_FRONTEND=noninteractive; apt-get -qq update >/dev/null 2>&1
apt-get -qq install -y ffmpeg python3 >/dev/null 2>&1 || fail apt
command -v ffmpeg >/dev/null || fail deps-ffmpeg
say "unduh dua tar podcast dari MDC"
[ -f "/data/$TARA" ] || aws s3 cp "$MDC/podcast_minggoean/$TARA" "/data/$TARA" $REG --only-show-errors || fail unduh-minggoean
[ -f "/data/$TARB" ] || aws s3 cp "$MDC/podcast_homostoria/$TARB" "/data/$TARB" $REG --only-show-errors || fail unduh-homostoria
say "bahan siap: $(du -sh /data/*.tar.gz | tr '\n' ' ')"
say "SMOKE: buka tar, temukan TSV, potong 1 segmen nyata (bukti pipa hidup ujung-ke-ujung)"
mkdir -p /tmp/_smoke; python3 - "$TARA" <<'PY' || fail smoke
import sys, tarfile, os, subprocess
t = tarfile.open('/data/'+sys.argv[1], 'r:gz')
tsv = next((m.name for m in t.getmembers() if m.name.lower().endswith('.tsv')), None)
assert tsv, 'TSV tidak ada di arsip'
p = '/tmp/_smoke/tsv'; open(p, 'wb').write(t.extractfile(tsv).read())
n = sum(1 for _ in open(p, encoding='utf-8'))
print('TSV ketemu:', tsv, '·', n, 'baris', flush=True)
assert n > 100, 'TSV terlalu pendek'
mp3 = next((m for m in t.getmembers() if m.name.lower().endswith('.mp3')), None)
assert mp3, 'tidak ada mp3'
open('/tmp/_smoke/uji.mp3', 'wb').write(t.extractfile(mp3).read())
r = subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-ss','0','-to','3','-i','/tmp/_smoke/uji.mp3',
                    '-ar','16000','-ac','1','-c:a','pcm_s16le','/tmp/_smoke/uji.wav'], capture_output=True)
assert r.returncode == 0 and os.path.getsize('/tmp/_smoke/uji.wav') > 4000, 'potong ffmpeg gagal'
print('SMOKE lulus: potong 3 dtk jadi', os.path.getsize('/tmp/_smoke/uji.wav'), 'bita', flush=True)
PY
say "FULL podcast"
python3 /root/job/c4_podcast.py --tarA "/data/$TARA" --tarB "/data/$TARB" --out $OUT 2>&1 | tee -a $OUT/c4_full.log || fail full
NH=$(grep -c . $OUT/manifest.jsonl 2>/dev/null || echo 0)
[ "$NH" -ge 5000 ] || fail "hitung-manifest-$NH"
DUR=$(python3 -c "
import json,wave
t=0.0
for l in open('$OUT/manifest.jsonl'):
    r=json.loads(l); w=wave.open('$OUT/'+r['audio']); t+=w.getnframes()/w.getframerate()
print(round(t/3600,2))")
say "selesai: $NH klip · $DUR jam"
# --- ARTEFAK FORMAT-EXTRA utk t0_varian0.sh: raw/podcast_wav.tar berisi wav_podcast/ + raw/podcast_train.jsonl
say "susun artefak format-EXTRA"
rm -rf /data/ex && mkdir -p /data/ex/wav_podcast
cp $OUT/wav/*.wav /data/ex/wav_podcast/ || fail extra-cp
tar -cf /data/ex/podcast_wav.tar -C /data/ex wav_podcast || fail extra-tar
python3 - <<'PY' || fail extra-jsonl
import sys; sys.path.insert(0, '/root/job')
from lib_extra import tulis_extra
n = tulis_extra(open('/data/out_podcast/manifest.jsonl', encoding='utf-8'),
                '/data/ex/podcast_train.jsonl', 'podcast', '/data/out_podcast/wav', 'wav_podcast')
assert n >= 1000, f'hanya {n} baris EXTRA'
PY
NEX=$(grep -c . /data/ex/podcast_train.jsonl); NWE=$(ls /data/ex/wav_podcast | wc -l)
[ "$NEX" -ge 5000 ] && [ "$NWE" -ge "$NEX" ] || fail "extra-hitung jsonl=$NEX wav=$NWE"
grep -q '"sumber": "dev"' /data/ex/podcast_train.jsonl && fail extra-dev-bocor
aws s3 cp /data/ex/podcast_train.jsonl "$S3/raw/podcast_train.jsonl" $REG --only-show-errors || fail s3-extra-jsonl
aws s3 cp /data/ex/podcast_wav.tar "$S3/raw/podcast_wav.tar" $REG --only-show-errors || fail s3-extra-tar
aws s3 sync $OUT/wav "$OUTS3/wav" $REG --only-show-errors || fail s3-wav
aws s3 cp $OUT/manifest.jsonl "$OUTS3/manifest.jsonl" $REG --only-show-errors || fail s3-manifest
echo "n=$NH jam=$DUR extra=$NEX runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt
aws s3 cp /tmp/done.txt "$MARK/C4_PODCAST_DONE-$RUNID" $REG || fail s3-marker-done
say "DONE n=$NH jam=$DUR"; aws s3 cp $LOG "$OUTS3/job.out" $REG
kill $SYNC 2>/dev/null
sleep 5; poweroff
