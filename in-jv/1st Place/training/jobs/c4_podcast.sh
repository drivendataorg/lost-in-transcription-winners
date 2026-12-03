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
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/lit_env.sh"   # job folder = this script's folder; lit_env.sh checks LIT_DATA/LIT_STORE and defines lit_s3/lit_need
set -u
RUNID="${RUNID:?RUNID wajib}"
NAME=c4_podcast; S3=$LIT_STORE/lomba/v2; MDC=$LIT_STORE/lomba/mdc_raw
REG=""
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG="$LIT_DATA/logs/${NAME}_$RUNID.out"; OUT=$LIT_DATA/out_podcast
exec > >(tee -a "$LOG") 2>&1   # the original launcher redirected the job output into this log
TARA="1762320200795-Hari Minggoean.tar.gz"; TARB="1763685862325-homostoria.tar.gz"
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail.txt; lit_s3 cp $LIT_DATA/tmp/fail.txt "$MARK/C4_PODCAST_FAIL-$RUNID" $REG; lit_s3 sync $LIT_DATA/out_podcast "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop the background log/sync loops when the job ends
mkdir -p $OUT
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 20 ] || { fail=disk; fail "disk ${AVAIL}G<20G"; }
# DUA loop (12 Sep 2026): denyut log 60 dtk TERPISAH dari sinkronisasi 300 dtk, supaya unggahan log tak
# tersendat ketika isi out/ membesar — cacat "bisu palsu" yang menipu di job collage hari ini.
( while true; do echo "DENYUT-DISK $(date -u +%H:%M) sisa $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G" >> $LOG; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; sleep 60; done ) &
HEART=$!
( while true; do lit_s3 sync $LIT_DATA/out_podcast "$OUTS3/out" $REG --only-show-errors; sleep 300; done ) &
SYNC=$!
say deps; lit_need ffmpeg python3   # system packages are checked, not installed
command -v ffmpeg >/dev/null || fail deps-ffmpeg
say "unduh dua tar podcast dari MDC"
[ -f "$LIT_DATA/$TARA" ] || lit_s3 cp "$MDC/podcast_minggoean/$TARA" "$LIT_DATA/$TARA" $REG --only-show-errors || fail unduh-minggoean
[ -f "$LIT_DATA/$TARB" ] || lit_s3 cp "$MDC/podcast_homostoria/$TARB" "$LIT_DATA/$TARB" $REG --only-show-errors || fail unduh-homostoria
say "bahan siap: $(du -sh $LIT_DATA/*.tar.gz | tr '\n' ' ')"
say "SMOKE: buka tar, temukan TSV, potong 1 segmen nyata (bukti pipa hidup ujung-ke-ujung)"
mkdir -p $LIT_DATA/tmp/_smoke; python3 - "$TARA" <<'PY' || fail smoke
import sys, tarfile, os, subprocess
D = os.environ['LIT_DATA']; T = D + '/tmp/_smoke'
t = tarfile.open(D + '/' + sys.argv[1], 'r:gz')
tsv = next((m.name for m in t.getmembers() if m.name.lower().endswith('.tsv')), None)
assert tsv, 'TSV tidak ada di arsip'
p = T + '/tsv'; open(p, 'wb').write(t.extractfile(tsv).read())
n = sum(1 for _ in open(p, encoding='utf-8'))
print('TSV ketemu:', tsv, '·', n, 'baris', flush=True)
assert n > 100, 'TSV terlalu pendek'
mp3 = next((m for m in t.getmembers() if m.name.lower().endswith('.mp3')), None)
assert mp3, 'tidak ada mp3'
open(T + '/uji.mp3', 'wb').write(t.extractfile(mp3).read())
r = subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-ss','0','-to','3','-i',T + '/uji.mp3',
                    '-ar','16000','-ac','1','-c:a','pcm_s16le',T + '/uji.wav'], capture_output=True)
assert r.returncode == 0 and os.path.getsize(T + '/uji.wav') > 4000, 'potong ffmpeg gagal'
print('SMOKE lulus: potong 3 dtk jadi', os.path.getsize(T + '/uji.wav'), 'bita', flush=True)
PY
say "FULL podcast"
python3 $JOB/c4_podcast.py --tarA "$LIT_DATA/$TARA" --tarB "$LIT_DATA/$TARB" --out $OUT 2>&1 | tee -a $OUT/c4_full.log || fail full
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
rm -rf "${LIT_DATA:?}"/ex && mkdir -p $LIT_DATA/ex/wav_podcast
cp $OUT/wav/*.wav $LIT_DATA/ex/wav_podcast/ || fail extra-cp
tar -cf $LIT_DATA/ex/podcast_wav.tar -C $LIT_DATA/ex wav_podcast || fail extra-tar
python3 - <<'PY' || fail extra-jsonl
import os, sys; sys.path.insert(0, os.environ['LIT_TOOLS']); D = os.environ['LIT_DATA']
from lib_extra import tulis_extra
n = tulis_extra(open(f'{D}/out_podcast/manifest.jsonl', encoding='utf-8'),
                f'{D}/ex/podcast_train.jsonl', 'podcast', f'{D}/out_podcast/wav', 'wav_podcast')
assert n >= 1000, f'hanya {n} baris EXTRA'
PY
NEX=$(grep -c . $LIT_DATA/ex/podcast_train.jsonl); NWE=$(ls $LIT_DATA/ex/wav_podcast | wc -l)
[ "$NEX" -ge 5000 ] && [ "$NWE" -ge "$NEX" ] || fail "extra-hitung jsonl=$NEX wav=$NWE"
grep -q '"sumber": "dev"' $LIT_DATA/ex/podcast_train.jsonl && fail extra-dev-bocor
lit_s3 cp $LIT_DATA/ex/podcast_train.jsonl "$S3/raw/podcast_train.jsonl" $REG --only-show-errors || fail s3-extra-jsonl
lit_s3 cp $LIT_DATA/ex/podcast_wav.tar "$S3/raw/podcast_wav.tar" $REG --only-show-errors || fail s3-extra-tar
lit_s3 sync $OUT/wav "$OUTS3/wav" $REG --only-show-errors || fail s3-wav
lit_s3 cp $OUT/manifest.jsonl "$OUTS3/manifest.jsonl" $REG --only-show-errors || fail s3-manifest
echo "n=$NH jam=$DUR extra=$NEX runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done.txt
lit_s3 cp $LIT_DATA/tmp/done.txt "$MARK/C4_PODCAST_DONE-$RUNID" $REG || fail s3-marker-done
say "DONE n=$NH jam=$DUR"; lit_s3 cp $LOG "$OUTS3/job.out" $REG
kill $SYNC 2>/dev/null
exit 0
