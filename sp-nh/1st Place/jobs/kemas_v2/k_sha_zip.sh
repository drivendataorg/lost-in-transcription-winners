#!/bin/bash
# K_SHA_ZIP (1 Okt): sha256 PENUH zip kandidat (celah ledger REPRODUKSI-v29b §3) — streaming dari B2, tanpa simpan. CPU saja.
# DOKCEK: kerangka marker/denyut = jobs/amith/k_zaca_prep.sh; cocokkan 16 awal dgn sha16 marker kprep (gagal-nyaring bila beda).
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop background loops when the job ends (the cloud VM used to power off)
RUNID="${RUNID:?RUNID wajib}"; VER="${VER:?VER wajib}"; SHA16="${SHA16:?SHA16 wajib}"; NAME=k_sha_zip; S3=$LIT_STORE/lomba/nah; MARK=$S3/v2/markers; OUTS3=$S3/v2/$NAME/$RUNID
REG=""; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out; OUT=$LIT_DATA/out_sha; mkdir -p $OUT   # bucket = local folder $LIT_STORE (lit_s3)
exec > >(tee -a "$LOG") 2>&1   # job log (the cloud launcher used to capture it)
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/fail_$RUNID.txt "$MARK/K_SHA_ZIP_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 1; }
lit_s3 ls "$MARK/K_SHA_ZIP_DONE-$RUNID" $REG >/dev/null 2>&1 && { say "sudah DONE (skip-done)"; exit 0; }
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 5 ] || fail=disk fail "disk ${AVAIL}G"
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
say deps; lit_need sha256sum curl python3   # checked, not installed
Z=$S3/kemas/$VER/submission_nah_$VER.zip; UK=$(lit_s3 ls $Z $REG | awk '{print $3}'); [ -n "$UK" ] || fail zip-tiada
say "SMOKE: zip $Z ada, $UK B"
# 3 Okt (insiden shav35: stream tunggal putus di 15,56/39,73 GB; log diam >30 mnt = risiko MATI-BISU): baca per POTONGAN Range 512 MiB berurutan
#   dgn ulang per potongan (presign + curl; lit_s3 presign = URL file:// lokal), sha256 diperbarui berurutan → putus koneksi tak menggagalkan; DENYUT tiap potongan ke log.
T0=$(date +%s); URL=$(lit_s3 presign $Z --expires-in 43200 $REG) || fail presign
python3 - "$URL" "$UK" "$OUT" <<'PYS' || fail stream
import hashlib, subprocess, sys, time
url, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; P = 512 << 20; h = hashlib.sha256(); got = 0; t0 = time.time()
for a in range(0, n, P):
    z = min(n, a + P) - 1
    for coba in range(1, 9):
        r = subprocess.run(['curl', '-sS', '-f', '--connect-timeout', '30', '--max-time', '900', '-r', f'{a}-{z}', url], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == z - a + 1: break
        print(f'potongan {a}-{z} gagal (rc {r.returncode}, {len(r.stdout)} B) percobaan {coba} → ulang', flush=True); time.sleep(10 * coba)
    else: sys.exit(f'potongan {a}-{z} gagal 8x')
    h.update(r.stdout); got += len(r.stdout)
    print(f'DENYUT {got}/{n} B ({got / max(1, time.time() - t0) / 1e6:.1f} MB/s)', flush=True)
open(f'{out}/bytes.txt', 'w').write(f'{got}\n'); open(f'{out}/sha256.txt', 'w').write(h.hexdigest() + '\n')
PYS
sleep 2; N=$(cat $OUT/bytes.txt); S=$(cat $OUT/sha256.txt); say "DENYUT selesai $(( $(date +%s) - T0 )) s bytes=$N sha256=$S"
[ "$N" = "$UK" ] || fail "bytes $N != $UK"; [ "${S:0:16}" = "$SHA16" ] || fail "sha16 ${S:0:16} != $SHA16"
echo "SHAZIP n=$N ver=$VER sha256=$S sha16_cocok=$SHA16 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done_$RUNID.txt
say "DONE n=$N"; lit_s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/K_SHA_ZIP_DONE-$RUNID" $REG || fail marker
exit 0
