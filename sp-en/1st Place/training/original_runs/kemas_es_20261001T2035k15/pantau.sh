#!/bin/bash
# Pengawas job: pakai: pantau.sh <RUNID>
R="${1:?RUNID wajib}"; J="${2:-kemas_es}"; MK="$(echo $J | tr a-z A-Z)_"
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
B=s3://lomba-arsip-khafid-2026/lomba/es/v2
T=/tmp/${J}_$R.txt; : > $T.seen
for i in $(seq 1 100); do
  aws s3 cp $B/$J/$R/job.out $T $REG >/dev/null 2>&1 || true
  if [ -s $T ]; then
    grep -anE '^\[[0-9]|FAIL|GAGAL|deps ok|deps vllm|vLLM siap|SELESAI |DONE |Error|Traceback|ada != utuh|dekode ' $T | grep -vE 'DENYUT ' > $T.now 2>/dev/null || true
    comm -13 $T.seen <(sort -n -u $T.now) 2>/dev/null | cut -d: -f2- | sed 's/^/B2: /'
    sort -n -u $T.now > $T.seen
  fi
  for M in ${MK}DONE ${MK}FAIL; do
    if aws s3 ls $B/markers/$M-$R $REG >/dev/null 2>&1; then
      echo "MARKER $M: $(aws s3 cp $B/markers/$M-$R - $REG 2>/dev/null | head -2)"; exit 0
    fi
  done
  sleep 120
done
echo "pengawas habis waktu (200 mnt) tanpa marker"
