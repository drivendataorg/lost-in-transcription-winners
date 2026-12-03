#!/usr/bin/env python3
"""Ringkas keluaran nilai_teks.py → "NOK JARAK" (HANYA statistik). NOK = ukuran lolos dari 7; JARAK = jumlah |nilai − devset| /
lebar rentang gerbang per ukuran (pemecah seri: dua model sama-sama 7/7 → yang profilnya paling dekat devset menang).
Pakai: skor_adu.py <nilai.txt>"""
import re
import sys

POLA = re.compile(r'^(.+?)\s{2,}(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)-(-?[\d.]+)\s+(OK|GAGAL)\s*$')
nok = 0
jarak = 0.0
n = 0
for ln in open(sys.argv[1], encoding='utf-8'):
    m = POLA.match(ln.rstrip('\n'))
    if not m:
        continue
    v, dv, lo, hi = (float(m.group(i)) for i in (2, 3, 4, 5))
    jarak += abs(v - dv) / max(hi - lo, 1e-9)
    nok += m.group(6) == 'OK'
    n += 1
if n != 7:
    print(f'0 99.00 (ukuran terbaca {n}, bukan 7)')
    sys.exit(0)
print(f'{nok} {jarak:.2f}')
