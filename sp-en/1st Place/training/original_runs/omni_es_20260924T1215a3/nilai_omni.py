#!/usr/bin/env python3
"""Nilai hipotesis Omni di dev155 (penilai RESMI skor_resmi.wer + lit_es.pasca). HANYA statistik.
SKALA: Omni ZS dan Omni+LoRA(Bangor) SAMA-SAMA bersih terhadap dev (LoRA dilatih hanya di jendela Bangor 48 sesi non-VAL),
jadi perbandingannya dgn r3 (10,51 utuh / 11,07 seg, diukur ulang 23 Sep) sah pada skala yang sama.
GERBANG PRA-DAFTAR (ditulis SEBELUM run) — ini gerbang KELAYAKAN, bukan gerbang kemas:
  Pertanyaan: layakkah Omni jadi INTI KEDUA di kolam kita? Rujukan: di jv, Omni membawa papan −0,0110 (#5→#3) meski
  Omni sendiri LEBIH BURUK dari pipeline mereka. Jadi ambangnya BUKAN "Omni harus mengalahkan r3".
  • Omni+LoRA ≤ 20,0 WER  ⇒ LAYAK diuji sbg anggota kolam (lanjut ke evaluator lengan teks).
  • 20,0 < WER ≤ 30,0     ⇒ RAGU: tetap diuji di kolam, tapi hanya bila ZS→LoRA memperbaiki ≥ 5 poin (resep bekerja).
  • WER > 30,0 ATAU LoRA tidak memperbaiki ZS ⇒ resep tidak berjalan di es-en ⇒ TUTUP, jangan belanjakan kemas/FP8.
  Keputusan NYATA (dipakai/tidak di paket) tetap di lengan teks bersih: Δk8 ≤ −0,15 dgn kedua lipatan membaik.
PENJAGA LOOP: skor yang dipakai gerbang = SETELAH peringkas loop (run >=6 kata identik -> 1), sama seperti paket v8c.
  Alasan (jv 13 Sep): Omni suka mengulang kata; run-1 mentah 0,2492 -> 0,1863 setelah penjaga = selisih 6,3 poin.
  Kolom 'mentah' tetap dicetak agar besarnya masalah loop terlihat.
Pakai: nilai_omni.py <dir_hyp> <dev_meta.tsv>"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_es                     # noqa: E402
from skor_resmi import wer        # noqa: E402

d, dm = sys.argv[1:3]
REF = {os.path.splitext(r['audio_filename'])[0]: r['transcript']
       for r in csv.DictReader(open(dm, encoding='utf-8'), delimiter='\t')}


def ringkas_loop(t, n=6):
    """Peringkas loop: run >= n kata identik berturut-turut -> 1 kata. Identik dgn `jaga_unit` di kemas/inferensi.py (v8c)
    dan cabang 'ringkas' di harness/evaluator_v8.py. WAJIB untuk Omni: catatan jv 13 Sep — Omni suka mengulang kata,
    run-1 mentah 0,2492 -> 0,1863 SETELAH penjaga loop (selisih 6,3 poin). Tanpa ini, gerbang kelayakan menutup tuas
    ini secara KELIRU."""
    w = t.split()
    o = []
    i = 0
    while i < len(w):
        j = i
        while j < len(w) and w[j].lower() == w[i].lower():
            j += 1
        o += w[i:j] if j - i < n else [w[i]]
        i = j
    return ' '.join(o)


def baca(f):
    h = {}
    for l in open(f, encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) >= 2:
            h[os.path.splitext(p[0])[0]] = p[1]
    return h


T = {}
print(f'{"varian":14s} {"n":>5s} {"mentah":>7s} {"+ringkas":>9s} {"+pasca":>7s} {"kosong":>7s}')
for m in ('omni_zs', 'omni_lora'):
    f = os.path.join(d, f'hyp_dev_{m}.tsv')
    if not os.path.exists(f):
        print(f'HILANG {f}')
        continue
    H = baca(f)
    R = {k: v for k, v in REF.items() if k in H}
    w = wer(R, H) * 100
    HR = {k: ringkas_loop(H[k]) for k in R}
    wr = wer(R, HR) * 100
    wp = wer(R, {k: lit_es.pasca(HR[k]) for k in R}) * 100
    ko = sum(1 for k in R if not H[k].strip())
    T[m] = min(wr, wp)
    print(f'{m:14s} {len(R):5d} {w:7.2f} {wr:9.2f} {wp:7.2f} {ko:7d}')
kurang = [m for m in ('omni_zs', 'omni_lora') if m not in T]
assert not kurang, f'hyp kurang: {kurang}'
d_lora = T['omni_zs'] - T['omni_lora']
print(f'ZS → LoRA: {-d_lora:+.2f} poin (LoRA {T["omni_lora"]:.2f} vs ZS {T["omni_zs"]:.2f})')
print('acuan skala yang sama: r3 dev utuh 10,51 · seg12 11,07 (diukur ulang 23 Sep)')
if T['omni_lora'] <= 20.0:
    v = 'LAYAK (≤20) ⇒ uji sebagai anggota kolam di lengan teks'
elif T['omni_lora'] <= 30.0 and d_lora >= 5.0:
    v = f'RAGU tapi resep BEKERJA (ZS→LoRA −{d_lora:.1f}) ⇒ tetap uji di kolam'
else:
    v = 'TUTUP — resep tidak berjalan di es-en; jangan belanjakan kemas/FP8'
print(f'VONIS kelayakan Omni: {v}')
