#!/usr/bin/env python3
"""GERBANG teks sintetis: apakah profilnya cocok dengan DEVSET? HANYA statistik — tak pernah mencetak teks.
Sasaran diambil dari otopsi `harness/bedah_dev.py` (23 Sep, 155 klip devset). Metode label bahasa = KATA FUNGSI
(kelas tertutup, kata ambigu dibuang) — sama persis dgn otopsi, supaya kedua angka bisa dibandingkan langsung.
GERBANG PRA-DAFTAR (ditulis SEBELUM teks dibangkitkan). Teks LAYAK disuarakan bila SEMUA ini benar:
  1. porsi kata Spanyol rata-rata dalam **35–55 %**            (devset 45,5 %)
  2. klip campur dua bahasa ≥ **70 %**                          (devset 82 %)
  3. titik pindah per klip: median **1–4**                      (devset 2)
  4. panjang run: Spanyol **5–14** dan Inggris **5–16** (rata)  (devset 9,3 / 10,2)
  5. kata per klip: median **15–40**                            (devset 24)
  6. diakritik muncul di ≥ **50 %** klip                        (devset 77 %)
Gagal salah satu ⇒ TIDAK disuarakan; perbaiki prompt/sampling dulu. Ini mencegah kita memproduksi ribuan jam
"Spanglish palsu" yang distribusinya tak ada hubungannya dgn set uji.
Pakai: nilai_teks.py <teks.jsonl>"""
import collections
import json
import re
import sys

ES = set('que de la el los las un una y pero porque entonces asi muy mas todo toda todos cuando tambien para por con '
         'sin este esta esto eso esa aqui alla ahora despues siempre nunca algo nada bien yo ella nosotros ellos hay '
         'esta estan era fue tiene tengo hacer decir ir voy vamos estaba eran mucho poco otro otra cada desde hasta '
         'sobre entre ademas aunque mientras quien cual cuanto donde'.split())
EN = set('the and is are was were you to of that this in on for with but so just like really very your his her they '
         'we he she does did have has had will would can could about because when then there here what who how from '
         'them their our been being does dont im its thats gonna wanna yeah okay know think going'.split())
AMBIGU = set('no a me mi tu su si son ser un en el la o'.split())
ES -= AMBIGU
EN -= AMBIGU


def kata(t):
    return [w for w in re.sub(r"[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ' ]", ' ', t).lower().split() if len(w) > 1]


def label_urut(ws):
    lab = ['s' if w in ES else 'e' if w in EN else '?' for w in ws]
    akhir = '?'
    for i, x in enumerate(lab):
        if x != '?':
            akhir = x
        elif akhir != '?':
            lab[i] = akhir
    akhir = '?'
    for i in range(len(lab) - 1, -1, -1):
        if lab[i] != '?':
            akhir = lab[i]
        elif akhir != '?':
            lab[i] = akhir
    return [x for x in lab if x != '?']


rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
if not rows:
    print('GAGAL: berkas kosong')
    sys.exit(2)
wpk, sw, rasio, res, ren = [], [], [], [], []
campur = diak = 0
for r in rows:
    w = kata(r['teks'])
    wpk.append(len(w))
    if re.search(r'[áéíóúüñÁÉÍÓÚÜÑ]', r['teks']):
        diak += 1
    lab = label_urut(w)
    if len(lab) < 2:
        continue
    sw.append(sum(1 for i in range(1, len(lab)) if lab[i] != lab[i - 1]))
    rasio.append(lab.count('s') / len(lab))
    if 0 < lab.count('s') < len(lab):
        campur += 1
    i = 0
    while i < len(lab):
        j = i
        while j < len(lab) and lab[j] == lab[i]:
            j += 1
        (res if lab[i] == 's' else ren).append(j - i)
        i = j
md = lambda x: sorted(x)[len(x) // 2] if x else 0
rr = 100 * sum(rasio) / max(len(rasio), 1)
pc = 100 * campur / max(len(rows), 1)
ms = md(sw)
ares = sum(res) / max(len(res), 1)
aren = sum(ren) / max(len(ren), 1)
mw = md(wpk)
pd = 100 * diak / max(len(rows), 1)
hb = collections.Counter()
for x in rasio:
    hb['0-10%' if x < .1 else '10-30%' if x < .3 else '30-50%' if x < .5 else '50-70%' if x < .7 else '70-100%'] += 1
print(f'giliran={len(rows)} · percakapan={len({r["convo"] for r in rows})}')
print(f'{"ukuran":34s} {"SINTETIS":>10s} {"DEVSET":>10s} {"gerbang":>14s}  status')
cek = [('porsi kata Spanyol (rata, %)', rr, 45.5, 35, 55),
       ('klip campur dua bahasa (%)', pc, 82.0, 70, 100),
       ('titik pindah/klip (median)', ms, 2, 1, 4),
       ('run Spanyol (rata kata)', ares, 9.3, 5, 14),
       ('run Inggris (rata kata)', aren, 10.2, 5, 16),
       ('kata/klip (median)', mw, 24, 15, 40),
       ('klip berdiakritik (%)', pd, 77.0, 50, 100)]
lolos = True
for nama, nilai, dev, lo, hi in cek:
    ok = lo <= nilai <= hi
    lolos = lolos and ok
    print(f'{nama:34s} {nilai:10.1f} {dev:10.1f} {f"{lo}-{hi}":>14s}  {"OK" if ok else "GAGAL"}')
print(f'sebaran porsi Spanyol: {dict(sorted(hb.items()))}')
print(f'VONIS gerbang teks: {"LAYAK ⇒ boleh disuarakan" if lolos else "TIDAK LAYAK ⇒ perbaiki prompt/sampling, JANGAN disuarakan"}')
