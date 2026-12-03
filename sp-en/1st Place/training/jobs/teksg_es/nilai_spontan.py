#!/usr/bin/env python3
"""GERBANG SPONTANITAS teks sintetis v2 (pra-daftar 24 Sep 09:40, dari otopsi_sintesis). HANYA statistik. Nilai devset (per 100 kata) di kurung.
LOLOS bila SEMUA: pengisi (uh um eh oh mm ay em; tanpa 'este') 0,5–2,0 (1,00) · giliran berpengisi 12–40 % (23,9) · penanda wacana 3,0–7,5 (5,0) ·
  ulang kata-kembar 0,4–1,8 (0,92) · tanya '?' 0,5–1,8 (1,02) · digit ≤0,25 (0,10) · seru '!' ≤0,15 (0,02) · koma ≤3,5 (1,24) · kapital tengah-kalimat ≤2,2 % (1,1).
Pakai: nilai_spontan.py <teks.jsonl> [kolom=teks]"""
import json, re, sys
rows = [json.loads(l)[sys.argv[2] if len(sys.argv) > 2 else 'teks'] for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
P = {'uh', 'um', 'uhm', 'umm', 'hmm', 'mm', 'mhm', 'er', 'erm', 'ah', 'oh', 'huh', 'eh', 'em', 'emm', 'ay', 'mmm'}
WAC = ['you know', 'i mean', 'like', 'so', 'well', 'right', 'okay', 'ok', 'yeah', 'actually', 'basically', 'anyway', 'literally',
       'o sea', 'bueno', 'pues', 'entonces', 'mira', 'oye', 'sabes', 'digo', 'tipo', 'vale', 'ya', 'verdad', 'claro', 'fíjate', 'imagínate']
W = [re.findall(r"[a-záéíóúüñ']+|\d+", t.lower()) for t in rows]; n = sum(map(len, W)) or 1; per = lambda c: 100 * c / n
semua = ' '.join(' '.join(w) for w in W)
kap = kapn = 0
for t in rows:
    for s in re.split(r'[.!?¿¡]+', t):
        for x in s.strip().split()[1:]:
            kapn += 1; kap += bool(re.match(r'[A-ZÁÉÍÓÚÑ]', x)) and x not in ('I', "I'm", "I'll", "I've", "I'd")
U = [('pengisi /100', per(sum(1 for w in W for x in w if x in P)), 0.5, 2.0, 1.00),
     ('giliran berpengisi %', 100 * sum(1 for w in W if any(x in P for x in w)) / len(W), 12, 40, 23.9),
     ('penanda wacana /100', per(sum(len(re.findall(r'\b' + re.escape(m) + r'\b', semua)) for m in WAC)), 3.0, 7.5, 5.0),
     ('ulang kata-kembar /100', per(sum(1 for w in W for a, b in zip(w, w[1:]) if a == b)), 0.4, 1.8, 0.92),
     ('tanya ? /100', per(sum(t.count('?') for t in rows)), 0.5, 1.8, 1.02),
     ('digit /100', per(sum(len(re.findall(r'\d+', t)) for t in rows)), 0, 0.25, 0.10),
     ('seru ! /100', per(sum(t.count('!') for t in rows)), 0, 0.15, 0.02),
     ('koma /100', per(sum(t.count(',') for t in rows)), 0, 3.5, 1.24),
     ('kapital tengah-kalimat %', 100 * kap / max(kapn, 1), 0, 2.2, 1.1)]
ok = True
print(f'giliran {len(rows)} · kata {n}')
print(f'{"ukuran":26s} {"SINTETIS":>9s} {"DEVSET":>8s} {"gerbang":>12s} status')
for lab, v, lo, hi, dv in U:
    s = lo <= v <= hi; ok &= s
    print(f'{lab:26s} {v:9.2f} {dv:8.2f} {lo:5.2f}-{hi:5.2f}  {"OK" if s else "GAGAL"}')
print('VONIS spontanitas: ' + ('LAYAK' if ok else 'TIDAK LAYAK'))
sys.exit(0 if ok else 3)
