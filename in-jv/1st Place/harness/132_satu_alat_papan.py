#!/usr/bin/env python3
"""132 — SATU ALAT UKUR PAPAN untuk semua kiriman (dibuat 27 Sep 2026 22:5x atas permintaan user
"1 alat ukur akurat untuk semua paket submisi, penting utk v23 dst").

Prinsip: fit LEVEL (bukan pasangan) papan = a + Σ b_i·x_i pada kiriman berskor yang baris sonarnya
(125_sonar) + dekomposisinya (127) TERUKUR UTUH dengan kode paket asli. Ketajaman dilaporkan sebagai
LOO-RMS (poin ×100): "akurat" berarti angka ini, bukan klaim.

Himpunan titik (sonar/sonar_ulang_20260927.tsv, v7 = v7p):
  UTUH 8  : v7p v9p v10p (rantai Qwen satu model, pemilih asli via ast) + v13 v14 v15 v16 v22 (Omni runtime-setia)
  PROKSI 4: v2b8 v3cb8 v4b8 v5g — tanpa tahap latih-dev (beda paketnya justru di situ; RENCANA-V2 27 Sep 11:2x)
            → tak boleh masuk fit; disertakan hanya utk menunjukkan kerusakannya (LOO ≥0,86 poin).
Skor papan: kalibrasi_129_v2.json 'pasangan' + RENCANA-V2 baris 241 (v2 0,2923 · v3c 0,2726) + REPRODUKSI-V4 (v4 0,2604).

Pemakaian (CPU, <2 dtk):  python3 132_satu_alat_papan.py [berkas_kandidat ...]
  berkas_kandidat = keluaran 125_sonar (baris tsv) dan/atau 127_dekomposisi (baris "nama kata … sub-lain …");
  setiap nama yang bukan kiriman berskor dianggap KANDIDAT dan diramal dengan rumus yang sama.
Contoh: python3 132_satu_alat_papan.py sonar/hasil_v23a_j03.txt sonar/hasil_v23a2_wj3_sonar.txt sonar/hasil_v23a2_wj3_dekomp.txt
"""
import re, sys, os, itertools
import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
PAPAN = {'v2b8': .2923, 'v3cb8': .2726, 'v4b8': .2604, 'v5g': .2506, 'v7p': .2489, 'v9p': .2368, 'v10p': .2335,
         'v13': .2225, 'v14': .2235, 'v15': .2154, 'v16': .2160, 'v22': .2096}
UTUH = ['v7p', 'v9p', 'v10p', 'v13', 'v14', 'v15', 'v16', 'v22']
OMNI = ['v13', 'v14', 'v15', 'v16', 'v22']
QWEN = ['v2b8', 'v3cb8', 'v4b8', 'v5g', 'v7p', 'v9p', 'v10p']
RX = re.compile(r'^(\S+)\s+kata \d+ · non-id\s+\d+: varian\s+([\d.]+) · sub-lain\s+([\d.]+) · hilang\s+([\d.]+) \| id salah\s+([\d.]+) \| sisipan\s+([\d.]+)')

def baca(path, rows):
    kol = None
    for ln in open(path, errors='replace'):
        p = ln.rstrip('\n').split('\t')
        if p[0] == 'nama' and len(p) > 10: kol = p; continue
        if kol and len(p) == len(kol) and p[1] == '372/372':
            try: rows.setdefault(p[0], {}).update({k: float(v) for k, v in zip(kol[2:], p[2:])})
            except ValueError: pass
        m = RX.match(ln)
        if m:
            v, s, h, i, sp = map(float, m.groups()[1:])
            rows.setdefault(m.group(1), {}).update(varian=v, sub=s, hilang=h, idsalah=i, sisipan=sp)

rows = {}
baca(D + '/sonar/sonar_ulang_20260927.tsv', rows)
baca(D + '/sonar/dekomposisi_ulang_20260927.txt', rows)
for f in sys.argv[1:]: baca(f, rows)
kand = [n for n in rows if n not in PAPAN and 'penuh' in rows[n] and 'sub' in rows[n]]
hilang = [n for n in PAPAN if n not in rows or 'sub' not in rows[n]]
assert not hilang, f'baris sonar/dekomposisi kiriman berskor tidak lengkap: {hilang}'

def fit(names, feats):
    X = np.array([[1.0] + [rows[n][f] for f in feats] for n in names]); y = np.array([PAPAN[n] * 100 for n in names])
    b = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ b; loo = []
    for i in range(len(names)):
        m = np.ones(len(names), bool); m[i] = False
        loo.append(y[i] - X[i] @ np.linalg.lstsq(X[m], y[m], rcond=None)[0])
    return b, np.sqrt(np.mean(res ** 2)), np.sqrt(np.mean(np.square(loo))), float(np.max(np.abs(loo)))

def ramal(b, feats, r): return (b[0] + sum(bi * r[f] for bi, f in zip(b[1:], feats))) / 100

FEAT = ['penuh', 'nonid', 'id', 'jv', 'both', 'unk', 'S', 'D', 'I', 'varian', 'sub', 'hilang', 'idsalah', 'sisipan']
GANDA = [list(c) for c in itertools.combinations(['penuh', 'nonid', 'sub', 'hilang', 'sisipan', 'idsalah', 'D', 'I', 'S'], 2)]

def papan_terbaik(judul, names, komb, n=5):
    h = sorted(((fit(names, f)[2], f) for f in komb), key=lambda t: t[0])[:n]
    print(f'\n[{judul}] {len(names)} titik — LOO-RMS terkecil (poin):')
    for loo, f in h:
        b, rms, _, mx = fit(names, f)
        print(f'  {"+".join(f):16s} LOO {loo:.2f} · maks {mx:.2f} · RMS {rms:.2f} · papan = {b[0]:.2f} + ' + ' + '.join(f'{c:.3f}·{x}' for c, x in zip(b[1:], f)))
    return h

papan_terbaik('SEMUA 12 termasuk 4 proksi tanpa tahap-dev (RUSAK — bukti proksi tak boleh ikut)', list(PAPAN), [[f] for f in FEAT] + GANDA, 3)
h8 = papan_terbaik('UTUH 8 (kedua era) = ALAT RESMI', UTUH, [[f] for f in FEAT] + GANDA, 6)
h5 = papan_terbaik('ERA OMNI 5 saja (lebih tajam, titik lebih sedikit)', OMNI, [[f] for f in FEAT], 3)

print('\n[TRANSFER] rumus dilatih HANYA di 7 era Qwen → galat meramal 5 era Omni (uji satu-alat lintas keluarga):')
for f in ['sub', 'penuh', 'nonid']:
    b = fit(QWEN, [f])[0]; err = [PAPAN[n] * 100 - ramal(b, [f], rows[n]) * 100 for n in OMNI]
    print(f'  {f:6s} galat {" ".join(f"{e:+.2f}" for e in err)} (v13 v14 v15 v16 v22) · RMS {np.sqrt(np.mean(np.square(err))):.2f}')

RUMUS = [('UTUH-8 sub-lain', UTUH, ['sub']), ('UTUH-8 nonid+sisipan', UTUH, ['nonid', 'sisipan']),
         ('UTUH-8 WER penuh', UTUH, ['penuh']), ('OMNI-5 sub-lain', OMNI, ['sub'])]
print('\n[RAMALAN] rumus yang sama utk v22 (papan nyata 0,2096) dan kandidat; "≈" = ramalan dijangkarkan ke papan v22 nyata (Δ rumus + 0,2096):')
print('  %-22s %-5s %-7s' % ('rumus', 'LOO', 'v22') + ''.join('%-24s' % k for k in kand))
for nm, names, feats in RUMUS:
    b, _, loo, _ = fit(names, feats); p22 = ramal(b, feats, rows['v22'])
    sel = ''.join('%-24s' % f'{ramal(b, feats, rows[k]):.4f} (≈{0.2096 + ramal(b, feats, rows[k]) - p22:.4f})' for k in kand)
    print('  %-22s %-5.2f %-7.4f' % (nm, loo, p22) + sel)
if not kand: print('  (tak ada kandidat: beri berkas keluaran 125/127 sebagai argumen)')
