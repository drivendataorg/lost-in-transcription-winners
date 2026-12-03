#!/usr/bin/env python3
"""lint_morfo7.py — LINT MORFOLOGI teks run-7 (27 Sep 2026; koreksi user penutur asli: "mlebu-in" = akar Jawa + imbuhan Indonesia SALAH; tanda hubung hanya utk ulangan & klitik).
Aturan (diukur di u0b 27 Sep: kelas galat 1 % ujaran):
  (1) TOLAK ujaran yg memuat akar Jawa (ada di leksikon jv dev, TIDAK ada di kamus Indonesia 50k) + imbuhan Indonesia me-/meng-/meny-/mem-/men-/di-/ber-/ter- dan/atau -kan/-nya/-in;
  (2) TOLAK tanda hubung selain: kata ulang (X-X, X-Xan, di-X-X), klitik Jawa -e/-ne/-ku/-mu pada kata Indonesia/Inggris/singkatan (HP-ne, SMS-an, SMS-e), dan angka/singkatan (KTP-nya dibiarkan).
  (3) TOLAK ujaran dgn porsi kata Jawa (leksikon jv) > 40 % (TTS Jawa-berat gagal telinga 3×) atau < 1 kata Jawa (bukan campur).
Pakai: lint_morfo7.py <kandidat.jsonl ...> --keluar lolos.jsonl [--laporan laporan.txt]   (ringan; field teks = 'teks' atau 'text')"""
import argparse, json, os, re, collections
ap = argparse.ArgumentParser(); ap.add_argument('kandidat', nargs='+'); ap.add_argument('--keluar', required=True); ap.add_argument('--laporan', default='')
ap.add_argument('--tag', default=os.path.join(os.environ.get('LIT_DATA', '$LIT_DATA'), 'lomba-transkripsi/v2/jobs/latih/tag_dev.tsv')); ap.add_argument('--kamus', default=os.path.join(os.environ.get('LIT_DATA', '$LIT_DATA'), 'lomba-transkripsi/v2/pabrik/teks_v1/id_50k.txt'))
a = ap.parse_args()
JV = set(); ID = set()
for l in open(a.tag, encoding='utf-8'):
    for x in l.rstrip('\n').split('\t', 1)[1].split():
        w, t = x.rsplit('/', 1); (JV if t == 'jv' else ID if t == 'id' else set()).add(w.lower())
KAMUS = {l.split()[0].lower() for l in open(a.kamus, encoding='utf-8') if l.strip()}
JVR = {w for w in JV if w not in ID and w not in KAMUS and len(w) >= 4}
PRE = ['meng', 'meny', 'mem', 'men', 'me', 'di', 'ber', 'ter']; SUF = ['kan', 'nya', 'in']
def akar_jawa_berimbuhan(w):
    w = w.replace('-', '')
    for p in PRE + ['']:
        if not w.startswith(p): continue
        r = w[len(p):]
        for s in SUF + ['']:
            if s and r.endswith(s):
                st = r[:-len(s)]
                if st in JVR and st not in KAMUS: return f'{p}+{st}+{s}'
            elif not s and p and r in JVR: return f'{p}+{r}'
    return None
KLITIK = re.compile(r"^[\w']+-(e|ne|ku|mu|an|nya)$", re.I)
def hubung_sah(w):
    b = w.split('-')
    if len(b) == 2 and (b[0].lower() == b[1].lower() or b[1].lower().startswith(b[0].lower()) and b[1].lower()[len(b[0]):] in ('an', 'nya')): return True   # lari-lari, lari-larian
    if len(b) == 3 and b[0].lower() == 'di' and b[1].lower() == b[2].lower(): return True   # di-kejar-kejar
    if len(b) == 2 and all(x.lower() in KAMUS for x in b): return True   # bolak-balik, warna-warni, berkali-kali: dua kata Indonesia sah
    if KLITIK.match(w) and (b[0].lower() in KAMUS or b[0].isupper() or b[0].lower() not in JVR): return True   # HP-ne, SMS-an, kamera-ne; akar Jawa + -nya ditolak (aturan 1)
    return False
tok = lambda t: re.findall(r"[A-Za-zéÉ'][\w'-]*", t)
N = collections.Counter(); lolos = []
for p in a.kandidat:
    for l in open(p, encoding='utf-8'):
        if not l.strip(): continue
        r = json.loads(l); t = r.get('teks') or r.get('text') or ''
        t = re.sub(r'\s+', ' ', t.replace('*', '').replace('_', ' ')).strip()   # Gemma menandai kata Jawa dgn *tebal*/_miring_ (tampak di sampel s0) → dibuang sebelum TTS/lint
        if 'teks' in r: r['teks'] = t
        else: r['text'] = t
        ws = tok(t); N['masuk'] += 1; alasan = None
        for w in ws:
            if '-' in w and not hubung_sah(w): alasan = f'hubung:{w}'; break
            h = akar_jawa_berimbuhan(w.strip("'").lower())
            if h: alasan = f'morfo:{w}({h})'; break
        if not alasan:
            wl = [re.sub(r'[^\w]', '', w).lower() for w in ws]; jv = sum(1 for w in wl if w in JV and w not in ID)
            if jv == 0: alasan = 'tanpa-jawa'
            elif jv / max(len(wl), 1) > 0.40: alasan = f'jawa-berat:{jv}/{len(wl)}'
        if alasan: N['tolak'] += 1; N['tolak:' + alasan.split(':')[0]] += 1
        else: lolos.append(r); N['lolos'] += 1
with open(a.keluar, 'w', encoding='utf-8') as f:
    for r in lolos: f.write(json.dumps(r, ensure_ascii=False) + '\n')
lap = f"LINT run-7: masuk {N['masuk']} · lolos {N['lolos']} · tolak {N['tolak']} " + ' '.join(f"{k.split(':')[1]}={v}" for k, v in N.items() if k.startswith('tolak:'))
print(lap)
if a.laporan: open(a.laporan, 'w', encoding='utf-8').write(lap + '\n')
