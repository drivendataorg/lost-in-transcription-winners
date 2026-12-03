#!/usr/bin/env python3
"""tulis_ulang_v6.py — P6 (RENCANA-V6 §9): teks run-5 yang BELUM disuarakan (all + stage-A − pilih) ditulis-ulang DETERMINISTIK ke
proporsi varian dev (keputusan user 6 Sep: "proporsi varian ikut dev apa adanya"), + normalisasi ejaan murni (dh/th, 'selalu'),
+ profil filler "e..." ≈0,19/ujaran, + lint kontrak ortografi (K9), + pemilihan U0-A (kelas berat-Jawa) + 5 pasangan minimal S0.
Proporsi dev (hitungan 5 Sep 23:5x, dev 372): kui:kuwi 31:40 · wes:wis 15:18 · ono:ana 20:12 · iso:isa 18:1 · ki:iki 93:45 · loh:lho 28:11 ·
enggak:nggak:gak 34:107:135 · tahu:tau 22:19 · sampai:sampe 34:3 · pakai:pake 33:5 · kalau:kalo 104:8. TIDAK disentuh (a/o & ya/yo,
konteks-bergantung, PANDUAN-GAYA §3): apa/opo, ya/yo, ana→ono hanya utk token 'ana' (Jawa), 'ada' tak disentuh.
Pakai: tulis_ulang_v6.py --all kandidat_run5_all.jsonl --a kandidat_run5a.jsonl --pilih kandidat_run5_pilih.jsonl --keluar DIR"""
import argparse, json, random, re, collections, os
ap = argparse.ArgumentParser()
ap.add_argument('--all', required=True); ap.add_argument('--a', required=True); ap.add_argument('--pilih', required=True); ap.add_argument('--keluar', required=True)
ap.add_argument('--seed', type=int, default=20260906); ap.add_argument('--u0', type=int, default=500)
a = ap.parse_args(); os.makedirs(a.keluar, exist_ok=True)
baca = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
pilih_id = {r['id'] for r in baca(a.pilih)}
rows = [r for r in baca(a.all) + baca(a.a) if r['id'] not in pilih_id]
# --- aturan ---
# PASANGAN: tiap token salah satu bentuk DISAMPEL ULANG ke sebaran dev (bukan hanya bentuk mayoritas yang diubah) → campuran akhir ≈ dev
# apa pun campuran sumbernya. (Revisi pertama hanya mengubah satu arah → ono/ki/tahu melompat ke 0,77–0,89, melewati dev.)
PASANGAN = {('kui', 'kuwi'): 31 / 71, ('wes', 'wis'): 15 / 33, ('ono', 'ana'): 20 / 32, ('iso', 'isa'): 18 / 19, ('ki', 'iki'): 93 / 138,
            ('loh', 'lho'): 28 / 39, ('sampai', 'sampe'): 34 / 37, ('pakai', 'pake'): 33 / 38, ('kalau', 'kalo'): 104 / 112}
# tahu/tau SENGAJA tidak disentuh: 'tau' dlm klausa Jawa = "pernah" (homograf, PANDUAN-GAYA/OTOPSI-DEVSET §8), bukan ejaan 'tahu'.
PROB = {}
for (x, y), p in PASANGAN.items(): PROB[x] = (x, y, p); PROB[y] = (x, y, p)
NEG = [('enggak', 34 / 276), ('nggak', 107 / 276), ('gak', 135 / 276)]   # tiap token gak/nggak/enggak disampel ulang ke sebaran dev
SELALU = {'dhewe': 'dewe', 'mesthi': 'mesti', 'nduwe': 'duwe', 'pengin': 'pengen', 'sampek': 'sampai', 'taun': 'tahun', 'karna': 'karena',
          'padha': 'pada', 'pakek': 'pakai', 'gedhe': 'gede', 'setaun': 'setahun', 'dhuwit': 'duwit', 'kadhang': 'kadang', 'ndhuwur': 'nduwur',
          'wedhus': 'wedus', 'dhisik': 'disik', 'kandha': 'kanda', 'mangkat': 'mangkat', 'thok': 'tok', 'kathah': 'katah', 'bathi': 'bati'}
KATA = re.compile(r"[A-Za-zÀ-ÿ']+(?:-[A-Za-zÀ-ÿ']+)*")
def kapital(src, dst): return dst[:1].upper() + dst[1:] if src[:1].isupper() else dst
def tulis_ulang(t, rng, hit):
    def ganti(m):
        w = m.group(0); lw = w.lower()
        if lw in SELALU: hit[f'{lw}→{SELALU[lw]}'] += 1; return kapital(w, SELALU[lw])
        if lw in ('gak', 'nggak', 'enggak'):
            x = rng.random(); acc = 0
            for b, p in NEG:
                acc += p
                if x < acc:
                    if b != lw: hit[f'{lw}→{b}'] += 1
                    return kapital(w, b)
            return w
        if lw in PROB:
            x, y, p = PROB[lw]; b = x if rng.random() < p else y
            if b != lw: hit[f'{lw}→{b}'] += 1
            return kapital(w, b)
        return w
    t = t.replace('…', '...')
    return KATA.sub(ganti, t)
def sisip_filler(t, rng):
    # "e..." disisipkan setelah koma pertama yang diikuti spasi (jeda pikir), seperti profil dev
    i = t.find(', ')
    return t[:i + 2] + 'e... ' + t[i + 2:] if i > 0 else 'E... ' + t[0].lower() + t[1:]
hit = collections.Counter(); out = []
E = re.compile(r'\b[Ee]\.\.\.,?\s*')
ada_e = [r['id'] for r in rows if E.search(r['teks'].replace('…', '...'))]
n_filler_awal = len(ada_e); target = round(0.19 * len(rows))
# run-5 memuat "e..." di 67% teks (dev: 19%) → K5 (model menyisipkan "e..." 79×): BUANG filler dari sebagian teks hingga ≈19%;
# bila kurang, sisipkan. Pilihan deterministik (seed).
rng0 = random.Random(a.seed); rng0.shuffle(ada_e)
pertahankan = set(ada_e[:min(target, len(ada_e))]); buang = set(ada_e[min(target, len(ada_e)):])
tanpa_e = [r['id'] for r in rows if r['id'] not in set(ada_e)]; rng0.shuffle(tanpa_e)
pakai_filler = set(tanpa_e[:max(0, target - len(pertahankan))])
for r in rows:
    rng = random.Random(f"{a.seed}:{r['id']}")
    t = tulis_ulang(r['teks'], rng, hit)
    if r['id'] in buang: t = re.sub(r'\s{2,}', ' ', E.sub('', t)).strip(); hit['-e...'] += 1
    if r['id'] in pakai_filler: t = sisip_filler(t, rng); hit['+e...'] += 1
    o = dict(r); o['teks_v5'] = r['teks']; o['teks'] = t; out.append(o)
# --- lint kontrak ---
def hitung(rows, kunci='teks'):
    c = collections.Counter()
    for r in rows:
        for w in KATA.findall(r[kunci]): c[w.lower()] += 1
    return c
c0, c1 = hitung(out, 'teks_v5'), hitung(out, 'teks')
PASANG = [('kui', 'kuwi', 31, 40), ('wes', 'wis', 15, 18), ('ono', 'ana', 20, 12), ('iso', 'isa', 18, 1), ('ki', 'iki', 93, 45), ('loh', 'lho', 28, 11),
          ('tahu', 'tau', 22, 19), ('sampai', 'sampe', 34, 3), ('pakai', 'pake', 33, 5), ('kalau', 'kalo', 104, 8)]
lint = {'n_teks': len(out), 'filler_e...': {'sebelum': n_filler_awal, 'sesudah': sum(1 for r in out if E.search(r['teks'])), 'target': target},
        'digit': sum(1 for r in out if re.search(r'\d', r['teks'])), 'sisa_dh_th': sum(c1[w] for w in c1 if re.search(r'(dh|th)', w) and w in SELALU),
        'pasangan': {}, 'negasi': {}}
for x, y, dx, dy in PASANG:
    lint['pasangan'][f'{x}:{y}'] = {'dev': f'{dx}:{dy} ({dx/(dx+dy):.2f})', 'sebelum': f'{c0[x]}:{c0[y]} ({c0[x]/max(1,c0[x]+c0[y]):.2f})', 'sesudah': f'{c1[x]}:{c1[y]} ({c1[x]/max(1,c1[x]+c1[y]):.2f})'}
for b, _ in NEG: lint['negasi'][b] = {'dev': {'enggak': 34, 'nggak': 107, 'gak': 135}[b], 'sebelum': c0[b], 'sesudah': c1[b]}
lint['kelas'] = dict(collections.Counter(r['kelas'] for r in out)); lint['ganti_terbanyak'] = hit.most_common(14)
# --- U0-A: kelas berat-Jawa (jvberat/campur, rasio_jv tertinggi) ---
berat = sorted([r for r in out if r['kelas'] in ('jvberat', 'campur', 'jvpendek') and r.get('rasio_jv', 0) >= 0.15], key=lambda r: -r['rasio_jv'])
rngu = random.Random(a.seed + 1); pool = berat[:a.u0 * 2]; rngu.shuffle(pool); u0 = sorted(pool[:a.u0], key=lambda r: r['id'])
lint['u0a'] = {'n': len(u0), 'kelas': dict(collections.Counter(r['kelas'] for r in u0)), 'rasio_jv_rerata': round(sum(r['rasio_jv'] for r in u0) / max(1, len(u0)), 3), 'kolam_berat': len(berat)}
# --- S0: 5 pasangan minimal (kalimat pendek dgn kata sasaran; varian A vs B) ---
S0 = [('kuwi', 'kui'), ('nggak', 'enggak'), ('wis', 'wes'), ('sampai', 'sampe'), ('lho', 'loh')]
s0 = []
for x, y in S0:
    kal = None
    for r in out:
        for s in re.split(r'(?<=[.!?])\s+', r['teks']):
            if re.search(rf'\b{x}\b', s, flags=re.I) and 6 <= len(s.split()) <= 16: kal = s; break
        if kal: break
    if not kal: kal = f'Nah {x}, kan, aku ya gak paham, e... jare kancaku ya ngono.'
    s0.append({'id': f's0_{x}_A', 'teks': kal}); s0.append({'id': f's0_{x}_B', 'teks': re.sub(rf'\b{x}\b', y, kal, flags=re.I)})
with open(f'{a.keluar}/kandidat_v6.jsonl', 'w', encoding='utf-8') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
with open(f'{a.keluar}/u0a_teks.jsonl', 'w', encoding='utf-8') as f:
    for r in u0: f.write(json.dumps({'id': r['id'], 'kelas': r['kelas'], 'rasio_jv': r['rasio_jv'], 'teks': r['teks']}, ensure_ascii=False) + '\n')
with open(f'{a.keluar}/s0_pasangan.jsonl', 'w', encoding='utf-8') as f:
    for r in s0: f.write(json.dumps(r, ensure_ascii=False) + '\n')
json.dump(lint, open(f'{a.keluar}/lint_v6.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(lint, ensure_ascii=False, indent=1))
