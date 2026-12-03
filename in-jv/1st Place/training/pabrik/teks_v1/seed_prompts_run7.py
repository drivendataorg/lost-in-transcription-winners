#!/usr/bin/env python3
"""Prompt run-7 (27 Sep 2026, v23 LENGAN B; V23 §4B: matriks Indonesia + sisipan Jawa, porsi jv 10–35 %): turunan run-6 (TOPIK/SUDUT/PERSONA/KOTA/UMUM/ANTI_GENERIK
run-5 diimpor apa adanya). Dua kelas: 'campur' (4–8 kata Jawa/ujaran, aturan run-5) 60 % · 'bumbu2' (2–4 kata Jawa) 40 %; contoh gaya = ujaran dev dgn rasio jv 5–35 %.
BARU (koreksi user penutur asli 27 Sep): larangan MORFOLOGI CAMPUR — kata Jawa TIDAK boleh diberi imbuhan Indonesia (me-/di-/ber-/ter-/-kan/-in/-nya; contoh SALAH: mlebu-in,
di-mlebu-kan, sikilnya); tanda hubung HANYA utk kata ulang (lari-larian) dan klitik Jawa pada kata Indonesia/Inggris (HP-ne, SMS-an, sinyale). Deterministik (seed0 20260927).
Pakai: seed_prompts_run7.py --dev dev.jsonl --n 2000 --keluar prompts_run7.jsonl   (2.000 prompt × 5 ≈ 10.000 ujaran → saring + lint ≈ 5.000 teks)"""
import argparse, json, random, re, os
from collections import Counter
ap = argparse.ArgumentParser()
ap.add_argument('--dev', required=True); ap.add_argument('--n', type=int, default=2000)
ap.add_argument('--seed0', type=int, default=20260927); ap.add_argument('--keluar', required=True); ap.add_argument('--prefix', default='r7f')
a = ap.parse_args()
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'seed_prompts_run5.py'), encoding='utf-8').read()
kon = src[src.index('TOPIK = ['):src.index('kelas_urut = []')]; JVsrc = src[src.index('JV = {'):src.index('tok = lambda')]
ns = {}; exec(JVsrc + '\n' + kon, ns)
TOPIK, SUDUT, PERSONA, KOTA, UMUM, ANTI, KA5, JV = ns['TOPIK'], ns['SUDUT'], ns['PERSONA'], ns['KOTA'], ns['UMUM'], ns['ANTI_GENERIK'], ns['KA'], ns['JV']
MORFO = ('ATURAN TATA BAHASA (wajib): kata Jawa JANGAN diberi imbuhan Indonesia (me-, di-, ber-, ter-, -kan, -in, -nya) — SALAH: "mlebu-in", "di-mlebu-kan", '
         '"sikilnya"; BENAR: pakai bentuk Jawa utuh ("mlebu", "dilebokke", "sikile") atau ganti kata Indonesia. Tanda hubung HANYA untuk kata ulang (lari-larian) '
         'dan klitik Jawa pada kata Indonesia/Inggris (HP-ne, SMS-an, sinyale). Kata Jawa dipakai utuh apa adanya, tidak dibelah imbuhan.')
KA = {'campur': (KA5['campur'][0], 5, ANTI + ' ' + MORFO),
      'bumbu2': ('Panjang 30-65 kata. Bahasa: Indonesia santai + 2-4 kata Jawa ngoko alami per ujaran (kata kerja/benda sehari-hari, bukan hanya kata fungsi).', 5, ANTI + ' ' + MORFO)}
KUOTA = [('campur', 60), ('bumbu2', 40)]
tok = lambda t: re.findall(r"[a-zé']+", t.lower())
def rasio_jv(t):
    ws = tok(t); return sum(1 for w in ws if w in JV) / max(len(ws), 1)
rows = [json.loads(l) for l in open(a.dev, encoding='utf-8')]
teks = [re.sub(r'</?[a-z_]+>', '', r['text'].split('<asr_text>', 1)[-1]).strip() for r in rows]
teks = [t for t in teks if 25 <= len(t.split()) <= 70]
kolam = [t for t in teks if 0.05 <= rasio_jv(t) <= 0.35]; assert len(kolam) >= 30, len(kolam)
rng = random.Random(a.seed0); kelas_urut = []
for k, q in KUOTA: kelas_urut += [k] * round(a.n * q / 100)
rng.shuffle(kelas_urut)
with open(a.keluar, 'w', encoding='utf-8') as keluar:
    for i, kelas in enumerate(kelas_urut):
        topik = TOPIK[(i * 7 + rng.randrange(3)) % len(TOPIK)]; sudut = rng.choice(SUDUT); persona = rng.choice(PERSONA); kota = rng.choice(KOTA)
        contoh = rng.sample(kolam, 2); aturan, n_uj, anti = KA[kelas]
        isi = (f'Kamu penutur asli Jawa yang fasih Indonesia, berperan sebagai {persona} asal {kota}. Tulis {n_uj} ujaran BARU bertopik "{topik}" dengan sudut: {sudut}. '
               f'{aturan} {UMUM} {anti}\n\nContoh gaya (dari percakapan nyata, JANGAN ditiru isinya):\n' + '\n'.join(f'- {c}' for c in contoh)
               + f'\n\nKeluaran HANYA {n_uj} ujaran bernomor 1-{n_uj}, tanpa penjelasan.')
        keluar.write(json.dumps({'id': f'{a.prefix}{i:04d}', 'kelas': kelas, 'topik': topik, 'sudut': sudut, 'persona': persona, 'kota': kota, 'seed': a.seed0 + i, 'prompt': isi}, ensure_ascii=False) + '\n')
print(f'prompts run-7: {len(kelas_urut)} {dict(Counter(kelas_urut))}; ujaran diminta {5 * len(kelas_urut)}; kolam contoh dev jv 5–35 %: {len(kolam)}')
