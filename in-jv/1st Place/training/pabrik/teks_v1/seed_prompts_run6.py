#!/usr/bin/env python3
"""Prompt run-6 (7 Sep 2026, RENCANA-V7 langkah 2 = produksi A): HANYA kelas id & bumbu (Indonesia percakapan + 1-2 kata Jawa), karena
resep U0-B (teks Indonesia kelas id/bumbu × persona 0-3, LoRA-jv, tempo 1,15) = satu-satunya sintetis yang lulus telinga + angka; TTS Jawa-berat
gagal 3× di telinga (S3/S4/S6). Turunan seed_prompts_run5.py: TOPIK/SUDUT/PERSONA/KOTA/UMUM sama persis (diimpor), KUOTA id 40% / bumbu 60%
(rasio dev: id 400 / bumbu 693 di kandidat_id_v6), seed0 20260908, prefix r6f. Deterministik.
Pakai: seed_prompts_run6.py --dev dev.jsonl --n 2800 --keluar prompts_run6.jsonl   (2.800 prompt × 5 ujaran ≈ 14.000 → saring ≈ 5.000 teks)"""
import argparse, json, random, re, sys, os, importlib.util
ap = argparse.ArgumentParser()
ap.add_argument('--dev', required=True); ap.add_argument('--n', type=int, default=2800)
ap.add_argument('--seed0', type=int, default=20260908); ap.add_argument('--keluar', required=True); ap.add_argument('--prefix', default='r6f')
a = ap.parse_args()
# impor konstanta run-5 tanpa menjalankan skripnya (skrip run-5 mengeksekusi saat impor) → baca sumber & eksekusi hanya bagian konstanta
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'seed_prompts_run5.py'), encoding='utf-8').read()
kon = src[src.index('TOPIK = ['):src.index('kelas_urut = []')]
JVsrc = src[src.index('JV = {'):src.index('tok = lambda')]
ns = {}; exec(JVsrc + '\n' + kon, ns)
TOPIK, SUDUT, PERSONA, KOTA, UMUM, KA, JV = ns['TOPIK'], ns['SUDUT'], ns['PERSONA'], ns['KOTA'], ns['UMUM'], ns['KA'], ns['JV']
tok = lambda t: re.findall(r"[a-zé']+", t.lower())
def rasio_jv(t):
    ws = tok(t); return sum(1 for w in ws if w in JV) / max(len(ws), 1)
rows = [json.loads(l) for l in open(a.dev, encoding='utf-8')]
teks = [re.sub(r'</?[a-z_]+>', '', r['text'].split('<asr_text>', 1)[-1]).strip() for r in rows]
teks = [t for t in teks if 25 <= len(t.split()) <= 70]
kolam = {'id': [t for t in teks if rasio_jv(t) == 0], 'bumbu': [t for t in teks if 0 < rasio_jv(t) < 0.05]}
KUOTA = [('id', 40), ('bumbu', 60)]
rng = random.Random(a.seed0)
kelas_urut = []
for k, q in KUOTA: kelas_urut += [k] * round(a.n * q / 100)
rng.shuffle(kelas_urut)
keluar = open(a.keluar, 'w', encoding='utf-8')
for i, kelas in enumerate(kelas_urut):
    topik = TOPIK[(i * 7 + rng.randrange(3)) % len(TOPIK)]; sudut = rng.choice(SUDUT)
    persona = rng.choice(PERSONA); kota = rng.choice(KOTA)
    contoh = rng.sample(kolam[kelas], min(2, len(kolam[kelas])))
    aturan, n_uj, anti = KA[kelas]
    isi = (f'Kamu penutur asli Jawa yang fasih Indonesia, berperan sebagai {persona} asal {kota}. Tulis {n_uj} ujaran BARU '
           f'bertopik "{topik}" dengan sudut: {sudut}. {aturan} {UMUM} {anti}\n\nContoh gaya (dari percakapan nyata, '
           'JANGAN ditiru isinya):\n' + '\n'.join(f'- {c}' for c in contoh)
           + f'\n\nKeluaran HANYA {n_uj} ujaran bernomor 1-{n_uj}, tanpa penjelasan.')
    keluar.write(json.dumps({'id': f'{a.prefix}{i:04d}', 'kelas': kelas, 'topik': topik, 'sudut': sudut, 'persona': persona,
                             'kota': kota, 'seed': a.seed0 + i, 'prompt': isi}, ensure_ascii=False) + '\n')
keluar.close()
from collections import Counter
print(f'prompts run-6: {len(kelas_urut)} {dict(Counter(kelas_urut))}; ujaran diminta {sum(KA[k][1] for k in kelas_urut)}; kolam id {len(kolam["id"])} bumbu {len(kolam["bumbu"])}')
