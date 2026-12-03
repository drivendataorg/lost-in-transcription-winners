#!/usr/bin/env python3
"""Pembangkit prompt DETERMINISTIK pabrik teks v1 (SahabatAI) — turunan langsung docs/OTOPSI-DEVSET.md §7.
Reproduksi: python3 seed_prompts.py --dev dev_all.jsonl --keluar prompts.jsonl  (seed tetap 20260904).
Tiap prompt = kelas campuran + topik + sudut + register + 2 contoh dev SE-KELAS (few-shot, CC-BY-SA-4.0)."""
import argparse, json, random, re

ap = argparse.ArgumentParser()
ap.add_argument('--dev', required=True)
ap.add_argument('--keluar', required=True)
ap.add_argument('--n', type=int, default=64)
a = ap.parse_args()
rng = random.Random(20260904)

JV = {'nek','soale','ora','wis','iso','karo','ngono','kuwi','iki','opo','piye','sing','ning','ndek','tak','nggo','yo','wes','koyo','iku','dhewe','sampeyan','awak','arep','mbok','luwih','durung','ape','udu','sik','mung','isih','dinggo','mengko','angel','dadi','larang','po'}
tok = lambda t: re.findall(r"[a-zé']+", t.lower())
def rasio_jv(t):
    ws = tok(t)
    return sum(1 for w in ws if w in JV) / max(len(ws), 1)

rows = [json.loads(l) for l in open(a.dev, encoding='utf-8')]
teks = [re.sub(r'</?[a-z_]+>', '', r['text'].split('<asr_text>', 1)[-1]).strip() for r in rows]
teks = [t for t in teks if 25 <= len(t.split()) <= 70]
kolam = {'id': [t for t in teks if rasio_jv(t) == 0],
         'bumbu': [t for t in teks if 0 < rasio_jv(t) < 0.05],
         'campur': [t for t in teks if 0.05 <= rasio_jv(t) < 0.20],
         'jv': sorted(teks, key=rasio_jv)[-8:]}

TOPIK = ['pasar tradisional dan tawar-menawar', 'sawah/tani dan musim tanam', 'hajatan/kondangan tetangga',
         'ronda malam di kampung', 'bal-balan (sepakbola) kampung/tarkam', 'mudik lebaran dan macetnya',
         'harga bahan pokok naik', 'tetangga dan gosip kampung', 'sekolah/guru favorit', 'kuliah dan skripsi',
         'kerja pertama/magang', 'warung kopi dan nongkrong', 'masakan ibu/nenek', 'jajanan pasar',
         'HP rusak/servis', 'listrik mati/cuaca hujan deras', 'motor mogok/bengkel', 'kucing/hewan peliharaan',
         'pengajian/acara masjid', 'nikahan sepupu', 'panen dan harga gabah', 'banjir/kemarau panjang',
         'pasar malam/sekaten', 'angkot/bus antarkota', 'nabung dan arisan', 'adik/kakak berantem',
         'tugu/alun-alun kota', 'olahraga pagi/senam', 'tukang sayur keliling', 'kenangan SD/teman lama',
         'kerja bakti kampung', 'layangan/dolanan bocah']
SUDUT = ['cerita pengalaman lucu', 'keluhan/gerutu ringan', 'jawaban wawancara santai',
         'menjelaskan ke teman', 'membandingkan dulu vs sekarang', 'cerita kejadian minggu lalu',
         'rencana/keinginan', 'nostalgia masa kecil']
KELAS = (['id'] * 16) + (['bumbu'] * 22) + (['campur'] * 23) + (['jv'] * 3)

ATURAN_UMUM = ('Panjang 30-65 kata per ujaran, gaya MONOLOG cerita lisan orang pertama (bukan dialog). '
               'WAJIB ciri wicara spontan: jeda "..." di tengah, kadang filler "e...", 1-2 pengulangan kata '
               '(contoh: "sangat-sangat", koreksi diri). Filler yang boleh: ya, gitu, terus, nah, tuh, kayak, '
               'sih, kan (JANGAN pakai "lho"/"tho"). Ortografi: pakai "gak" atau "nggak" (JANGAN "tidak"), '
               'angka SELALU dieja huruf, boleh klitik -e/-ne nempel (contoh: sinyale, kamerane). '
               'Kosakata HARUS segar dan kaya — jangan mengulang frasa antar-ujaran.')
KELAS_ATURAN = {
    'id': 'Bahasa: Indonesia santai SAJA (tanpa kata Jawa).',
    'bumbu': 'Bahasa: Indonesia santai dengan 1-2 kata Jawa ngoko saja per ujaran (mis. nek/soale/banget).',
    'campur': 'Bahasa: campur kode — matriks Indonesia dengan 4-8 kata Jawa ngoko tersebar alami '
              '(nek, soale, ora, wis, iso, karo, ngono, kuwi, sing, opo, tak, nggo, yo, piye...).',
    'jv': 'Bahasa: Jawa ngoko PENUH sebagai matriks (boleh selipan kata Indonesia/Inggris teknis), '
          'seperti orang Jawa ngobrol lepas.',
}
keluar = open(a.keluar, 'w', encoding='utf-8')
for i in range(a.n):
    kelas = KELAS[i % len(KELAS)]
    topik = TOPIK[i % len(TOPIK)]
    sudut = rng.choice(SUDUT)
    contoh = rng.sample(kolam[kelas], min(2, len(kolam[kelas])))
    isi = (f'Kamu penutur asli Jawa yang fasih Indonesia. Tulis 4 ujaran BARU bertopik "{topik}" '
           f'dengan sudut: {sudut}. {KELAS_ATURAN[kelas]} {ATURAN_UMUM}\n\n'
           'Contoh gaya (dari percakapan nyata, JANGAN ditiru isinya):\n'
           + '\n'.join(f'- {c}' for c in contoh)
           + '\n\nKeluaran HANYA 4 ujaran bernomor 1-4, tanpa penjelasan.')
    keluar.write(json.dumps({'id': f'p{i:03d}', 'kelas': kelas, 'topik': topik, 'sudut': sudut,
                             'seed': 20260904 + i, 'prompt': isi}, ensure_ascii=False) + '\n')
keluar.close()
print(f'prompts: {a.n} · kolam id/bumbu/campur/jv = ' + '/'.join(str(len(kolam[k])) for k in ('id','bumbu','campur','jv')))
