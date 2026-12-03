#!/usr/bin/env python3
"""Prompt run-2 (deterministik, seed 20260905): kuota BERAT-JAWA (koreksi user + blog resmi: fokus jv).
Dua sumber: (a) generasi segar 64 prompt — id 5 / bumbu 10 / campur 22 / jvberat 17 / jvpendek 10;
(b) "JAWAKAN" — 77 teks id+bumbu run-1 yang sudah LOLOS AUDIT diterjemahkan ke ngoko (pola terjemahan
lebih kuat dari generasi bebas; run-1 membuktikan model gagal menahan jv-penuh 30-65 kata secara bebas)."""
import argparse, json, random, re

ap = argparse.ArgumentParser()
ap.add_argument('--dev', required=True)
ap.add_argument('--kandidat1', required=True, help='kandidat.jsonl run-1 (lolos audit user)')
ap.add_argument('--keluar', required=True)
a = ap.parse_args()
rng = random.Random(20260905)

JV = {'nek','soale','ora','wis','iso','karo','ngono','kuwi','iki','opo','piye','sing','ning','ndek','tak','nggo','yo','wes','koyo','iku','dhewe','sampeyan','awak','arep','mbok','luwih','durung','udu','sik','mung','isih','mengko','dadi','po'}
tok = lambda t: re.findall(r"[a-zé']+", t.lower())
def rasio_jv(t):
    ws = tok(t); return sum(1 for w in ws if w in JV) / max(len(ws), 1)

rows = [json.loads(l) for l in open(a.dev, encoding='utf-8')]
teks = [re.sub(r'</?[a-z_]+>', '', r['text'].split('<asr_text>', 1)[-1]).strip() for r in rows]
teks = [t for t in teks if 25 <= len(t.split()) <= 70]
kolam = {'id': [t for t in teks if rasio_jv(t) == 0],
         'bumbu': [t for t in teks if 0 < rasio_jv(t) < 0.05],
         'campur': [t for t in teks if 0.05 <= rasio_jv(t) < 0.20],
         'jvberat': sorted(teks, key=rasio_jv)[-12:],
         'jvpendek': sorted(teks, key=rasio_jv)[-12:]}

TOPIK = ['pasar tradisional dan tawar-menawar', 'sawah/tani dan musim tanam', 'hajatan/kondangan tetangga',
         'ronda malam di kampung', 'bal-balan (sepakbola) kampung', 'mudik lebaran', 'harga bahan pokok',
         'tetangga dan gosip kampung', 'guru favorit di sekolah', 'skripsi dan dosen', 'kerja pertama',
         'warung kopi dan nongkrong', 'masakan simbah', 'jajanan pasar', 'HP rusak/servis', 'hujan deras dan banjir',
         'motor mogok', 'kucing peliharaan', 'pengajian kampung', 'nikahan sepupu', 'panen dan harga gabah',
         'kemarau panjang', 'pasar malam/sekaten', 'bus antarkota', 'arisan ibu-ibu', 'adik kakak berantem',
         'alun-alun kota', 'senam pagi', 'tukang sayur keliling', 'teman SD', 'kerja bakti', 'layangan']
SUDUT = ['cerita pengalaman lucu', 'keluhan ringan', 'jawaban wawancara santai', 'menjelaskan ke teman',
         'membandingkan dulu vs sekarang', 'kejadian minggu lalu', 'rencana/keinginan', 'nostalgia masa kecil']
KELAS = (['id'] * 5) + (['bumbu'] * 10) + (['campur'] * 22) + (['jvberat'] * 17) + (['jvpendek'] * 10)

UMUM = ('Gaya MONOLOG cerita lisan orang pertama. WAJIB ciri wicara spontan: jeda "..." di tengah, kadang '
        'filler "e...", 1-2 pengulangan kata/koreksi diri. Filler yang boleh: ya, gitu, terus, nah, tuh, kayak, '
        'sih, kan (JANGAN "lho"/"tho"). Ortografi: "gak"/"nggak" (JANGAN "tidak"), angka SELALU dieja huruf, '
        'boleh klitik -e/-ne (sinyale, kamerane). Kosakata segar, jangan mengulang frasa antar-ujaran.')
KA = {'id': ('Panjang 30-65 kata. Bahasa: Indonesia santai SAJA (tanpa kata Jawa).', 4),
      'bumbu': ('Panjang 30-65 kata. Bahasa: Indonesia santai + 1-2 kata Jawa ngoko saja per ujaran.', 4),
      'campur': ('Panjang 30-65 kata. Bahasa: campur kode — matriks Indonesia dengan 4-8 kata Jawa ngoko alami.', 4),
      'jvberat': ('Panjang 30-60 kata. Bahasa: DOMINAN Jawa ngoko — mayoritas kata Jawa, kata Indonesia hanya '
                  'selipan istilah; contoh nada: "<one development-set sentence, removed from this release>".', 4),
      'jvpendek': ('Panjang 18-35 kata SAJA. Bahasa: Jawa ngoko PENUH sebagai matriks (selipan istilah '
                   'Indonesia/Inggris boleh), seperti wong Jawa ngobrol lepas.', 4)}
keluar = open(a.keluar, 'w', encoding='utf-8')
n = 0
for i, kelas in enumerate(KELAS):
    topik = TOPIK[i % len(TOPIK)]; sudut = rng.choice(SUDUT)
    contoh = rng.sample(kolam[kelas], min(2, len(kolam[kelas])))
    isi = (f'Kamu penutur asli Jawa yang fasih Indonesia. Tulis {KA[kelas][1]} ujaran BARU bertopik "{topik}" '
           f'dengan sudut: {sudut}. {KA[kelas][0]} {UMUM}\n\nContoh gaya (dari percakapan nyata, JANGAN ditiru '
           'isinya):\n' + '\n'.join(f'- {c}' for c in contoh)
           + f'\n\nKeluaran HANYA {KA[kelas][1]} ujaran bernomor 1-{KA[kelas][1]}, tanpa penjelasan.')
    keluar.write(json.dumps({'id': f'r2f{i:03d}', 'kelas': kelas, 'topik': topik, 'sudut': sudut,
                             'seed': 20260905 + i, 'prompt': isi}, ensure_ascii=False) + '\n'); n += 1
# --- jawakan: terjemahkan teks id+bumbu run-1 (lolos audit) ke ngoko ---
k1 = [json.loads(l) for l in open(a.kandidat1, encoding='utf-8')]
sumber = [x for x in k1 if x['kelas'] in ('id', 'bumbu')]
for j, x in enumerate(sumber):
    isi = ('Kamu penutur asli Jawa ngoko (Jawa Tengah/Timur). JAWAKAN ujaran berikut ke bahasa Jawa ngoko '
           'yang alami dan lisan — pertahankan gaya cerita santai, jeda "...", filler, dan pengulangan kata; '
           'istilah Indonesia/Inggris yang lazim boleh tetap; JANGAN menambah/mengurangi isi cerita.\n\n'
           f'Ujaran: "{x["teks"]}"\n\nKeluaran HANYA hasil jawakan dalam SATU paragraf, tanpa penjelasan, '
           'diawali "1. " persis.')
    keluar.write(json.dumps({'id': f'r2j{j:03d}', 'kelas': 'jawakan', 'topik': x['topik'], 'sudut': 'jawakan',
                             'sumber': x['id'], 'seed': 20261000 + j, 'prompt': isi}, ensure_ascii=False) + '\n'); n += 1
keluar.close()
print(f'prompts run-2: {n} (segar {len(KELAS)} + jawakan {len(sumber)})')
