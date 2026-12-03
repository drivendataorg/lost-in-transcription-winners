#!/usr/bin/env python3
"""Prompt run-5 TAHAP A (deterministik, seed0 20260907): naik dosis ≥10× setelah gerbang dosis #1 lolos (0,2206→0,2153).
Dibangun di atas run-2 (gaya UMUM + contoh dev per kelas terbukti) dengan tiga tambahan anti-"Jawa generik"
(kekhawatiran user 5 Sep): (1) persona + asal kota Jateng (Mataraman/pesisir; BUKAN Ngapak — vonis user) agar
sudut pandang & kosakata beragam; (2) topik 90 + sudut 12; (3) instruksi eksplisit: kata Jawa harus kata kerja/benda
spesifik topik, bukan hanya kata fungsi; tanpa pepatah/bahasa buku. Kelas id/bumbu/campur juga menjadi SUMBER
tahap B (jawakan, seed_prompts_run3.py --prefix r5j).
Pakai: seed_prompts_run5.py --dev dev.jsonl --n 1600 --keluar prompts_run5a.jsonl"""
import argparse, json, random, re

ap = argparse.ArgumentParser()
ap.add_argument('--dev', required=True)
ap.add_argument('--n', type=int, default=1600)
ap.add_argument('--seed0', type=int, default=20260907)
ap.add_argument('--keluar', required=True)
a = ap.parse_args()
rng = random.Random(a.seed0)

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
         'alun-alun kota', 'senam pagi', 'tukang sayur keliling', 'teman SD', 'kerja bakti', 'layangan',
         # tambahan run-5 (kekayaan kata kerja/benda sehari-hari)
         'memasak di dapur: bumbu, wajan, kompor gas habis', 'mencuci baju dan menjemur saat mendung', 'menyapu halaman dan bakar sampah daun',
         'beternak ayam/bebek di belakang rumah', 'memancing di kali/embung', 'memelihara burung perkutut/kenari',
         'menanam cabai dan tomat di pekarangan', 'jualan angkringan malam', 'bengkel motor dan ganti oli', 'tambal ban di pinggir jalan',
         'buruh pabrik garmen shift malam', 'tukang bangunan dan ngecor rumah', 'jadi kuli panggul di pasar',
         'ojek online di kota kecil', 'sopir truk antar provinsi', 'perawat puskesmas', 'posyandu dan imunisasi anak',
         'anak sakit demam malam-malam', 'periksa ke dokter/klinik dan antre BPJS', 'obat warung dan jamu gendong',
         'membangun rumah dan utang material', 'listrik padam semalaman', 'sumur kering dan air PAM', 'wifi lemot dan kuota habis',
         'main game HP sampai larut', 'nonton wayang/ketoprak', 'karawitan dan latihan gamelan', 'dangdut koplo di hajatan',
         'campursari dan lagu kenangan', 'ziarah kubur dan nyadran', 'puasa dan buka bersama', 'zakat fitrah dan takbiran',
         'tahlilan dan slametan', 'pindah rumah dan kontrakan', 'antre di kelurahan/KTP hilang', 'pajak motor dan STNK mati',
         'kecelakaan kecil di jalan', 'tilang polisi', 'les privat dan ujian anak', 'PPDB dan zonasi sekolah',
         'kuliah daring dan tugas kelompok', 'wisuda dan cari kerja', 'lamaran kerja ditolak', 'gaji telat dan THR',
         'utang piutang dan pinjol', 'jual beli motor bekas', 'beli tanah kavling', 'renovasi warung',
         'gerebek maling ayam', 'anjing tetangga menggonggong', 'tikus di dapur', 'ular masuk rumah saat hujan',
         'gunung merapi dan abu vulkanik', 'gempa kecil dan takut', 'angin kencang dan pohon tumbang',
         'wisata ke pantai selatan', 'naik gunung bareng teman', 'piknik keluarga ke kebun teh', 'kereta api dan tiket habis',
         'jodoh dan ditanya kapan nikah', 'cucu pertama lahir', 'orang tua sakit dan merawat', 'saudara pinjam uang',
         'reuni SMA', 'pacar LDR', 'putus cinta', 'gosip artis dan sinetron', 'sepak bola liga dan nobar',
         'badminton di lapangan RT', 'voli antar kampung', 'burung dara/kolongan', 'sabung jangkrik anak-anak']
SUDUT = ['cerita pengalaman lucu', 'keluhan ringan', 'jawaban wawancara santai', 'menjelaskan ke teman',
         'membandingkan dulu vs sekarang', 'kejadian minggu lalu', 'rencana/keinginan', 'nostalgia masa kecil',
         'menasihati adik/anak', 'cerita kesal tapi akhirnya ketawa', 'menceritakan ulang omongan orang lain', 'cerita bangga kecil-kecilan']
PERSONA = ['mahasiswa semester akhir', 'ibu rumah tangga dua anak', 'bapak petani', 'penjual angkringan', 'sopir truk',
           'guru SD', 'perawat puskesmas', 'mekanik bengkel motor', 'pedagang pasar', 'santri pondok', 'karyawan pabrik garmen',
           'tukang bangunan', 'anak SMA', 'pensiunan PNS', 'pengojek online', 'penjahit rumahan', 'peternak ayam', 'penjaga warung kelontong']
KOTA = ['Semarang', 'Solo', 'Klaten', 'Boyolali', 'Salatiga', 'Kudus', 'Pati', 'Demak', 'Grobogan', 'Sragen', 'Wonogiri',
        'Magelang', 'Temanggung', 'Kendal', 'Jepara', 'Rembang', 'Blora', 'Sukoharjo', 'Karanganyar', 'Ungaran']
KUOTA = [('id', 10), ('bumbu', 15), ('campur', 30), ('jvberat', 25), ('jvpendek', 20)]

UMUM = ('Gaya MONOLOG cerita lisan orang pertama. WAJIB ciri wicara spontan: jeda "..." di tengah, kadang '
        'filler "e...", 1-2 pengulangan kata/koreksi diri. Filler yang boleh: ya, gitu, terus, nah, tuh, kayak, '
        'sih, kan (JANGAN "tho"). Ortografi: "gak"/"nggak" (JANGAN "tidak"), angka SELALU dieja huruf, '
        'boleh klitik -e/-ne (sinyale, kamerane). Kosakata segar, jangan mengulang frasa antar-ujaran.')
ANTI_GENERIK = ('Kata Jawa yang dipakai harus SPESIFIK topik: kata KERJA dan kata BENDA sehari-hari (alat, kegiatan, '
                'makanan, tanaman, tempat, bagian tubuh), bukan hanya kata fungsi seperti ora/wis/iso/sing. '
                'Ragam Jawa ngoko Jawa Tengah (gaya Semarang/Solo/Jogja), BUKAN Ngapak/Banyumasan. '
                'Tanpa pepatah, tanpa bahasa buku, tanpa krama inggil — ini omongan lepas.')
KA = {'id': ('Panjang 30-65 kata. Bahasa: Indonesia santai SAJA (tanpa kata Jawa).', 5, ''),
      'bumbu': ('Panjang 30-65 kata. Bahasa: Indonesia santai + 1-2 kata Jawa ngoko saja per ujaran.', 5, ANTI_GENERIK),
      'campur': ('Panjang 30-65 kata. Bahasa: campur kode — matriks Indonesia dengan 4-8 kata Jawa ngoko alami; '
                 'pindah bahasa di batas klausa (kata bingkai satu bahasa per klausa: dulu↔mbiyen, kalau↔nek, yang↔sing).', 5, ANTI_GENERIK),
      'jvberat': ('Panjang 30-60 kata. Bahasa: DOMINAN Jawa ngoko — mayoritas kata Jawa, kata Indonesia hanya '
                  'selipan istilah; contoh nada: "<one development-set sentence, removed from this release>".', 5, ANTI_GENERIK),
      'jvpendek': ('Panjang 18-35 kata SAJA. Bahasa: Jawa ngoko PENUH sebagai matriks (selipan istilah '
                   'Indonesia/Inggris boleh), seperti wong Jawa ngobrol lepas.', 6, ANTI_GENERIK)}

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
    keluar.write(json.dumps({'id': f'r5f{i:04d}', 'kelas': kelas, 'topik': topik, 'sudut': sudut, 'persona': persona,
                             'kota': kota, 'seed': a.seed0 + i, 'prompt': isi}, ensure_ascii=False) + '\n')
keluar.close()
from collections import Counter
print(f'prompts run-5A: {len(kelas_urut)} {dict(Counter(kelas_urut))}; ujaran diminta {sum(KA[k][1] for k in kelas_urut)}')
