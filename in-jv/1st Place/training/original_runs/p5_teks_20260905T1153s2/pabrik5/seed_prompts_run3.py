#!/usr/bin/env python3
"""Run-3 = JAWAKAN-v2 (deterministik, seed 20260906). Sasaran: kata KERJA & BENDA Jawa baru (mandat user).
Perbaikan vs run-2 (17/77 lolos, drift setengah-terjemah): (a) SATU contoh-kerja penuh id→jv di prompt;
(b) kamus pancingan verba/nomina; (c) sumber = SEMUA kandidat non-jv lolos run-1+run-2 (id/bumbu/campur)."""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument('--kandidat', nargs='+', required=True)
ap.add_argument('--keluar', required=True)
ap.add_argument('--prefix', default='r3j', help='run-5 tahap B: r5j (agar id tak bertabrakan dgn run-3)')
ap.add_argument('--seed0', type=int, default=20260906)
a = ap.parse_args()

CONTOH_SRC = ('Dulu kalau mau beli pulsa harus jalan ke warung dulu, sekarang tinggal buka HP... '
              'e... semuanya bisa dari rumah, jadi gak perlu keluar lagi.')
CONTOH_JV = ('Mbiyen nek arep tuku pulsa kudu mlaku nang warung dhisik, saiki kari mbukak HP... '
             'e... kabeh iso saka omah, dadine ora perlu metu meneh.')
KAMUS = ('lihat→ndelok, dengar→krungu, bisa→iso, sudah→wis, akan/mau→arep, tidak→ora, sangat→tenan/banget, '
         'rumah→omah, uang→dhuwit, beli→tuku, jual→adol, kerja→nyambut gawe, ingat→kelingan, ingin→kepéngin, '
         'tahu→ngerti, bilang/ngomong→ngomong/matur, pergi→lunga, pulang→mulih, makan→mangan, minum→ngombe, '
         'anak→bocah, orang→wong, besar→gedhé, kecil→cilik, banyak→akèh, dulu→mbiyen, sekarang→saiki, '
         'kalau→nek, karena→soale, dengan→karo, cari→golek, bawa→nggawa, pakai→nganggo, dapat→éntuk')

sumber = []
for path in a.kandidat:
    for l in open(path, encoding='utf-8'):
        x = json.loads(l)
        if x['kelas'] in ('id', 'bumbu', 'campur'):
            sumber.append(x)
keluar = open(a.keluar, 'w', encoding='utf-8')
for j, x in enumerate(sumber):
    isi = ('Kamu penutur asli Jawa ngoko (Jawa Tengah/Timur). JAWAKAN ujaran berikut ke bahasa Jawa ngoko '
           'lisan yang alami. WAJIB: ganti kata kerja dan kata benda Indonesia dengan padanan Jawa ngoko-nya '
           f'(contoh padanan: {KAMUS}); pertahankan gaya cerita santai, jeda "...", filler, pengulangan kata; '
           'istilah teknis/Inggris boleh tetap; JANGAN menambah/mengurangi isi cerita.\n\n'
           f'Contoh cara menjawakan:\nAsli: "{CONTOH_SRC}"\nJawakan: "{CONTOH_JV}"\n\n'
           f'Sekarang jawakan ini:\nAsli: "{x["teks"]}"\n\nKeluaran HANYA hasil jawakan satu paragraf, '
           'diawali "1. " persis, tanpa penjelasan.')
    keluar.write(json.dumps({'id': f'{a.prefix}{j:04d}' if a.prefix != 'r3j' else f'r3j{j:03d}', 'kelas': 'jawakan', 'topik': x.get('topik'), 'sudut': 'jawakan-v2',
                             'sumber': x['id'], 'seed': a.seed0 + j, 'prompt': isi}, ensure_ascii=False) + '\n')
keluar.close()
print(f'prompts run-3 (jawakan-v2): {len(sumber)}')
