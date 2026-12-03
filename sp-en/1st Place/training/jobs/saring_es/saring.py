#!/usr/bin/env python3
"""SARING SUARA ANAK dari satu dataset sintetis voice conversion (perintah user 24 Sep: "KELUARKAN ANAK2 DARI DATASET SINTESIS").
Buang klip yang suara tujuannya (kolom vc_ref) = penutur Bangor anak; klip lain TIDAK diubah (wav disalin byte-identik, baris manifest sama
kecuali jalur audio ditulis ulang ke folder dataset baru). Data Bangor sendiri tidak disentuh. Hanya statistik dicetak (tanpa teks).
RESUME/skip-done: wav tujuan yang sudah ada dilewati. DENYUT tiap 500 klip.
Pakai: saring.py <manifest_masuk> <dir_sumber> <dir_tujuan> <kolam_anak_dipisah_koma> [--kering]"""
import collections, json, os, shutil, sys

man, src, dst, anak = sys.argv[1:5]
KERING = '--kering' in sys.argv
ANAK = set(anak.split(','))
M = [json.loads(l) for l in open(man, encoding='utf-8') if l.strip()]
assert M and all('vc_ref' in r for r in M), 'ada baris tanpa vc_ref'
assert all(r['audio'].startswith(src.rstrip('/') + '/') for r in M), 'jalur audio di luar dir sumber'
buang = [r for r in M if r['vc_ref'] in ANAK]; simpan = [r for r in M if r['vc_ref'] not in ANAK]
per = collections.Counter(r['vc_ref'] for r in buang)
jam = lambda R: sum(r['duration'] for r in R) / 3600
print(f'klip {len(M)} · dibuang (suara anak) {len(buang)} ({100 * len(buang) / len(M):.1f} %) · per kolam {dict(sorted(per.items()))} · '
      f'simpan {len(simpan)} · jam {jam(simpan):.2f} dari {jam(M):.2f}', flush=True)
if KERING: sys.exit(0)
os.makedirs(f'{dst}/wav', exist_ok=True)
with open(f'{dst}/train_synaudio_qc.jsonl.tmp', 'w', encoding='utf-8') as f:
    for i, r in enumerate(simpan, 1):
        baru = r['audio'].replace(src.rstrip('/') + '/', dst.rstrip('/') + '/', 1)
        if not (os.path.exists(baru) and os.path.getsize(baru) == os.path.getsize(r['audio'])):
            shutil.copyfile(r['audio'], baru)
        f.write(json.dumps(dict(r, audio=baru), ensure_ascii=False) + '\n')
        if i % 500 == 0: print(f'DENYUT {i}/{len(simpan)}', flush=True)
os.replace(f'{dst}/train_synaudio_qc.jsonl.tmp', f'{dst}/train_synaudio_qc.jsonl')
sisa = [r for r in map(json.loads, open(f'{dst}/train_synaudio_qc.jsonl', encoding='utf-8')) if r['vc_ref'] in ANAK]
assert not sisa, 'masih ada klip suara anak'
print(f'SELESAI n={len(simpan)} · wav {len(os.listdir(dst + "/wav"))} · suara anak tersisa 0', flush=True)
