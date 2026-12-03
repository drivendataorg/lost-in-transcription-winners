#!/usr/bin/env python3
"""rakit_ganti.py (27 Sep, v12) — zip baru = zip dasar (v11, lolos uji image + smoke platform ukuran sama) disalin ENTRI DEMI ENTRI (STORED, data mentah)
KECUALI satu folder aset yang DIGANTI utuh oleh folder lokal (mis. assets/whisper_lv3/ ← Whisper-FT CT2). Kode (main.py, inferensi.py, …) TIDAK disentuh.
Gerbang: semua entri di luar folder ganti identik (CRC sama); folder ganti = persis isi folder lokal (byte sama); berkas wajib CT2 ada; tanpa nama ganda.
Pakai: rakit_ganti.py <zip_dasar> <awalan_folder_zip/> <dir_lokal> <zip_keluar>"""
import os, shutil, sys, time, zipfile
from pathlib import Path
DASAR, AWAL, LOKAL, KELUAR = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
assert AWAL.startswith('assets/') and AWAL.endswith('/'), 'awalan harus assets/<nama>/'
WAJIB = ('model.bin', 'config.json', 'vocabulary.json', 'tokenizer.json', 'preprocessor_config.json')
for f in WAJIB: assert (LOKAL / f).is_file() and (LOKAL / f).stat().st_size > 0, f'lokal tanpa {f}'
t = time.time(); zi = zipfile.ZipFile(DASAR); lama = zi.infolist()
lama_ganti = [i.filename for i in lama if i.filename.startswith(AWAL)]
assert lama_ganti, f'zip dasar tak punya {AWAL}'
print(f'zip dasar: {len(lama)} entri · {AWAL} lama {len(lama_ganti)} berkas: {sorted(os.path.basename(x) for x in lama_ganti)}', flush=True)
n_salin = 0
with zipfile.ZipFile(KELUAR, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as zo:
    for info in lama:
        if info.filename.startswith(AWAL): continue
        baru = zipfile.ZipInfo(info.filename, info.date_time); baru.compress_type = zipfile.ZIP_STORED; baru.external_attr = info.external_attr
        with zi.open(info) as fi, zo.open(baru, 'w', force_zip64=True) as fo: shutil.copyfileobj(fi, fo, 64 << 20)
        n_salin += 1
        if n_salin % 20 == 0: print(f'DENYUT salin {n_salin}/{len(lama)} ({time.time()-t:.0f}s)', flush=True)
    baru_f = sorted(p for p in LOKAL.rglob('*') if p.is_file())
    for p in baru_f: zo.write(p, AWAL + str(p.relative_to(LOKAL)))
zk = zipfile.ZipFile(KELUAR); nama = zk.namelist(); assert len(nama) == len(set(nama)), 'nama ganda di zip'
crc = {i.filename: i.CRC for i in lama}
for i in zk.infolist():
    if not i.filename.startswith(AWAL): assert i.CRC == crc[i.filename], f'CRC berubah: {i.filename}'
assert set(n for n in crc if not n.startswith(AWAL)) == set(n for n in nama if not n.startswith(AWAL)), 'entri di luar folder ganti hilang/bertambah'
for p in baru_f:
    z = zk.getinfo(AWAL + str(p.relative_to(LOKAL))); assert z.file_size == p.stat().st_size, f'ukuran beda {p.name}'
assert zk.read('main.py') == zi.read('main.py') and zk.read('inferensi.py') == zi.read('inferensi.py'), 'kode berubah'
print(f'RAKIT-GANTI-OK entri disalin {n_salin} · {AWAL} lama {len(lama_ganti)} → baru {len(baru_f)} · {os.path.getsize(KELUAR)/1e9:.2f} GB · {time.time()-t:.0f}s', flush=True)
