#!/usr/bin/env python3
"""rakit_v13.py (28 Sep) — zip baru = zip DASAR (v12, lolos uji image + papan 0,1010) disalin ENTRI DEMI ENTRI (STORED, data mentah) dgn perubahan EKSPLISIT:
  --ganti  <nama_di_zip>=<berkas_lokal>   ganti isi satu entri (mis. inferensi.py=inferensi_v13.py)
  --tambah <awalan_zip/>=<dir_lokal>       tambah seluruh isi dir lokal di bawah awalan (awalan TIDAK boleh sudah ada di zip dasar)
  --tambah1 <nama_di_zip>=<berkas_lokal>   tambah satu berkas (nama tak boleh ada)
  --buang  <awalan_zip>                    buang entri berawalan ini (mis. assets/ckpt_r2ft/model.safetensors bila diganti delta)
Gerbang: setiap entri dasar yang tidak diganti/dibuang tetap IDENTIK (CRC sama); entri ganti/tambah = byte berkas lokal; tanpa nama ganda; LICENSE tetap ada.
Pakai: rakit_v13.py <zip_dasar> <zip_keluar> [--ganti a=b ...] [--tambah a/=dir ...] [--tambah1 a=b ...] [--buang a ...]"""
import argparse, os, shutil, time, zipfile, zlib
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('dasar'); ap.add_argument('keluar')
for k in ('ganti', 'tambah', 'tambah1', 'buang'): ap.add_argument(f'--{k}', action='append', default=[])
a = ap.parse_args(); t = time.time()
GANTI = dict(x.split('=', 1) for x in a.ganti); TAMBAH = dict(x.split('=', 1) for x in a.tambah); TAMBAH1 = dict(x.split('=', 1) for x in a.tambah1)
zi = zipfile.ZipFile(a.dasar); lama = zi.infolist(); nama_lama = {i.filename for i in lama}
for n in GANTI: assert n in nama_lama, f'--ganti: {n} tak ada di zip dasar'
for w in TAMBAH: assert w.endswith('/') and not any(x.startswith(w) for x in nama_lama), f'--tambah: awalan {w} sudah ada/ salah'
for n in TAMBAH1: assert n not in nama_lama, f'--tambah1: {n} sudah ada'
for b in a.buang: assert any(x.startswith(b) for x in nama_lama), f'--buang: {b} tak cocok entri mana pun'
buang = lambda n: any(n.startswith(b) for b in a.buang)
tulis = {}
with zipfile.ZipFile(a.keluar, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as zo:
    for k, info in enumerate(lama):
        if buang(info.filename): continue
        if info.filename in GANTI:
            zo.write(GANTI[info.filename], info.filename); tulis[info.filename] = GANTI[info.filename]; continue
        baru = zipfile.ZipInfo(info.filename, info.date_time); baru.compress_type = zipfile.ZIP_STORED; baru.external_attr = info.external_attr
        with zi.open(info) as fi, zo.open(baru, 'w', force_zip64=True) as fo: shutil.copyfileobj(fi, fo, 64 << 20)
        if k % 20 == 19: print(f'DENYUT salin {k+1}/{len(lama)} ({time.time()-t:.0f}s)', flush=True)
    for w, d in TAMBAH.items():
        for p in sorted(Path(d).rglob('*')):
            if p.is_file(): n = w + str(p.relative_to(d)); zo.write(p, n); tulis[n] = str(p)
    for n, p in TAMBAH1.items(): zo.write(p, n); tulis[n] = p
zk = zipfile.ZipFile(a.keluar); nama = zk.namelist(); assert len(nama) == len(set(nama)), 'nama ganda'
crc = {i.filename: i.CRC for i in lama}
def crc_berkas(p):
    c = 0
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(64 << 20), b''): c = zlib.crc32(b, c)
    return c
for i in zk.infolist():
    if i.filename in tulis: assert i.CRC == crc_berkas(tulis[i.filename]), f'CRC entri baru {i.filename} ≠ berkas lokal'
    else: assert i.CRC == crc[i.filename], f'CRC berubah: {i.filename}'
harap = {n for n in nama_lama if not buang(n)} | set(tulis)
assert set(nama) == harap, f'entri beda harapan: lebih {sorted(set(nama) - harap)[:3]} kurang {sorted(harap - set(nama))[:3]}'
assert 'LICENSE' in nama, 'LICENSE hilang'
print(f'RAKIT-V13-OK entri {len(nama)} (dasar {len(lama)}; ganti {len(GANTI)} · tambah {len(tulis) - len(GANTI)} · buang {sum(buang(n) for n in nama_lama)})'
      f' · {os.path.getsize(a.keluar)/1e9:.3f} GB · {time.time()-t:.0f}s', flush=True)
