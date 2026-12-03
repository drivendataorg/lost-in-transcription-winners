#!/usr/bin/env python3
"""rakit_v9.py — zip v9 = zip v8c (TERBUKTI di papan, id-2375 0,1123) disalin ENTRI DEMI ENTRI (STORED, data mentah tanpa dekompresi ulang)
+ kode v9 (inferensi.py, lit_es.py, tahap_omni.py MENGGANTI/menambah) + assets/omni_fp8/* (Omni lengan B FP8). Aset v8c lain TIDAK disentuh.
Gerbang: main.py & semua aset v8c identik (CRC sama), kode v9 = berkas sumber, config Omni ada, tak ada nama ganda. Tanpa fallback.
Pakai: rakit_v9.py <zip_v8c> <dir_src_kode> <dir_omni_fp8> <zip_keluar>"""
import os, sys, time, zipfile, shutil
from pathlib import Path
DASAR, SRC, OMNI, KELUAR = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
GANTI = ('inferensi.py', 'lit_es.py', 'tahap_omni.py'); t = time.time()
# 24 Sep (ceklis klaim: zip v8c/v9 TANPA LICENSE MPL-2.0; keputusan user: masuk di v10): LICENSE di dir sumber ⇒ WAJIB ikut di akar zip
TAMBAH = ('LICENSE',) if (SRC / 'LICENSE').exists() else ()
# 25 Sep (v10k): DROP = daftar awalan entri zip dasar yang DIBUANG, dipisah koma (contoh awalan assets/ckpt_r1/ dan assets/base/) demi zip lebih kecil. Kosong berarti perilaku lama
DROP = tuple(x for x in os.environ.get('DROP', '').split(',') if x)
assert (OMNI / 'config.json').exists(), 'omni_fp8 tanpa config.json'
zi = zipfile.ZipFile(DASAR); lama = zi.infolist()
assert 'main.py' in zi.namelist() and not any(n.startswith('assets/omni_fp8/') for n in zi.namelist()), 'zip dasar bukan v8c murni'
n_salin = 0; n_cache = 0
with zipfile.ZipFile(KELUAR, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as zo:
    for info in lama:
        if info.filename in GANTI or info.filename in TAMBAH or (DROP and info.filename.startswith(DROP)): continue
        # 24 Sep (2015k9 GAGAL log-smoke-485-baris): folder '.cache/huggingface' = metadata snapshot_download (40 entri) yang tak pernah dibaca
        #   runtime, tetapi tiap entri dicetak 2–3× oleh entrypoint panitia (log dibatasi 500 baris, EKOR dibuang). Dibuang; gerbang: hanya berkas kecil.
        if '/.cache/' in info.filename:
            assert info.file_size < (1 << 20), f'entri .cache besar, tolak buang: {info.filename}'
            n_cache += 1; continue
        baru = zipfile.ZipInfo(info.filename, info.date_time); baru.compress_type = zipfile.ZIP_STORED; baru.external_attr = info.external_attr
        with zi.open(info) as fi, zo.open(baru, 'w', force_zip64=True) as fo: shutil.copyfileobj(fi, fo, 64 << 20)   # ZipInfo BARU: memakai ulang objek lama menimpa offset zip sumber (uji kering 24 Sep)
        n_salin += 1
    for f in GANTI + TAMBAH: zo.write(SRC / f, f)
    n_omni = 0
    for p in sorted(OMNI.rglob('*')):
        if p.is_file() and p.name != '.complete': zo.write(p, 'assets/omni_fp8/' + str(p.relative_to(OMNI))); n_omni += 1
zk = zipfile.ZipFile(KELUAR); nama = zk.namelist()
assert len(nama) == len(set(nama)), 'nama ganda di zip'
crc_lama = {i.filename: i.CRC for i in lama}
for i in zk.infolist():
    if i.filename in crc_lama and i.filename not in GANTI: assert i.CRC == crc_lama[i.filename], f'CRC berubah: {i.filename}'
assert not (DROP and any(n.startswith(DROP) for n in nama)), 'entri DROP masih ada di zip'
assert not any('/.cache/' in n for n in nama), 'masih ada .cache di zip'
for f in GANTI + TAMBAH: assert zk.read(f) == (SRC / f).read_bytes(), f'isi {f} beda dgn sumber'
assert 'assets/omni_fp8/config.json' in nama and zk.read('main.py') == zi.read('main.py')
print(f'RAKIT-V9-OK dibuang(DROP) {sum(1 for i in lama if DROP and i.filename.startswith(DROP))} · entri v8c disalin {n_salin} · .cache dibuang {n_cache} · kode v9 {len(GANTI)} · LICENSE {"ada" if TAMBAH else "TIDAK"} · berkas omni {n_omni} · {os.path.getsize(KELUAR)/2**30:.2f} GB · {time.time()-t:.0f} dtk', flush=True)
