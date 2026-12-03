#!/usr/bin/env python3
"""uji_selisih.py (28 Sep) — ukur selisih16 pada checkpoint ASLI v12: assets/ckpt_r2ft (r3ft) sbg selisih thd assets/ckpt_r2 (r3). Kedua entri
diambil langsung dari zip v12 (entri STORED ⇒ irisan byte; release: from $LIT_STORE). Cetak: rasio, ukuran delta, waktu buat/rakit, sha256 cocok. HANYA statistik."""
import io, os, struct, subprocess, sys, time, zipfile
# Release: the zip is read from the local store ($LIT_STORE/<key>, same key as the original bucket object) instead of a presigned bucket URL.
for _v in ('LIT_STORE', 'LIT_DATA'):
    if not os.environ.get(_v): sys.exit(f'uji_selisih.py: set {_v} (see training/jobs/lit_env.sh)')
Z = os.path.join(os.environ['LIT_STORE'], 'lomba/es/v2/kemas_es/20260927T0430k12/submission_v12.zip'); N = 62247679040
if not os.path.isfile(Z): sys.exit(f'uji_selisih.py: not found: {Z}')
f = open(Z, 'rb'); z = zipfile.ZipFile(f); W = os.path.join(os.environ['LIT_DATA'], 's16'); os.makedirs(W, exist_ok=True)
for nama, keluar in (('assets/ckpt_r2/model.safetensors', 'A.safetensors'), ('assets/ckpt_r2ft/model.safetensors', 'B.safetensors')):
    i = z.getinfo(nama); assert i.compress_type == zipfile.ZIP_STORED
    f.seek(i.header_offset); h = f.read(30); nl, xl = struct.unpack('<HH', h[26:30]); a = i.header_offset + 30 + nl + xl
    tgt = os.path.join(W, keluar)
    if not (os.path.exists(tgt) and os.path.getsize(tgt) == i.file_size):
        t = time.time()
        with open(Z, 'rb') as src, open(tgt, 'wb') as dst:   # byte range [a, a + file_size) of the local zip (was curl -r on the presigned URL)
            src.seek(a); left = i.file_size
            while left:
                blk = src.read(min(left, 64 << 20)); assert blk, 'zip terpotong'; dst.write(blk); left -= len(blk)
        print(f'unduh {nama}: {i.file_size/1e9:.3f} GB dlm {time.time()-t:.0f} dtk', flush=True)
    assert os.path.getsize(tgt) == i.file_size
    zb = zipfile.ZipFile(f); import zlib
    c = 0
    with open(tgt, 'rb') as g:
        for blk in iter(lambda: g.read(64 << 20), b''): c = zlib.crc32(blk, c)
    assert c == i.CRC, f'CRC {nama} beda'; print(f'CRC {nama} cocok', flush=True)
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'selisih16.py')
subprocess.run([sys.executable, S, 'buat', f'{W}/A.safetensors', f'{W}/B.safetensors', f'{W}/D'], check=True)
subprocess.run([sys.executable, S, 'rakit', f'{W}/A.safetensors', f'{W}/D', f'{W}/B2.safetensors'], check=True)
subprocess.run([sys.executable, S, 'rakit', f'{W}/A.safetensors', f'{W}/D', f'{W}/B3.safetensors', '--pekerja', '4'], check=True)
print('VONIS uji selisih16 selesai', flush=True)
