#!/usr/bin/env python3
"""uji_selisih.py (28 Sep) — ukur selisih16 pada checkpoint ASLI v12: assets/ckpt_r2ft (r3ft) sbg selisih thd assets/ckpt_r2 (r3). Kedua entri
diambil langsung dari zip v12 di B2 (entri STORED ⇒ irisan byte, curl Range). Cetak: rasio, ukuran delta, waktu buat/rakit, sha256 cocok. HANYA statistik."""
import io, os, struct, subprocess, sys, time, zipfile, urllib.request
Z = 's3://lomba-arsip-khafid-2026/lomba/es/v2/kemas_es/20260927T0430k12/submission_v12.zip'; N = 62247679040
REG = ['--profile', 'b2', '--region', 'us-east-005', '--endpoint-url', 'https://s3.us-east-005.backblazeb2.com']
U = subprocess.run(['aws', 's3', 'presign', Z, '--expires-in', '7200'] + REG, capture_output=True, text=True, check=True).stdout.strip()
class R(io.RawIOBase):
    def __init__(s): s.p = 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o if w == 0 else (s.p + o if w == 1 else N + o); return s.p
    def readinto(s, b):
        if s.p >= N: return 0
        e = min(N, s.p + len(b)) - 1; d = urllib.request.urlopen(urllib.request.Request(U, headers={'Range': f'bytes={s.p}-{e}'})).read()
        b[:len(d)] = d; s.p += len(d); return len(d)
f = io.BufferedReader(R(), 1 << 20); z = zipfile.ZipFile(f); W = '/data/s16'; os.makedirs(W, exist_ok=True)
for nama, keluar in (('assets/ckpt_r2/model.safetensors', 'A.safetensors'), ('assets/ckpt_r2ft/model.safetensors', 'B.safetensors')):
    i = z.getinfo(nama); assert i.compress_type == zipfile.ZIP_STORED
    f.seek(i.header_offset); h = f.read(30); nl, xl = struct.unpack('<HH', h[26:30]); a = i.header_offset + 30 + nl + xl
    tgt = os.path.join(W, keluar)
    if not (os.path.exists(tgt) and os.path.getsize(tgt) == i.file_size):
        t = time.time(); subprocess.run(['curl', '-s', '-f', '-r', f'{a}-{a + i.file_size - 1}', '-o', tgt, U], check=True)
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
