#!/usr/bin/env python3
"""selisih16.py (28 Sep, v13) — simpan safetensors B sebagai SELISIH terhadap safetensors A (model sekeluarga, mis. r3ft vs r3) dan RAKIT ULANG B BIT-IDENTIK.
Pola lib_selisih.py sesi jv (1-byte FP8, terbukti papan jv id-2768) diperluas ke dtype 2-byte (BF16/F16): d = (b − a) mod 65536 per elemen (uint16),
dipisah jadi bidang byte hi & lo (lebih mudah dikompres) lalu lzma preset 6; tensor identik = 'sama' (tanpa blob); lainnya 'mentah' (lzma byte B).
Header JSON B disimpan byte-identik. Gerbang rakit: sha256 berkas hasil = sha256 B asli (manifest). Hanya stdlib + numpy (ada di runtime juri).
Pakai: selisih16.py buat A.safetensors B.safetensors DIR_DELTA [--pekerja N] | selisih16.py rakit A.safetensors DIR_DELTA KELUAR.safetensors [--pekerja N]"""
import hashlib, json, lzma, os, struct, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
LEBAR = {'BF16': 2, 'F16': 2, 'F32': 4, 'I64': 8, 'F8_E4M3': 1, 'U8': 1, 'I8': 1, 'BOOL': 1}

def header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; raw = f.read(n)
    return 8 + n, json.loads(raw), struct.pack('<Q', n) + raw

def _baca(path, a, b):
    with open(path, 'rb') as f: f.seek(a); return f.read(b - a)

def _buat1(args):
    k, pa, a0, a1, pb, b0, b1, dt = args
    xb = _baca(pb, b0, b1)
    if pa is not None:
        xa = _baca(pa, a0, a1)
        if xa == xb: return k, 'sama', b''
        if dt in ('BF16', 'F16') and len(xa) == len(xb):
            d = (np.frombuffer(xb, '<u2').astype(np.int32) - np.frombuffer(xa, '<u2').astype(np.int32)) & 0xFFFF
            d = d.astype('<u2').view(np.uint8).reshape(-1, 2)
            return k, 'selisih16', lzma.compress(np.ascontiguousarray(d[:, 1]).tobytes() + np.ascontiguousarray(d[:, 0]).tobytes(), preset=6)
    return k, 'mentah', lzma.compress(xb, preset=6)

def buat(A, B, D, pekerja):
    os.makedirs(D, exist_ok=True); t = time.time()
    ba, ha, _ = header(A); bb, hb, rawb = header(B)
    tugas = []
    for k, v in hb.items():
        if k == '__metadata__': continue
        s0, s1 = v['data_offsets']; va = ha.get(k)
        same = va is not None and va['dtype'] == v['dtype'] and va['shape'] == v['shape']
        tugas.append((k, A if same else None, ba + va['data_offsets'][0] if same else 0, ba + va['data_offsets'][1] if same else 0, B, bb + s0, bb + s1, v['dtype']))
    tugas.sort(key=lambda x: hb[x[0]]['data_offsets'][0])
    man = {'hdr': 'header.bin', 'tensor': [], 'sha256': None, 'ukuran': os.path.getsize(B)}
    open(os.path.join(D, 'header.bin'), 'wb').write(rawb)
    blob_i, blob_n, fo = 0, 0, None; stat = {'sama': 0, 'selisih16': 0, 'mentah': 0}; mentah_b = 0
    with ProcessPoolExecutor(pekerja) as ex:
        for k, mode, data in ex.map(_buat1, tugas, chunksize=4):
            v = hb[k]; stat[mode] += 1; mentah_b += v['data_offsets'][1] - v['data_offsets'][0]
            if mode == 'sama': man['tensor'].append([k, mode, None, 0, 0]); continue
            if fo is None or blob_n + len(data) > (1 << 30):
                if fo: fo.close()
                fo = open(os.path.join(D, f'blob_{blob_i:02d}.bin'), 'wb'); cur = f'blob_{blob_i:02d}.bin'; blob_i += 1; blob_n = 0
            man['tensor'].append([k, mode, cur, blob_n, len(data)]); fo.write(data); blob_n += len(data)
    if fo: fo.close()
    h = hashlib.sha256()
    with open(B, 'rb') as f:
        for c in iter(lambda: f.read(64 << 20), b''): h.update(c)
    man['sha256'] = h.hexdigest(); json.dump(man, open(os.path.join(D, 'manifest.json'), 'w'))
    tot = sum(os.path.getsize(os.path.join(D, x)) for x in os.listdir(D))
    print(f'BUAT-OK tensor {stat} · B {os.path.getsize(B)/1e9:.3f} GB → delta {tot/1e9:.3f} GB (rasio {tot/os.path.getsize(B):.3f}) · {time.time()-t:.0f} dtk', flush=True)

def _rakit1(args):
    k, mode, blob, off, n, D, A, a0, a1, dt = args
    if mode == 'sama': return k, _baca(A, a0, a1)
    raw = lzma.decompress(_baca(os.path.join(D, blob), off, off + n))
    if mode == 'mentah': return k, raw
    m = len(raw) // 2; hi = np.frombuffer(raw[:m], np.uint8); lo = np.frombuffer(raw[m:], np.uint8)
    d = (hi.astype(np.int32) << 8) | lo; xa = np.frombuffer(_baca(A, a0, a1), '<u2').astype(np.int32)
    return k, ((xa + d) & 0xFFFF).astype('<u2').tobytes()

def rakit(A, D, KEL, pekerja):
    t = time.time(); man = json.load(open(os.path.join(D, 'manifest.json'))); rawb = open(os.path.join(D, man['hdr']), 'rb').read()
    ba, ha, _ = header(A); hb = json.loads(rawb[8:]); bb = len(rawb)
    tugas = []
    for k, mode, blob, off, n in man['tensor']:
        va = ha.get(k); a0 = ba + va['data_offsets'][0] if va else 0; a1 = ba + va['data_offsets'][1] if va else 0
        tugas.append((k, mode, blob, off, n, D, A, a0, a1, hb[k]['dtype']))
    h = hashlib.sha256()
    with open(KEL, 'wb') as fo:
        fo.write(rawb); h.update(rawb); pos = bb
        with ProcessPoolExecutor(pekerja) as ex:
            for k, data in ex.map(_rakit1, tugas, chunksize=2):
                s0, s1 = hb[k]['data_offsets']; assert pos == bb + s0 and len(data) == s1 - s0, f'urutan/ukuran salah {k}'
                fo.write(data); h.update(data); pos += len(data)
    ok = h.hexdigest() == man['sha256'] and os.path.getsize(KEL) == man['ukuran']
    print(f'RAKIT-{"OK" if ok else "GAGAL"} {os.path.getsize(KEL)/1e9:.3f} GB · sha256 {"cocok" if ok else "BEDA"} · {time.time()-t:.0f} dtk', flush=True)
    if not ok: raise SystemExit('rakit: sha256 beda')

if __name__ == '__main__':
    pk = int(sys.argv[sys.argv.index('--pekerja') + 1]) if '--pekerja' in sys.argv else max(1, (os.cpu_count() or 2) - 1)
    if sys.argv[1] == 'buat': buat(sys.argv[2], sys.argv[3], sys.argv[4], pk)
    elif sys.argv[1] == 'rakit': rakit(sys.argv[2], sys.argv[3], sys.argv[4], pk)
