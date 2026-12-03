"""lib_selisih.py — simpan model safetensors B sebagai SELISIH BYTE terhadap model rujukan A, lalu rakit ulang B BIT-IDENTIK (25 Sep 2026, opsi B user).
Sebab: zip kolam 2 model FP8 = 75,4 GB (71,6 GB pernah ditolak platform 3×); kedua model berbagi bentuk tensor (base Qwen3-Omni sama), delta LoRA kecil
dibanding langkah FP8 → sebagian besar byte identik → selisih (b − a) mod 256 sebagian besar nol → terkompres zlib jauh lebih kecil.
Tanpa dependensi di luar stdlib + numpy (ada di runtime juri). Format delta (dir):
  manifest.json  {"berkas": {nama_shard: {"hdr": nama_berkas_header, "ukuran": n_byte, "tensor": [[nama, awal, akhir, mode, blob, off, len, ref_berkas, ref_awal]...]}},
                  "salin": [berkas kecil yg disalin apa adanya], "sha256": {nama_shard: hex}}
  <shard>.hdr    8 byte panjang + header JSON ASLI shard B (byte-identik)
  blob_NN.bin    potongan zlib (mode 'selisih' = (b−a) mod 256 dari tensor ber-dtype 1 byte; 'mentah' = byte B apa adanya)
Mode 'sama' = byte tensor B identik dgn tensor bernama sama di A → disalin dari A (tanpa blob)."""
import hashlib, json, lzma, os, struct, zlib
KODEK = {"zlib": (lambda d: zlib.compress(d, 6), zlib.decompress), "lzma": (lambda d: lzma.compress(d, preset=6), lzma.decompress)}   # 25 Sep: lzma6 rasio 0,362 vs zlib6 0,416 (uji 20260925T21kp)

def baca_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; raw = f.read(n)
    return 8 + n, json.loads(raw), struct.pack('<Q', n) + raw

def peta_tensor(model_dir):
    """{nama: (berkas, awal_absolut, akhir_absolut, dtype, shape)} untuk semua shard *.safetensors di dir."""
    peta = {}
    for fn in sorted(os.listdir(model_dir)):
        if not fn.endswith('.safetensors'): continue
        base, hdr, _ = baca_header(os.path.join(model_dir, fn))
        for k, v in hdr.items():
            if k == '__metadata__': continue
            a, b = v['data_offsets']; peta[k] = (fn, base + a, base + b, v['dtype'], v['shape'])
    return peta

def _baca(path, a, b):
    with open(path, 'rb') as f: f.seek(a); return f.read(b - a)

def _kompres_satu(args):
    """pekerja: hitung selisih/mentah satu tensor lalu kompres (dijalankan paralel; tiap pekerja membaca irisannya sendiri)."""
    import numpy as np
    k, pb, a, b, dt, pa, aa, kodek = args
    xb = _baca(pb, a, b)
    if pa is not None:
        xa = _baca(pa, aa, aa + (b - a))
        if xa == xb: return (k, 'sama', b'', hashlib.sha256(xb).hexdigest() if False else None, b - a)
        if dt in ('F8_E4M3', 'F8_E5M2', 'U8', 'I8', 'BOOL'):
            d = (np.frombuffer(xb, np.uint8) - np.frombuffer(xa, np.uint8)).astype(np.uint8).tobytes(); mode = 'selisih'
        else: d = xb; mode = 'mentah'
    else: d = xb; mode = 'mentah'
    return (k, mode, KODEK[kodek][0](d), None, b - a)

def buat_selisih(dir_a, dir_b, dir_out, log=print, ambang_blob=1 << 30, kodek='lzma', nproc=None):
    """Tulis delta B relatif A ke dir_out (kompresi paralel per tensor). Kembalikan ringkasan (byte per mode)."""
    import multiprocessing as mp
    os.makedirs(dir_out, exist_ok=True); PA = peta_tensor(dir_a); nproc = nproc or max(1, (os.cpu_count() or 2) - 1)
    man = {'berkas': {}, 'salin': [], 'sha256': {}, 'kodek': kodek}; stat = {'sama': 0, 'selisih': 0, 'mentah': 0, 'blob': 0}
    bi, bf, boff = 0, None, 0
    def blob_baru():
        nonlocal bi, bf, boff
        if bf: bf.close()
        bi += 1; bf = open(os.path.join(dir_out, f'blob_{bi:02d}.bin'), 'wb'); boff = 0
    blob_baru()
    for fn in sorted(os.listdir(dir_b)):
        p = os.path.join(dir_b, fn)
        if not fn.endswith('.safetensors'):
            if os.path.isfile(p):
                import shutil; shutil.copy2(p, os.path.join(dir_out, 'salin__' + fn)); man['salin'].append(fn)
            continue
        base, hdr, raw = baca_header(p)
        with open(os.path.join(dir_out, fn + '.hdr'), 'wb') as f: f.write(raw)
        daftar = sorted(((k, v) for k, v in hdr.items() if k != '__metadata__'), key=lambda kv: kv[1]['data_offsets'][0])
        tugas = []; pos = base
        for k, v in daftar:
            a, b = v['data_offsets']; a += base; b += base
            assert a == pos, f'celah data di {fn}:{k}'; pos = b
            ra = PA.get(k); cocok = ra and ra[3] == v['dtype'] and ra[4] == v['shape']
            tugas.append((k, p, a, b, v['dtype'], os.path.join(dir_a, ra[0]) if cocok else None, ra[1] if cocok else 0, kodek))
        assert pos == os.path.getsize(p), f'ekor tak terduga {fn}'
        h = hashlib.sha256(); h.update(raw); ent = []
        with mp.get_context('fork').Pool(nproc) as pool:
            for (k, mode, z, _, n), (k2, pb, a, b, dt, pa, aa, _) in zip(pool.imap(_kompres_satu, tugas, chunksize=4), tugas):
                assert k == k2
                h.update(_baca(pb, a, b))   # sha shard B asli (bukti bit-identik saat rakit)
                if mode == 'sama': ent.append([k, a, b, 'sama', None, 0, 0, os.path.basename(pa), aa]); stat['sama'] += n; continue
                if boff + len(z) > ambang_blob and boff > 0: blob_baru()
                bf.write(z); ent.append([k, a, b, mode, f'blob_{bi:02d}.bin', boff, len(z), os.path.basename(pa) if (pa and mode == 'selisih') else None, aa if (pa and mode == 'selisih') else 0])
                boff += len(z); stat[mode] += n; stat['blob'] += len(z)
        man['berkas'][fn] = {'hdr': fn + '.hdr', 'ukuran': os.path.getsize(p), 'tensor': ent}; man['sha256'][fn] = h.hexdigest()
        log(f'selisih {fn}: {len(ent)} tensor · blob kumulatif {stat["blob"]/1e9:.2f} GB ({kodek})')
    bf.close(); json.dump(man, open(os.path.join(dir_out, 'manifest.json'), 'w'))
    return stat

def _rakit_satu(args):
    import numpy as np
    dir_delta, dir_a, dir_out, fn, info, kodek = args
    dekompres = KODEK[kodek][1]
    out = os.path.join(dir_out, fn); tmp = out + '.tmp'
    with open(tmp, 'wb') as fo:
        fo.write(open(os.path.join(dir_delta, info['hdr']), 'rb').read())
        for k, a, b, mode, blob, off, ln, rf, ra in info['tensor']:
            if mode == 'sama': x = _baca(os.path.join(dir_a, rf), ra, ra + (b - a))
            else:
                z = _baca(os.path.join(dir_delta, blob), off, off + ln); x = dekompres(z)
                if mode == 'selisih':
                    xa = _baca(os.path.join(dir_a, rf), ra, ra + (b - a))
                    x = (np.frombuffer(x, np.uint8) + np.frombuffer(xa, np.uint8)).astype(np.uint8).tobytes()
            assert len(x) == b - a, f'ukuran tensor {k} salah'
            assert fo.tell() == a, f'posisi {k} salah'
            fo.write(x)
    assert os.path.getsize(tmp) == info['ukuran'], f'ukuran {fn} salah'
    os.replace(tmp, out); return fn

def rakit(dir_delta, dir_a, dir_out, nproc=8, cek_sha=False, log=print):
    """Bangun ulang model B di dir_out dari A + delta. cek_sha=True → sha256 tiap shard dicocokkan manifest (bukti bit-identik)."""
    import shutil
    man = json.load(open(os.path.join(dir_delta, 'manifest.json'))); os.makedirs(dir_out, exist_ok=True)
    for fn in man['salin']: shutil.copy2(os.path.join(dir_delta, 'salin__' + fn), os.path.join(dir_out, fn))
    kodek = man.get('kodek', 'zlib')   # manifest lama (tanpa kodek) = zlib
    tugas = [(dir_delta, dir_a, dir_out, fn, info, kodek) for fn, info in man['berkas'].items()]
    if nproc > 1 and len(tugas) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(nproc, len(tugas))) as pool: list(pool.map(_rakit_satu, tugas))
    else: [_rakit_satu(t) for t in tugas]
    if cek_sha:
        for fn, sha in man['sha256'].items():
            h = hashlib.sha256()
            with open(os.path.join(dir_out, fn), 'rb') as f:
                for c in iter(lambda: f.read(1 << 24), b''): h.update(c)
            assert h.hexdigest() == sha, f'SHA BEDA {fn}'
        log('rakit: sha256 SEMUA shard cocok (bit-identik)')
    return list(man['berkas'])
