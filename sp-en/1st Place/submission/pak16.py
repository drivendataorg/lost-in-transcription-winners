#!/usr/bin/env python3
"""pak16.py (29 Sep, v14) — kompresi TANPA RUGI berkas bobot (safetensors/bin) dgn BIDANG-BYTE + lzma, dibuka ulang BIT-IDENTIK.
Dasar terukur (harness/ukur_kompres.py, cpu_es 0030uk): bf16 rasio 0,68–0,69 (hemat ±31%), f16 0,85, f32 0,85; dekompresi 135–161 MB/dtk/inti (bf16).
Format: berkas asli dipotong per BLOK 64 MiB (genap); tiap blok → bidang byte genap (lo) & ganjil (hi) dikompres lzma preset 6 masing-masing
(bidang yang tak mengecil disimpan MENTAH). Satu berkas blob + meta.json {ukuran, sha256, blok:[[off_blob, n_lo, n_hi, mode_lo, mode_hi, sha256_blok]]}.
Buka: blok didekompres PARALEL (proses), ditulis pada offsetnya (pwrite), sha256 tiap blok dicek di pekerja, lalu sha256 berkas utuh dicek (beda ⇒ gagal keras).
Hanya stdlib (ada di runtime juri). Pakai: pak16.py pak BERKAS DIR_PAK [--pekerja N] | pak16.py buka DIR_PAK BERKAS_KELUAR [--pekerja N] | pak16.py buka_semua DIR_ASSETS | pak16.py uji BERKAS"""
import hashlib, json, lzma, os, sys, time
from concurrent.futures import ProcessPoolExecutor
BLOK = 64 << 20

def _pak_blok(arg):
    path, off, n = arg
    with open(path, 'rb') as f: f.seek(off); b = f.read(n)
    out = []
    for p in (b[0::2], b[1::2]):
        c = lzma.compress(p, preset=6)
        out.append((c, 1) if len(c) < len(p) else (p, 0))
    return off, n, out, hashlib.sha256(b).hexdigest()

def pak(path, d, pekerja):
    t = time.time(); os.makedirs(d, exist_ok=True); size = os.path.getsize(path)
    tugas = [(path, o, min(BLOK, size - o)) for o in range(0, size, BLOK)]
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for x in iter(lambda: f.read(1 << 24), b''): h.update(x)
    blok = []; pos = 0
    with open(os.path.join(d, 'blob'), 'wb') as fo, ProcessPoolExecutor(pekerja) as ex:
        for off, n, out, sh in ex.map(_pak_blok, tugas):
            (c0, m0), (c1, m1) = out; fo.write(c0); fo.write(c1)
            blok.append([off, n, pos, len(c0), len(c1), m0, m1, sh]); pos += len(c0) + len(c1)
    json.dump({'nama': os.path.basename(path), 'ukuran': size, 'sha256': h.hexdigest(), 'blok': blok}, open(os.path.join(d, 'meta.json'), 'w'))
    print(f'PAK-OK {os.path.basename(path)} {size/1e9:.3f} GB → {pos/1e9:.3f} GB (rasio {pos/size:.3f}) · {len(blok)} blok · {time.time()-t:.0f} dtk', flush=True)

def _buka_blok(arg):
    d, keluar, (off, n, pos, n0, n1, m0, m1, sh) = arg
    with open(os.path.join(d, 'blob'), 'rb') as f: f.seek(pos); c0 = f.read(n0); c1 = f.read(n1)
    lo = lzma.decompress(c0) if m0 else c0; hi = lzma.decompress(c1) if m1 else c1
    b = bytearray(n); b[0::2] = lo; b[1::2] = hi
    if hashlib.sha256(b).hexdigest() != sh: raise ValueError(f'sha256 blok @{off} beda')
    fd = os.open(keluar, os.O_WRONLY)
    try: os.pwrite(fd, b, off)
    finally: os.close(fd)
    return n

def buka(d, keluar, pekerja):
    t = time.time(); m = json.load(open(os.path.join(d, 'meta.json'))); tmp = keluar + '.buka'
    with open(tmp, 'wb') as f: f.truncate(m['ukuran'])
    with ProcessPoolExecutor(pekerja) as ex: tot = sum(ex.map(_buka_blok, [(d, tmp, b) for b in m['blok']]))
    assert tot == m['ukuran'], (tot, m['ukuran'])
    h = hashlib.sha256()
    with open(tmp, 'rb') as f:
        for x in iter(lambda: f.read(1 << 24), b''): h.update(x)
    if h.hexdigest() != m['sha256']: os.remove(tmp); raise SystemExit(f'BUKA GAGAL {m["nama"]}: sha256 beda')
    os.replace(tmp, keluar)
    print(f'BUKA-OK {m["nama"]} {m["ukuran"]/1e9:.3f} GB · sha256 cocok · {time.time()-t:.0f} dtk', flush=True)

if __name__ == '__main__':
    a = sys.argv[1:]; pk = int(a[a.index('--pekerja') + 1]) if '--pekerja' in a else max(1, (os.cpu_count() or 2) - 2)
    if a[0] == 'pak': pak(a[1], a[2], pk)
    elif a[0] == 'buka': buka(a[1], a[2], pk)
    elif a[0] == 'buka_semua':   # v14 runtime: ASSETS/pak16/<rel>/meta.json → ASSETS/<rel>; dir pak dihapus sesudah tiap berkas lolos sha256
        import shutil
        root = a[1]; pk_root = os.path.join(root, 'pak16'); n = 0; tot = 0; t = time.time()
        for dp, dn, fn in sorted(os.walk(pk_root)):
            if 'meta.json' not in fn: continue
            rel = os.path.relpath(dp, pk_root); tujuan = os.path.join(root, rel); os.makedirs(os.path.dirname(tujuan), exist_ok=True)
            if not os.path.exists(tujuan): buka(dp, tujuan, pk)
            tot += os.path.getsize(tujuan); n += 1; shutil.rmtree(dp)
        shutil.rmtree(pk_root, ignore_errors=True)
        print(f'BUKA-SEMUA-OK {n} berkas · {tot/1e9:.2f} GB · {time.time()-t:.0f} dtk', flush=True)
    elif a[0] == 'uji':   # pak → buka → bandingkan (sha256) di dir sementara
        import tempfile, shutil
        d = tempfile.mkdtemp(); pak(a[1], d, pk); buka(d, os.path.join(d, 'hasil'), pk)
        print('UJI-OK' if open(os.path.join(d, 'hasil'), 'rb').read() == open(a[1], 'rb').read() else 'UJI-BEDA'); shutil.rmtree(d)
    else: raise SystemExit(__doc__)
