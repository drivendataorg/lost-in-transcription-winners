"""9 Sep: parquet ds_campur → ds_campur_v2. Baris slr92 diperbaiki lewat peta_v2.tsv (kunci = (text, audio_size)):
tier Turns (nama penutur) DIBUANG, teks diganti v2 (kata terpotong 'kata...' dipertahankan, komentar dibuang). Baris lain (tetelancingo) disalin apa adanya.
Pakai: perbaiki_parquet.py <ds_campur> <ds_campur_v2> <peta_v2.tsv>  → cetak PARQUET-V2-SELESAI n=... (gagal-nyaring bila cakupan peta <95%)"""
import sys, os, collections, pyarrow as pa, pyarrow.dataset as pds
src, dst, peta_p = sys.argv[1:4]
peta = {}; turns = set()
for line in open(peta_p, encoding='utf-8'):
    t1, sz, t2, tr = line.rstrip('\n').split('\t'); k = (t1, int(sz))
    if k in peta: continue
    if tr == '1': turns.add(k)
    else: peta[k] = t2
peta_teks = {}
for (t1, sz), t2 in peta.items(): peta_teks.setdefault(t1, t2)
turns_teks = {t1 for t1, _ in turns}
dset = pds.dataset(os.path.join(src, 'version=0'), format='parquet', partitioning='hive'); st = collections.Counter(); tabel = []
for bt in dset.to_batches(batch_size=1024):
    d = bt.to_pydict(); keep = []; teks_baru = []
    for j in range(bt.num_rows):
        c = d['corpus'][j]; t = d['text'][j]; sz = int(d['audio_size'][j])
        if c != 'slr92': keep.append(j); teks_baru.append(t); st['lain'] += 1; continue
        k = (t, sz)
        if k in turns or (k not in peta and t in turns_teks): st['buang_turns'] += 1; continue
        if k in peta: keep.append(j); teks_baru.append(peta[k]); st['peta'] += 1
        elif t in peta_teks: keep.append(j); teks_baru.append(peta_teks[t]); st['peta_teks'] += 1
        else: keep.append(j); teks_baru.append(t); st['tanpa_peta'] += 1
    if not keep: continue
    sub = bt.take(pa.array(keep)); cols = {n: sub.column(n) for n in sub.schema.names}; cols['text'] = pa.array(teks_baru, pa.string())
    tabel.append(pa.table(cols))
g = pa.concat_tables(tabel); n_slr = st['peta'] + st['peta_teks'] + st['tanpa_peta']
print('statistik:', dict(st)); cak = (st['peta'] + st['peta_teks']) / max(n_slr, 1)
assert cak >= 0.95, f'GAGAL-NYARING: cakupan peta {cak:.3f} < 0.95'
assert st['buang_turns'] >= 5000, f'GAGAL-NYARING: baris Turns terbuang hanya {st["buang_turns"]} (harap ≈15% dari slr92)'
nel = sum(t.count('...') for t in g.column('text').to_pylist()); assert nel >= 10000, f'GAGAL-NYARING: token "..." hanya {nel}'
pds.write_dataset(g, os.path.join(dst, 'version=0'), format='parquet', partitioning=pds.partitioning(pa.schema([('corpus', pa.string()), ('split', pa.string()), ('language', pa.string())]), flavor='hive'), existing_data_behavior='overwrite_or_ignore')
print(f'PARQUET-V2-SELESAI n={g.num_rows} slr92={n_slr} turns_dibuang={st["buang_turns"]} elipsis={nel}', flush=True)
