"""Parquet campuran J3: slr92(train) + tetelancingo(train) + dev=tet-TEST.
Semua nhi_Latn, lowercase NFC. Dipakai Tahap-A (campur) & Tahap-B (tet saja
via dataset kartu terpisah)."""
import io
import sys
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.dataset as pa_ds
import soundfile as sf

BASE = sys.argv[1]  # dir berisi klip_slr92/, ref_slr92.tsv, klip16k/, ref_train.tsv, ref_test.tsv


def muat(ref, dklip, split, corpus):
    tl, bl, sl, cl, spl = [], [], [], [], []
    n = 0
    for line in open(ref, encoding='utf-8'):
        if '\t' not in line:
            continue
        nama, teks = line.rstrip('\n').split('\t', 1)
        t = unicodedata.normalize('NFC', teks).lower().strip()
        if not t:
            continue
        try:
            audio, sr = sf.read(f'{dklip}/{nama}', dtype='int16')
        except Exception:
            continue
        if sr != 16000 or len(audio) < 8000:
            continue
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format='FLAC')
        bl.append(np.frombuffer(buf.getvalue(), dtype=np.int8))
        sl.append(len(audio)); tl.append(t); cl.append(corpus); spl.append(split)
        n += 1
        if n % 3000 == 0:
            print(f'  {corpus}/{split}: {n}', flush=True)
    print(f'{corpus}/{split}: {n} sampel', flush=True)
    return pa.table({'text': pa.array(tl, pa.string()),
                     'audio_bytes': pa.array(bl, pa.list_(pa.int8())),
                     'language': pa.array(['nhi_Latn'] * n, pa.string()),
                     'split': pa.array(spl, pa.string()),
                     'corpus': pa.array(cl, pa.string()),
                     'audio_size': pa.array(sl, pa.int64())})


bag = [
    muat(f'{BASE}/ref_slr92.tsv', f'{BASE}/klip_slr92', 'train', 'slr92'),
    muat(f'{BASE}/ref_train.tsv', f'{BASE}/klip16k', 'train', 'tetelancingo'),
    muat(f'{BASE}/ref_test.tsv', f'{BASE}/klip16k', 'dev', 'tetelancingo'),
]
def tulis_ds(nama_ds, tabel2):
    g = pa.concat_tables(tabel2)
    pa_ds.write_dataset(g, f'{BASE}/{nama_ds}/version=0', format='parquet',
        partitioning=pa_ds.partitioning(pa.schema([('corpus', pa.string()), ('split', pa.string()), ('language', pa.string())]), flavor='hive'),
        existing_data_behavior='overwrite_or_ignore')
    with open(f'{BASE}/{nama_ds}/language_distribution_0.tsv', 'w') as o:
        o.write('corpus\tlanguage\thours\n')
        agg = {}
        for t in tabel2:
            cs = t['corpus'].to_pylist()
            szs = t['audio_size'].to_pylist()
            for c, z in zip(cs, szs):
                agg[c] = agg.get(c, 0) + z
        for c, z in agg.items():
            o.write(f'{c}\tnhi_Latn\t{z/16000/3600:.4f}\n')


tulis_ds('ds_campur', bag)          # Tahap-A: slr92+tet train, dev=tet-test
tulis_ds('ds_tet', bag[1:])         # Tahap-B: tet train saja, dev=tet-test
print('PARQUET-CAMPUR-SELESAI', flush=True)
