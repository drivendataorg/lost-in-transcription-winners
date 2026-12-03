"""SLR92 held-out per PENUTUR v3 (28 Sep): wilayah replay v18 = ±6.000 baris pertama URUTAN MANIFEST (parquet latih v1 = urutan manifest; sampler lama ambil baris awal).
Penutur yang muncul di 6.000 baris manifest pertama DIKECUALIKAN. Audio diambil dari parquet v2 (baris dipetakan lewat teks unik-penutur).
Daftar kecuali = KUNCI (huruf kecil, tanpa tanda baca) dari SEMUA baris manifest 3 penutur held-out + teks v2 mereka → dipakai menyaring parquet latih kandidat (v1/v2)."""
import os, sys, io, re, csv, collections, configparser, unicodedata, random, numpy as np, soundfile as sf, pyarrow.parquet as pq, pyarrow.fs as fs
SP = sys.argv[1]; OUT = SP + '/eks'; import shutil; shutil.rmtree(OUT + '/slr', ignore_errors=True); os.makedirs(OUT + '/slr/clips')
c = configparser.ConfigParser(); c.read(os.path.expanduser('~/.aws/credentials')); b = c['b2']
s3 = fs.S3FileSystem(access_key=b['aws_access_key_id'], secret_key=b['aws_secret_access_key'], endpoint_override='https://s3.us-east-005.backblazeb2.com', region='us-east-005')
P = 'lomba-arsip-khafid-2026/lomba/prep_nhi_v2/ds_campur_v2/version=0/corpus=slr92/split=train/language=nhi_Latn/part-0.parquet'
def kunci(x): x = unicodedata.normalize('NFC', x).lower(); x = re.sub(r"[^\w\s]", ' ', x); return ' '.join(x.split())
man = [l.rstrip('\n').split('\t') for l in open(SP + '/full_eaf.tsv', encoding='utf-8')]; man = [m for m in man if len(m) >= 5 and m[4].strip()]
wil = {m[1] for m in man[:6000]}; print('penutur 6.000 baris manifest pertama (wilayah replay v18):', len(wil), flush=True)
kamus = collections.defaultdict(set)
for m in man: kamus[kunci(m[4])].add(m[1])
pf = pq.ParquetFile(P, filesystem=s3); teks = []
for i in range(pf.metadata.num_row_groups): teks += pf.read_row_group(i, columns=['text']).column('text').to_pylist()
spk = [next(iter(kamus[kunci(t)])) if len(kamus.get(kunci(t), ())) == 1 and len(t.split()) >= 3 else None for t in teks]
cnt = collections.Counter(s for s in spk if s and s not in wil); top = cnt.most_common(8); print('kandidat held-out (di luar wilayah):', top, flush=True)
pilih_spk = [s for s, _ in top[:3]]; random.seed(1); pilih = []
for s in pilih_spk:
    rows = [i for i in range(len(teks)) if spk[i] == s]; pilih += [(i, s) for i in sorted(random.sample(rows, min(150, len(rows))))]
pilih.sort()
kec = {kunci(m[4]) for m in man if m[1] in pilih_spk} | {kunci(teks[i]) for i in range(len(teks)) if spk[i] in pilih_spk}
open(OUT + '/slr_kecuali.txt', 'w', encoding='utf-8').write('\n'.join(sorted(kec)) + '\n')
print('held-out', len(pilih), 'klip', {s: sum(1 for _, x in pilih if x == s) for s in pilih_spk}, '| kunci kecuali', len(kec), '| baris manifest 3 penutur', sum(1 for m in man if m[1] in pilih_spk), flush=True)
byrg = collections.defaultdict(list); off = 0
for g in range(pf.metadata.num_row_groups):
    n = pf.metadata.row_group(g).num_rows
    for i, s in pilih:
        if off <= i < off + n: byrg[g].append((i - off, i, s))
    off += n
with open(OUT + '/slr/metadata.tsv', 'w', encoding='utf-8') as f:
    w = csv.writer(f, delimiter='\t'); w.writerow(['audio_filename', 'transcript', 'language', 'speaker', 'convo_id'])
    for g in sorted(byrg):
        tb = pf.read_row_group(g, columns=['text', 'audio_bytes'])
        for li, i, s in byrg[g]:
            a, sr = sf.read(io.BytesIO(np.array(tb.column('audio_bytes')[li].as_py(), dtype=np.int8).tobytes()), dtype='float32')
            if a.ndim > 1: a = a.mean(1)
            sf.write(f'{OUT}/slr/clips/slr{i:06d}.wav', a, sr); w.writerow([f'slr{i:06d}.wav', tb.column('text')[li].as_py(), 'azz', s.replace(' ', '_'), 'slr'])
print('SIAPKAN-EKS3-SELESAI', flush=True)
