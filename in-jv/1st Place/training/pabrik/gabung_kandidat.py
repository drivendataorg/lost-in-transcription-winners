#!/usr/bin/env python3
"""Gabung kandidat run-5 dari beberapa shard (B2 p5_teks/<RUNID>/out/kandidat_run5.jsonl) → dedupe lintas-shard
(4-gram Jaccard >0,35 = duplikat, ambang sama dgn saring.py) → bersihkan markdown → kandidat_run5_all.jsonl → unggah
B2 raw/kandidat_run5_all.jsonl (dipakai p6_suara via KANDIDAT). Ringan (teks saja) → boleh di VPS.
Pakai: gabung_kandidat.py --runid 20260905T1153s0 20260905T1153s1 ... --keluar kandidat_run5_all.jsonl [--unggah]
This release reads/writes the bucket keys as local files under $LIT_STORE (same keys, bucket name dropped)."""
import argparse, json, os, re, shutil, sys, collections

ap = argparse.ArgumentParser()
ap.add_argument('--runid', nargs='+', required=True); ap.add_argument('--keluar', required=True)
ap.add_argument('--unggah', action='store_true')
ap.add_argument('--pilih', type=int, default=0, help='user 5 Sep (opsi a): ambil N teks terkaya kata Jawa baru (n_jv_baru, lalu rasio_jv) → kandidat_run5_pilih.jsonl')
a = ap.parse_args()
STORE = os.environ.get('LIT_STORE') or sys.exit('LIT_STORE is not set (local folder that stands in for the bucket, see README)')
B2 = os.path.join(STORE, 'lomba/v2')   # was lomba/v2 in the original runs' bucket
def simpan(src, kunci): os.makedirs(os.path.dirname(f'{B2}/{kunci}'), exist_ok=True); shutil.copyfile(src, f'{B2}/{kunci}')
tok = lambda t: [w.replace('é', 'e') for w in re.findall(r"[a-zé']+", t.lower())]
def ngram4(t):
    ws = tok(t); return set(tuple(ws[i:i+4]) for i in range(len(ws) - 3))
def bersih(t): return re.sub(r'\s+', ' ', re.sub(r'[*_`]+', '', t)).strip()

rows = []
for rid in a.runid:
    p = f'{B2}/p5_teks/{rid}/out/kandidat_run5.jsonl'
    assert os.path.isfile(p), f'kandidat shard {rid} tak ada di B2'
    n = 0
    for l in open(p, encoding='utf-8').read().splitlines():
        if l.strip(): x = json.loads(l); x['shard'] = rid; x['teks'] = bersih(x['teks']); rows.append(x); n += 1
    print(f'{rid}: {n} kandidat', flush=True)
terima, ng_terima, dup = [], [], 0
for x in rows:
    ng = ngram4(x['teks'])
    if any(len(ng & g) / max(len(ng | g), 1) > 0.35 for g in ng_terima): dup += 1; continue
    terima.append(x); ng_terima.append(ng)
ids = [x['id'] for x in terima]; assert len(ids) == len(set(ids)), 'id ganda lintas shard'
with open(a.keluar, 'w', encoding='utf-8') as f:
    for x in terima: f.write(json.dumps(x, ensure_ascii=False) + '\n')
print(f'GABUNG: {len(rows)} → {len(terima)} kandidat (duplikat lintas-shard {dup}); kelas {dict(collections.Counter(x["kelas"] for x in terima))}')
if a.unggah:
    simpan(a.keluar, 'raw/kandidat_run5_all.jsonl')
    print('terunggah', f'{B2}/raw/kandidat_run5_all.jsonl')
if a.pilih:
    urut = sorted(terima, key=lambda x: (-int(x.get('n_jv_baru', 0)), -float(x.get('rasio_jv', 0))))
    pilih = urut[: a.pilih]; p_out = a.keluar.replace('.jsonl', '_pilih.jsonl')
    with open(p_out, 'w', encoding='utf-8') as f:
        for x in pilih: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    print(f'PILIH {len(pilih)} teks terkaya jv: n_jv_baru min {pilih[-1].get("n_jv_baru")}, kelas {dict(collections.Counter(x["kelas"] for x in pilih))}')
    if a.unggah:
        simpan(p_out, 'raw/kandidat_run5_pilih.jsonl')
        print('terunggah', f'{B2}/raw/kandidat_run5_pilih.jsonl')
