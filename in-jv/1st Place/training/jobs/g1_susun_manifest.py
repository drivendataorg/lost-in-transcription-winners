#!/usr/bin/env python3
"""Susun train.jsonl LoRA-jv VoxCPM: slr41 (dari manifest d1 di $LIT_DATA) + tts_jateng (raw S3).
Kunci ketahanan: deteksi nama kolom otomatis; path audio jtg dipetakan via indeks basename."""
import argparse, json, os, random

ap = argparse.ArgumentParser()
ap.add_argument('--keluar', required=True)
ap.add_argument('--maks', type=int, default=6000)
a = ap.parse_args()
D = os.environ.get('LIT_DATA') or exit('LIT_DATA is not set (working folder of the jobs, was the VM data disk)')
rng = random.Random(20260903)

baris = []
# --- slr41 dari manifest d1 (audio sudah $LIT_DATA/wav/slr41/<id>.wav, teks di 'ref') ---
for l in open(f'{D}/manifest/train_full.jsonl', encoding='utf-8'):
    r = json.loads(l)
    if r.get('sumber') == 'slr41' and os.path.isfile(r.get('audio', '')):
        t = (r.get('ref') or '').strip()
        if 3 <= len(t.split()) <= 40:
            baris.append({'audio': r['audio'], 'text': t, 'dataset_id': 0})
rng.shuffle(baris)
baris = baris[: int(a.maks * 2 / 3)]
n41 = len(baris)

# --- tts_jateng: jsonl S3 + indeks wav hasil ekstrak ---
idx = {}
for root, _, fs in os.walk(f'{D}/raw_jtg'):
    for f in fs:
        if f.endswith('.wav'):
            idx[f] = os.path.join(root, f)
jtg = []
for l in open(f'{D}/raw_jtg/t.jsonl', encoding='utf-8'):
    try:
        r = json.loads(l)
    except Exception:
        continue
    ak = next((k for k in ('audio', 'wav', 'path', 'audio_path', 'file') if k in r), None)
    tk = next((k for k in ('text', 'ref', 'transcript', 'teks', 'transcription') if k in r), None)
    if not ak or not tk:
        continue
    p = idx.get(os.path.basename(str(r[ak])))
    t = str(r[tk]).strip()
    if p and 3 <= len(t.split()) <= 40:
        jtg.append({'audio': p, 'text': t, 'dataset_id': 1})
rng.shuffle(jtg)
jtg = jtg[: a.maks - n41]

semua = baris + jtg
rng.shuffle(semua)
with open(a.keluar, 'w', encoding='utf-8') as f:
    for r in semua:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'slr41={n41} jtg={len(jtg)} total={len(semua)}')
