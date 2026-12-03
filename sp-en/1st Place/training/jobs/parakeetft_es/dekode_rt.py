#!/usr/bin/env python3
"""DEKODE PARAKEET JALUR RUNTIME DGN POTONGAN (28 Sep) — kemas/parakeet_rt.py; klip > --ambang dtk dipotong ≤ --potong dtk dgn pemotong paket
(salinan qwen_asr split_audio_into_chunks, = bangun_unit.py/Omni L28) lalu teks potongan digabung dgn spasi; klip ≤ ambang = utuh.
HIPOTESIS (pra-daftar 6b, ditulis 28 Sep SEBELUM dekode): Parakeet-FT dilatih jendela ≤29,5 dtk ⇒ dekode utuh s/d 6 mnt = di luar distribusi (sendiri memburuk
dgn panjang: dev 9,65 · k4 10,49 · k8 10,86 · k18 11,34); potongan 28 dtk menghapus itu ⇒ lengan panjang membaik; gerbang = pra-daftar 6 (vs v12).
HANYA statistik ke stdout. Pakai: dekode_rt.py --ekspor DIR --daftar a.jsonl --keluar hyp.jsonl [--ambang 30 --potong 28]"""
import argparse, json, os, sys, time
import numpy as np, soundfile as sf, torch
ap = argparse.ArgumentParser()
for k in ('ekspor', 'daftar', 'keluar'): ap.add_argument(f'--{k}', required=True)
ap.add_argument('--ambang', type=float, default=30.0); ap.add_argument('--potong', type=float, default=28.0); ap.add_argument('--kemas', default=os.path.dirname(os.path.abspath(__file__))); a = ap.parse_args()   # release: default = this job folder (was the fixed job folder of the VM)
sys.path.insert(0, a.kemas)
from parakeet_rt import ParakeetRT
from bangun_unit_fn import split_audio_into_chunks
m = ParakeetRT(a.ekspor); rows = [json.loads(l) for l in open(a.daftar, encoding='utf-8') if l.strip()]
t0 = time.time(); npot = nun = 0; dur = 0.0
with open(a.keluar, 'w', encoding='utf-8') as fo:
    for k, r in enumerate(rows):
        y, sr = sf.read(r['audio'], dtype='float32'); y = y.mean(1) if y.ndim > 1 else y; assert sr == 16000; dur += len(y) / sr
        if len(y) / sr > a.ambang:
            cs = split_audio_into_chunks(y, sr, a.potong); npot += 1; nun += len(cs)
            t = ' '.join(x for x in (m.transkripsi(c) for c in cs) if x.strip())
        else:
            t = m.transkripsi(y)
        fo.write(json.dumps({'id': r['id'], 'text': t}, ensure_ascii=False) + '\n')
        if (k + 1) % 25 == 0: print(f'  denyut {k+1}/{len(rows)}', flush=True)
print(f'DEKODE-RT {a.daftar}: klip {len(rows)} · dipotong {npot} ({nun} potongan ≤{a.potong:g} dtk) · audio {dur/60:.1f} mnt dlm {time.time()-t0:.0f} dtk', flush=True)
