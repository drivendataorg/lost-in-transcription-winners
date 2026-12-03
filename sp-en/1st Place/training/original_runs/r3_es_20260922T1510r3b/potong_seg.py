#!/usr/bin/env python3
"""Potong wav 16k jadi unit ≤12 dtk dgn split_audio_into_chunks milik qwen_asr (= jalur paket inferensi.py) → <out>/<stem>__NN.wav + peta.json. RESUME."""
import json, os, sys, numpy as np, soundfile as sf
from qwen_asr.inference.utils import split_audio_into_chunks
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); peta = {}
for f in sorted(os.listdir(src)):
    if not f.endswith('.wav'): continue
    y, sr = sf.read(os.path.join(src, f), dtype='float32'); y = y.mean(axis=1) if y.ndim > 1 else y
    ch = [c for c, _ in split_audio_into_chunks(y, sr, max_chunk_sec=12)]; nm = []
    for j, c in enumerate(ch):
        q = f'{f[:-4]}__{j:02d}.wav'; nm.append(q)
        if not os.path.exists(os.path.join(out, q)): sf.write(os.path.join(out, q), c.astype(np.float32), sr)
    peta[f] = nm
json.dump(peta, open(os.path.join(out, 'peta.json'), 'w')); print('seg', len(peta), 'klip →', sum(len(v) for v in peta.values()), 'unit', flush=True)
