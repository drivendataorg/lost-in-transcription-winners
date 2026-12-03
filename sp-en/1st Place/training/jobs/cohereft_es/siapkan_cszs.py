#!/usr/bin/env python3
"""SIAPKAN CSZS es-en (ky552/cszs_es_en, MIT; benchmark ICASSP 2024 — ujaran campur-kode SINTETIS) sbg data latih tambahan (1 Okt; user: "mungkin berguna meskipun sintesis").
Hanya kolom 'correct_*' (pasangan 'wrong' = kalimat campur-kode TAK gramatikal, tidak dipakai). Ambil --n ujaran acak (benih tetap) merata dari --shard (indeks shard train),
dekode → mono 16 kHz WAV → jsonl {audio, ref, tag:'cszs', duration} (≤ 29,5 dtk). HANYA statistik ke stdout (tak mencetak teks).
Pakai: siapkan_cszs.py <dir_keluar> --n 6000 --shard 0,12,24,36,48,60 [--seed 20261001]"""
import argparse, io, json, os, random
import numpy as np, soundfile as sf, librosa, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--n', type=int, default=6000); ap.add_argument('--shard', default='0,12,24,36,48,60'); ap.add_argument('--seed', type=int, default=20261001)
a = ap.parse_args(); os.makedirs(os.path.join(a.out, 'wav'), exist_ok=True); rnd = random.Random(a.seed)
SH = [int(x) for x in a.shard.split(',')]; per = -(-a.n // len(SH)); n = gagal = panjang = 0; dur = 0.0
with open(os.path.join(a.out, 'cszs.jsonl'), 'w', encoding='utf-8') as fo:
    for s in SH:
        p = hf_hub_download('ky552/cszs_es_en', f'data/train-{s:05d}-of-00061.parquet', repo_type='dataset')
        t = pq.read_table(p, columns=['correct_audio', 'correct_transcription']); A = t.column('correct_audio').to_pylist(); T = t.column('correct_transcription').to_pylist()
        idx = list(range(len(T))); rnd.shuffle(idx); k = 0
        for i in idx:
            if k >= per or n >= a.n: break
            ref = (T[i] or '').strip()
            if not ref: continue
            try:
                b = A[i]['bytes']; y, sr = sf.read(io.BytesIO(b), dtype='float32')
            except Exception:
                try: y, sr = librosa.load(io.BytesIO(A[i]['bytes']), sr=None, mono=True)
                except Exception: gagal += 1; continue
            y = y.mean(1) if y.ndim > 1 else y
            if sr != 16000: y = librosa.resample(y, orig_sr=sr, target_sr=16000)
            d = len(y) / 16000
            if d > 29.5 or d < 0.5: panjang += 1; continue
            w = os.path.join(a.out, 'wav', f'cszs_{s:02d}_{i:06d}.wav'); sf.write(w, y, 16000)
            fo.write(json.dumps({'audio': w, 'ref': ref, 'tag': 'cszs', 'duration': d}, ensure_ascii=False) + '\n'); n += 1; k += 1; dur += d
        print(f'  shard {s}: {k} diambil dari {len(T)}', flush=True)
print(f'SELESAI CSZS n={n} · jam {dur/3600:.1f} · dekode gagal {gagal} · di luar 0,5–29,5 dtk {panjang}', flush=True)
