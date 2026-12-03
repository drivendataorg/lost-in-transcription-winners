#!/usr/bin/env python3
"""UJI KESETARAAN (28 Sep) — jalur runtime tanpa NeMo (kemas/parakeet_rt.py: transformers 4.57.6 ParakeetEncoder + TDT greedy torch) vs hyp NeMo
(dekode_parakeet.py, checkpoint sama) di daftar klip (dev155 / lengan). HANYA statistik: identik n/N · WER(rt vs NeMo) · laju. Tak mencetak teks.
GERBANG (pra-daftar): identik ≥ 95 % DAN WER(rt vs NeMo) ≤ 0,5 % di dev ⇒ jalur runtime SAH utk dikemas.
Pakai: uji_setara.py --ekspor DIR --daftar a.jsonl --nemo hyp.jsonl --nama dev [--dtype fp32|bf16]"""
import argparse, json, os, sys, time
import soundfile as sf, torch
ap = argparse.ArgumentParser()
for k in ('ekspor', 'daftar', 'nemo', 'nama'): ap.add_argument(f'--{k}', required=True)
ap.add_argument('--dtype', default='fp32'); ap.add_argument('--keluar', default=''); ap.add_argument('--kemas', default=os.path.dirname(os.path.abspath(__file__))); a = ap.parse_args()   # release: default = this job folder (was the fixed job folder of the VM)
sys.path.insert(0, a.kemas)
from parakeet_rt import ParakeetRT
import transformers
t0 = time.time(); m = ParakeetRT(a.ekspor, dtype=torch.float32 if a.dtype == 'fp32' else torch.bfloat16)
print(f'[{a.nama}] transformers {transformers.__version__} · torch {torch.__version__} · muat {time.time()-t0:.1f} dtk · dtype {a.dtype}', flush=True)
ref = {json.loads(l)['id']: json.loads(l)['text'] for l in open(a.nemo, encoding='utf-8') if l.strip()}
rows = [json.loads(l) for l in open(a.daftar, encoding='utf-8') if l.strip()]
def lev(x, y):
    d = list(range(len(y) + 1))
    for i in range(1, len(x) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(y) + 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x[i - 1] != y[j - 1]))
    return d[len(y)]
fo = open(a.keluar, 'w', encoding='utf-8') if a.keluar else None   # hyp JALUR RUNTIME (utk vonis kolam = jalur paket)
sama = err = tot = 0; dur = 0.0; t0 = time.time()
for k, r in enumerate(rows):
    y, sr = sf.read(r['audio'], dtype='float32'); y = y.mean(1) if y.ndim > 1 else y; assert sr == 16000; dur += len(y) / sr
    h = m.transkripsi(y); n = ref[r['id']]
    if fo: fo.write(json.dumps({'id': r['id'], 'text': h}, ensure_ascii=False) + '\n')
    sama += h == n; a_, b_ = n.split(), h.split(); err += lev(a_, b_); tot += max(1, len(a_))
    if (k + 1) % 25 == 0: print(f'  denyut {k+1}/{len(rows)} identik {sama}', flush=True)
fo and fo.close(); el = time.time() - t0; wr = 100 * err / tot; ok = sama >= 0.95 * len(rows) and wr <= 0.5
print(f'SETARA [{a.nama}] identik {sama}/{len(rows)} ({100*sama/len(rows):.1f} %) · WER rt-vs-NeMo {wr:.2f} % · audio {dur/60:.1f} mnt dlm {el:.0f} dtk (RTF {el/max(dur,1):.3f})'
      f' · {"LULUS" if ok else "GAGAL"}', flush=True)
