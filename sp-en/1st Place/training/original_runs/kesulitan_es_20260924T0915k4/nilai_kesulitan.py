#!/usr/bin/env python3
"""Distribusi WER Omni per klip atas satu set audio (manifest + keluaran tahap_omni). HANYA statistik. Keluaran baris "KES k median p75 p90 frac15".
Target (Omni v9 di DEVSET, diukur 24 Sep): median 7,9 · p75 12,5 · p90 18,3 · 17 % klip ≥15.
Pakai: nilai_kesulitan.py <manifest.jsonl> <daftar_wav.txt> <omni.json> <label_k>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_es
from skor_resmi import wer
man, dw, oj, lab = sys.argv[1:5]
ref = {os.path.splitext(os.path.basename(json.loads(l)['audio']))[0]: json.loads(l)['ref'] for l in open(man, encoding='utf-8') if l.strip()}
wavs = [os.path.splitext(os.path.basename(l.strip()))[0] for l in open(dw) if l.strip()]; H = dict(zip(wavs, json.load(open(oj))))
hy = {k: lit_es.pasca(lit_es.ringkas_loop(H.get(k, ''))) for k in ref}
w = sorted(wer({0: ref[k]}, {0: hy[k]}) * 100 for k in ref)
q = lambda p: w[min(int(p * len(w)), len(w) - 1)]
# 24 Sep: diagnosis ekor — 'sisip' = porsi klip yg hipotesisnya >1,5× panjang rujukan (tanda latar ikut ditranskripsi), hanya angka
sisip = sum(1 for k in ref if len(hy[k].split()) > 1.5 * max(len(ref[k].split()), 1)) / len(ref)
print(f'KES {lab} {q(.5):.2f} {q(.75):.2f} {q(.9):.2f} {sum(1 for x in w if x >= 15)/len(w):.3f} n={len(w)} sisip={sisip:.3f}')
