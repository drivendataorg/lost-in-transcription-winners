#!/usr/bin/env python3
"""Tabel WER r2 vs r3 × {utuh, seg12} × {dev155, devpanjang, kontigu} (penilai resmi, +pasca). HANYA statistik.
GERBANG (pra-daftar 22 Sep): r3 LOLOS bila (a) di devpanjang DAN kontigu, min(r3 utuh, r3 seg) ≤ r2 seg − 1,0 poin, DAN (b) di dev155 r3 seg ≤ r2 seg + 0,3.
Pakai: nilai_r3.py <dir_hyp> <dev_meta.tsv> <devpanjang_manifest|-> <kontigu_manifest|->"""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skor_resmi import wer
import lit_es
d, dm, dpm, km = sys.argv[1:5]
REF = {'dev': {os.path.splitext(r['audio_filename'])[0]: r['transcript'] for r in csv.DictReader(open(dm, encoding='utf-8'), delimiter='\t')},
       'dp': {os.path.splitext(json.loads(l)['id'])[0]: json.loads(l)['ref'] for l in open(dpm)} if dpm != '-' else {}, 'ko': {os.path.splitext(json.loads(l)['id'])[0]: json.loads(l)['ref'] for l in open(km)} if km != '-' else {}}   # 22 Sep: id manifest ber-.wav
def baca(f):
    h = {}
    for l in open(f, encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) >= 2: h[os.path.splitext(p[0])[0]] = p[1]
    return h
T = {}
print(f'{"set":6s} {"model":4s} {"mode":6s} {"WER":>7s} {"n":>5s}')
for st in ('dev', 'dp', 'ko'):
    for m in ('r2', 'r3'):
        for mo in ('utuh', 'seg'):
            f = os.path.join(d, f'hyp_{st}_{m}_{mo}.tsv')
            if not os.path.exists(f): continue
            H = baca(f); R = {k: v for k, v in REF[st].items() if k in H}
            w = wer(R, {k: lit_es.pasca(H[k]) for k in R}) * 100; T[(st, m, mo)] = w
            print(f'{st:6s} {m:4s} {mo:6s} {w:7.2f} {len(R):5d}')
# release (repair R5): '-' for a manifest = that arm was not available; gate (a) is then not evaluated
ok_a = None if '-' in (dpm, km) else all(min(T[(s, 'r3', 'utuh')], T[(s, 'r3', 'seg')]) <= T[(s, 'r2', 'seg')] - 1.0 for s in ('dp', 'ko'))
ok_b = T[('dev', 'r3', 'seg')] <= T[('dev', 'r2', 'seg')] + 0.3
print(f"VONIS r3: {'(a) n/a' if ok_a is None else 'LOLOS' if ok_a and ok_b else 'TIDAK LOLOS'} · (a) panjang {ok_a} · (b) dev pendek tak rusak {ok_b}")
