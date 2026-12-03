#!/usr/bin/env python3
"""GERBANG MUTU Omni lengan B setelah MERGE + FP8, didekode lewat JALUR PAKET (tahap_omni.py = vLLM 0.23 + transformers 4.57.6 = runtime juri).
HANYA statistik. Acuan = hip HF bf16 + adapter (omni_es 1658oB) yang lolos gerbang inti (9,11) dan gerbang kolam (cpu_es 1820bt).
GERBANG PRA-DAFTAR (ditulis 24 Sep 01:50 WIB, SEBELUM run):
  LAYAK KEMAS bila WER(+ringkas+pasca) FP8-vLLM ≤ acuan HF + 0,40 poin  (jv: FP8 vs bf16 identik 6 desimal di paket; vLLM≈HF 0,2355 vs 0,2404 base)
  DAN klip kosong ≤ 2 DAN klip ber-loop (setelah ringkas masih > 4 kata/dtk) ≤ 3.
  Melewati ⇒ JANGAN kemas; selidiki merge/FP8/prompt dulu.
Pakai: nilai_fp8.py <hyp_hf.tsv> <hyp_fp8.tsv> <dev_meta.tsv> <dir_wav>"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import soundfile as sf            # noqa: E402
import lit_es                     # noqa: E402
from skor_resmi import wer        # noqa: E402

fh, ff, dm, dw = sys.argv[1:5]
REF = {os.path.splitext(r['audio_filename'])[0]: r['transcript'] for r in csv.DictReader(open(dm, encoding='utf-8'), delimiter='\t')}


def baca(f):
    h = {}
    for l in open(f, encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) >= 2:
            h[os.path.splitext(p[0])[0]] = p[1]
    return h


HF, FP = baca(fh), baca(ff)
absen = [k for k in REF if k not in FP]
assert not absen, f'hip FP8 absen utk {len(absen)} klip'
S = {}
for nama, H in (('HF bf16+adapter (acuan)', HF), ('FP8 vLLM (jalur paket)', FP)):
    R = {k: REF[k] for k in REF if k in H}
    HR = {k: lit_es.ringkas_loop(H[k]) for k in R}
    wm = wer(R, H) * 100
    wp = wer(R, {k: lit_es.pasca(HR[k]) for k in R}) * 100
    ko = sum(1 for k in R if not H[k].strip())
    lp = sum(1 for k in R if len(HR[k].split()) > 4 * sf.info(os.path.join(dw, k + '.wav')).frames / 16000 + 8)
    S[nama] = (wp, ko, lp)
    print(f'{nama:26s} n={len(R):4d} mentah {wm:6.2f} · +ringkas+pasca {wp:6.2f} · kosong {ko} · loop-sisa {lp}')
a, b = S['HF bf16+adapter (acuan)'], S['FP8 vLLM (jalur paket)']
sama = sum(1 for k in REF if lit_es.ringkas_loop(HF.get(k, '')) == lit_es.ringkas_loop(FP[k]))
print(f'Δ FP8−HF {b[0] - a[0]:+.2f} poin · klip keluaran identik {sama}/{len(REF)}')
ok = b[0] <= a[0] + 0.40 and b[1] <= 2 and b[2] <= 3
print('VONIS mutu FP8 (pra-daftar): ' + ('LAYAK KEMAS' if ok else 'TIDAK LAYAK — selidiki merge/FP8/prompt sebelum kemas'))
