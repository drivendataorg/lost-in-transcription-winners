#!/usr/bin/env python3
"""Urai keluaran Gemma (satu berkas <id>.txt per percakapan, isi jawaban akhir tanpa reasoning) → jsonl giliran
{convo, giliran, spk, teks} utk nilai_teks.py & bangun_audio.py. HANYA statistik yang dicetak.
Penguraian toleran markdown (pelajaran jv: "markdown Gemma dibuang"): `**A:**`, `- A:`, `A -` diterima; baris lain dibuang.
Pakai: urai_teks.py <dir_keluaran> <out.jsonl> [--ids c0000,c0001,…]"""
import glob
import json
import os
import re
import sys

d, out = sys.argv[1], sys.argv[2]
ids = set(sys.argv[4].split(',')) if len(sys.argv) > 4 and sys.argv[3] == '--ids' else None
# 24 Sep (adu v2.1 0310t3: 8/9 spontan, hanya KOMA 12,6/100 vs dev 1,24 — gpt-oss tetap memakai koma walau dilarang). Koma bukan kata ⇒ penjarangan
#   DETERMINISTIK (benih = id percakapan + giliran) menyisakan ±10 % koma; kata TIDAK disentuh. Matikan dgn KOMA_SIMPAN=1.
import os as _os, random as _rnd, zlib as _z
KOMA_SIMPAN = float(_os.environ.get('KOMA_SIMPAN', '0.1'))


def jarang_koma(t, kunci):
    if KOMA_SIMPAN >= 1: return t
    r = _rnd.Random(_z.crc32(kunci.encode())); out = []
    for i, ch in enumerate(t):
        if ch == ',' and r.random() > KOMA_SIMPAN: continue
        out.append(ch)
    return re.sub(r'\s+', ' ', ''.join(out)).strip()
POLA = re.compile(r'^\s*(?:[-*>]\s*)?(?:speaker\s*)?([AB])\s*[:\-–]\s*(.+?)\s*$', re.I)
n_conv = n_gil = n_kosong = 0
with open(out, 'w', encoding='utf-8') as fo:
    for f in sorted(glob.glob(os.path.join(d, 'c*.txt'))):
        pid = os.path.basename(f)[:-4]
        if ids is not None and pid not in ids:
            continue
        n_ok = 0
        for ln in open(f, encoding='utf-8'):
            m = POLA.match(ln.replace('**', '').replace('__', ''))
            if not m:
                continue
            txt = re.sub(r'\s+', ' ', m.group(2)).strip(' "*')
            txt = jarang_koma(txt, f'{pid}:{n_ok}')
            if len(txt.split()) < 5:
                continue
            fo.write(json.dumps({'convo': int(pid[1:]), 'giliran': n_ok, 'spk': m.group(1).upper(), 'teks': txt},
                                ensure_ascii=False) + '\n')
            n_ok += 1
        n_conv += 1
        n_gil += n_ok
        n_kosong += (n_ok == 0)
print(f'urai: percakapan {n_conv} · giliran {n_gil} · percakapan tanpa giliran {n_kosong} → {out}')
if n_gil == 0:
    sys.exit(2)
