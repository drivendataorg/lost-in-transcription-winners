#!/usr/bin/env python3
"""QC PUTAR-BALIK klip sintetis (pola jv: 99,0 % lolos / CER 0,058): dekode audio sintetis dgn ASR kita (r3) lalu bandingkan dgn teks yang
DIMINTA ke TTS. HANYA statistik. GERBANG PRA-DAFTAR (tertulis di bangun_audio.py 23 Sep, SEBELUM produksi):
  klip dgn WER > 50 % DIBUANG dari manifest latih (TTS menelan/mengarang kata = racun label);
  bila > 20 % klip dibuang ⇒ SELURUH batch DITOLAK (exit 3).
Pakai: qc_audio.py <train_synaudio.jsonl> <hyp_qc.tsv> <keluar_qc.jsonl>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_es
from skor_resmi import wer
man, hq, out = sys.argv[1:4]
H = {}
for l in open(hq, encoding='utf-8'):
    p = l.rstrip('\n').split('\t')
    if len(p) >= 2: H[os.path.splitext(p[0])[0]] = p[1]
rows = [json.loads(l) for l in open(man, encoding='utf-8') if l.strip()]
simpan, buang, ws = [], 0, []
for r in rows:
    k = os.path.splitext(os.path.basename(r['audio']))[0]
    if k not in H: buang += 1; continue
    w = wer({k: r['ref']}, {k: lit_es.pasca(H[k])}) * 100; ws.append(w)
    if w > 50: buang += 1
    else: simpan.append(r)
ws.sort(); q = lambda p: ws[min(int(p * len(ws)), len(ws) - 1)] if ws else 0
frac = buang / max(1, len(rows))
tot = wer({str(i): r['ref'] for i, r in enumerate(rows) if os.path.splitext(os.path.basename(r['audio']))[0] in H},
          {str(i): lit_es.pasca(H[os.path.splitext(os.path.basename(r['audio']))[0]]) for i, r in enumerate(rows)
           if os.path.splitext(os.path.basename(r['audio']))[0] in H}) * 100
print(f'QC klip {len(rows)} · WER korpus {tot:.2f} · median klip {q(0.5):.1f} · p90 {q(0.9):.1f} · dibuang {buang} ({100*frac:.1f} %) · simpan {len(simpan)}')
with open(out, 'w', encoding='utf-8') as f:
    for r in simpan: f.write(json.dumps(r, ensure_ascii=False) + '\n')
if frac > 0.20:
    print('VONIS QC: DITOLAK (> 20 % klip dibuang)'); sys.exit(3)
print('VONIS QC: LOLOS')
