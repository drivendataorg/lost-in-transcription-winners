#!/usr/bin/env python3
"""(28 Sep: SALINAN jobs/nemo_es/dekode_nemo.py + muat checkpoint lokal .nemo lewat restore_from.)
Dekode devset es-en dgn model NeMo ASR (NVIDIA Canary / Parakeet) → jsonl {id,text}. HANYA statistik ke stdout (jumlah, laju), tak pernah teks.
Kenapa NeMo dan bukan transformers: transformers 4.57 hanya punya ParakeetForCTC (encoder+CTC); checkpoint TDT/AED (parakeet-tdt-0.6b-v3,
canary-1b-v2) butuh NeMo. Pengemasan ke zip diputuskan HANYA bila gerbang keluarga lolos (jalur: vendor transformers 5.x di subproses / ONNX).
DOKCEK (23 Sep 2026): nemo.collections.asr.models.ASRModel.from_pretrained('nvidia/<id>') → .transcribe(list_path, batch_size=N, ...);
  Canary menerima source_lang/target_lang/pnc; Parakeet-tdt-v3 mendeteksi bahasa sendiri (tanpa kwargs). Keluaran = objek Hypothesis (.text) atau str.
RESUME: baris yang sudah ada di --out dilewati (kunci id). DENYUT: cetak progres tiap 25 klip.
Pakai: dekode_nemo.py --model nvidia/canary-1b-v2 --dev $LIT_DATA/dev.jsonl --out hyp.jsonl [--src-lang es] [--batch 8] [--limit N]"""
import argparse, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--dev', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--src-lang', default='')
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()

import torch
from nemo.collections.asr.models import ASRModel

rows = [json.loads(l) for l in open(a.dev, encoding='utf-8') if l.strip()]
if a.limit:
    rows = rows[:a.limit]
sudah = set()
if os.path.exists(a.out):
    for l in open(a.out, encoding='utf-8'):
        if l.strip():
            sudah.add(json.loads(l)['id'])
sisa = [r for r in rows if r['id'] not in sudah]
print(f'klip {len(rows)} · sudah {len(sudah)} · sisa {len(sisa)}', flush=True)
if not sisa:
    sys.exit(0)

t0 = time.time()
m = ASRModel.restore_from(a.model, map_location='cuda') if a.model.endswith('.nemo') else ASRModel.from_pretrained(a.model, map_location='cuda')
m.eval()
print(f'model dimuat {time.time() - t0:.0f} dtk', flush=True)

kw = {'batch_size': a.batch}
if a.src_lang:
    kw.update({'source_lang': a.src_lang, 'target_lang': a.src_lang, 'pnc': 'yes'})

f = open(a.out, 'a', encoding='utf-8')
t0 = time.time()
done = 0
for i in range(0, len(sisa), a.batch):
    blok = sisa[i:i + a.batch]
    try:
        hyp = m.transcribe([r['audio'] for r in blok], **kw)
    except TypeError as e:
        # kwargs khusus Canary tak dikenali model ini — dicatat NYARING, bukan fallback senyap
        print(f'PERINGATAN kwargs ditolak ({e}); ulangi tanpa kwargs bahasa', flush=True)
        kw = {'batch_size': a.batch}
        hyp = m.transcribe([r['audio'] for r in blok], **kw)
    if isinstance(hyp, tuple):
        hyp = hyp[0]
    assert len(hyp) == len(blok), (len(hyp), len(blok))
    for r, h in zip(blok, hyp):
        teks = h if isinstance(h, str) else getattr(h, 'text', '')
        f.write(json.dumps({'id': r['id'], 'text': teks or ''}) + '\n')
    f.flush()
    done += len(blok)
    if done % 25 < a.batch:
        print(f'  denyut {done}/{len(sisa)} · {(time.time() - t0) / max(done, 1):.2f} dtk/klip', flush=True)
f.close()
n = sum(1 for l in open(a.out, encoding='utf-8') if l.strip())
print(f'SELESAI baris={n} laju={(time.time() - t0) / max(done, 1):.2f} dtk/klip', flush=True)
