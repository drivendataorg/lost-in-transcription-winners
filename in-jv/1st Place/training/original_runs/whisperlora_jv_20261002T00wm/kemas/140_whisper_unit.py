#!/usr/bin/env python3
"""140_whisper_unit.py — dump Whisper (HF) PER UNIT ≤28 dtk (lib_segmen = pemotong paket) utk evaluator 128 sbg anggota 'oa'-style (29 Sep 2026; tuas W,
audit vonis §4.3: vonis W7b 17 Sep diukur dgn 37 klip >30 dtk TERPOTONG ke 30 dtk pertama). Tiap unit didekode terpisah (≤28 dtk → satu jendela, tanpa long-form).
Dekode = 67_whisper_ft.py eval PERSIS: WhisperProcessor(language, task='transcribe'), generate(language, task='transcribe', num_beams=1, max_new_tokens), forced_decoder_ids None.
CHECKPOINT PER BATCH (aturan user: spot wajib checkpoint): parts_<nama>.jsonl (flush+fsync); resume melewati unit yang sudah ada; baris terpotong dibuang.
Keluaran: <out>/<nama>.jsonl {id, u: [teks per unit]} urut ids. Pakai: 140_whisper_unit.py --clips DIR --ids ids.txt --model DIR --out DIR --lib DIR --nama w7b [--lang id] [--bs 16] [--limit n]"""
import argparse, json, os, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--clips', required=True); ap.add_argument('--ids', required=True); ap.add_argument('--model', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--lib', required=True); ap.add_argument('--nama', required=True); ap.add_argument('--lang', default='id'); ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--segmen', type=float, default=28.0); ap.add_argument('--maxnew', type=int, default=440)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, a.lib); from lib_segmen import segmen as potong
import librosa, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
def log(*x): print(*x, flush=True)
dev = 'cuda'; assert torch.cuda.is_available(), 'GPU wajib'
proc = WhisperProcessor.from_pretrained(a.model, language=a.lang, task='transcribe'); proc.tokenizer.set_prefix_tokens(language=a.lang, task='transcribe')
kw = dict(dtype=torch.bfloat16)
try:
    import flash_attn; kw['attn_implementation'] = 'flash_attention_2'; log('flash_attn', flash_attn.__version__)
except Exception as e: log(f'PERINGATAN: flash_attn tak tersedia ({e}) → sdpa (dicetak, bukan senyap)'); kw['attn_implementation'] = 'sdpa'
model = WhisperForConditionalGeneration.from_pretrained(a.model, **kw).to(dev).eval()
model.generation_config.language = a.lang; model.generation_config.task = 'transcribe'; model.generation_config.forced_decoder_ids = None
model.config.forced_decoder_ids = None; model.config.suppress_tokens = []
ids = [l.strip() for l in open(a.ids) if l.strip()][: a.limit or None]
U = []
for i in ids:
    y, _ = librosa.load(os.path.join(a.clips, i + '.mp3'), sr=16000, mono=True); y = y.astype(np.float32)
    for ui, s in enumerate(potong(y, 16000, maks=a.segmen)): U.append((i, ui, s))
log(f'klip {len(ids)} · unit {len(U)} · model {a.model} · lang {a.lang} · attn {kw["attn_implementation"]}')
PARTS = os.path.join(a.out, f'parts_{a.nama}.jsonl'); kunci = lambda j: f'{U[j][0]}#{U[j][1]}'; G = {}
if os.path.exists(PARTS):
    for l in open(PARTS, encoding='utf-8'):
        try: d = json.loads(l)
        except json.JSONDecodeError: continue
        G[d['k']] = d['t']
    with open(PARTS + '.tmp', 'w', encoding='utf-8') as ft:
        for k in G: ft.write(json.dumps({'k': k, 't': G[k]}, ensure_ascii=False) + '\n')
    os.replace(PARTS + '.tmp', PARTS); log(f'RESUME parts: {len(G)} unit sudah ada dari {len(U)}')
fp = open(PARTS, 'a', encoding='utf-8'); urut = sorted(range(len(U)), key=lambda j: len(U[j][2])); t0 = time.time()
with torch.inference_mode():
    for b0 in range(0, len(urut), a.bs):
        blok = [j for j in urut[b0:b0 + a.bs] if kunci(j) not in G]
        if not blok: continue
        feat = proc([U[j][2] for j in blok], sampling_rate=16000, return_tensors='pt').input_features.to(dev).to(model.dtype)
        g = model.generate(feat, language=a.lang, task='transcribe', num_beams=1, max_new_tokens=a.maxnew)
        tx = proc.batch_decode(g, skip_special_tokens=True)
        for j, t in zip(blok, tx):
            G[kunci(j)] = ' '.join(t.split()); fp.write(json.dumps({'k': kunci(j), 't': G[kunci(j)]}, ensure_ascii=False) + '\n')
        fp.flush(); os.fsync(fp.fileno())
        if (b0 // a.bs) % 5 == 0: log(f'DENYUT {min(b0 + a.bs, len(U))}/{len(U)} unit ({time.time()-t0:.0f}s)')
fp.close()
with open(os.path.join(a.out, f'{a.nama}.jsonl'), 'w', encoding='utf-8') as fo:
    for i in ids:
        nu = sum(1 for (k, _, _) in U if k == i); fo.write(json.dumps({'id': i, 'u': [G[f'{i}#{u}'] for u in range(nu)]}, ensure_ascii=False) + '\n')
kosong = sum(1 for v in G.values() if not v)
log(f'SELESAI nama={a.nama} klip={len(ids)} unit={len(U)} kosong={kosong} detik={time.time()-t0:.0f} contoh={G[kunci(urut[-1])][:80]!r}')
