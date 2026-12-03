#!/usr/bin/env python3
"""DEKODE NEMOTRON 3.5 ASR (ZS) — nvidia/nemotron-3.5-asr-streaming-0.6b lewat transformers ≥5.13 (AutoModelForRNNT, kode model card HF 28 Sep):
processor(audio, sampling_rate, language=LANG) → model.generate(return_dict_in_generate=True) → processor.decode(sequences, skip_special_tokens=True).
Batch 1 (klip dev s/d lengan ±6 mnt). HANYA statistik ke stdout; hyp ke jsonl. RESUME per id.
Pakai: dekode_nemotron.py --daftar a.jsonl --keluar hyp.jsonl [--lang auto]"""
import argparse, json, os, time
import soundfile as sf, torch
ap = argparse.ArgumentParser(); ap.add_argument('--daftar', required=True); ap.add_argument('--keluar', required=True)
ap.add_argument('--lang', default='auto'); ap.add_argument('--model', default='nvidia/nemotron-3.5-asr-streaming-0.6b'); a = ap.parse_args()
from transformers import AutoModelForRNNT, AutoProcessor
import transformers
t0 = time.time(); proc = AutoProcessor.from_pretrained(a.model); m = AutoModelForRNNT.from_pretrained(a.model, device_map='cuda').eval()
sr0 = proc.feature_extractor.sampling_rate; assert sr0 == 16000, sr0
print(f'transformers {transformers.__version__} · model dimuat {time.time()-t0:.0f} dtk · dtype {m.dtype} · lang {a.lang}', flush=True)
rows = [json.loads(l) for l in open(a.daftar, encoding='utf-8') if l.strip()]
sudah = {json.loads(l)['id'] for l in open(a.keluar, encoding='utf-8')} if os.path.exists(a.keluar) else set()
t0 = time.time(); dur = 0.0; n = 0
with open(a.keluar, 'a', encoding='utf-8') as fo, torch.no_grad():
    for r in rows:
        if r['id'] in sudah: continue
        y, sr = sf.read(r['audio'], dtype='float32'); y = y.mean(1) if y.ndim > 1 else y; assert sr == 16000; dur += len(y) / sr
        x = proc(y, sampling_rate=sr0, language=a.lang); x = x.to(m.device, dtype=m.dtype)
        out = m.generate(**x, return_dict_in_generate=True)
        t = proc.decode(out.sequences, skip_special_tokens=True); t = t[0] if isinstance(t, list) else t
        fo.write(json.dumps({'id': r['id'], 'text': t or ''}, ensure_ascii=False) + '\n'); fo.flush(); n += 1
        if n % 25 == 0: print(f'  denyut {n}/{len(rows)-len(sudah)}', flush=True)
print(f'SELESAI {a.daftar}: {n} klip · audio {dur/60:.1f} mnt dlm {time.time()-t0:.0f} dtk', flush=True)
