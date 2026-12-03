#!/usr/bin/env python3
"""meralion_zeroshot.py — ukur MERaLiON-2 (encoder Whisper-large-v3 + decoder Gemma-2) ZERO-SHOT di dev 372, calon anggota ROVER keluarga lain.

Latar (17 Sep): Whisper-FT sbg anggota ROVER memberi sinyal nyata (4/4 penutur membaik) tapi GUGUR karena rapuh — ia lemah (0,2860).
Butuh anggota keluarga-lain yang KUAT. SEA-SpeechBench (arXiv 2609.09672, Tabel 6) Indonesia zero-shot: Qwen3-Omni 0,05 · MERaLiON-2-10B 0,09 ·
MERaLiON-2-3B 0,11 (Jawa TIDAK diuji). Lisensi MERaLiON Public License v3 (dibaca dari PDF): izinkan "sublicense, and/or sell copies",
tanpa klausul non-komersial; syarat notice + Gemma Terms + tak dikombinasi dgn sumber tak-kompatibel (dicek ulang vs ceklis klaim sebelum kirim).
Model TAK PERNAH melihat dev kita → angka ini BERSIH. Dijalankan dgn transformers 4.57.6 (versi juri; kartu model minta 4.50.1) → sekaligus gerbang kompat.
Pemakaian = contoh resmi kartu model (prompt template + "Please transcribe this speech.", 16 kHz, maks 30 dtk) → audio dipotong ≤28 dtk dgn
lib_segmen yang SAMA dgn v13, transkrip potongan digabung. Greedy, batch 1 (setia contoh; laju = batas bawah).
ATURAN KEPUTUSAN (ditulis sebelum hasil; WER dgn normalisasi v13 kata()): ≤0,22 → LANJUT-ROVER · 0,22–0,28 → KANDIDAT-FT · >0,28 → TUTUP.
Pakai: meralion_zeroshot.py --model MERaLiON/MERaLiON-2-3B --dev dev_all.jsonl --wav $LIT_DATA/wav/dev --out DIR [--limit N]
"""
import argparse, json, os, re, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True); ap.add_argument('--dev', required=True); ap.add_argument('--wav', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True); T0 = time.time()
def log(*x): print(f'[{time.time()-T0:7.1f}s]', *x, flush=True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'latih'))
from lib_segmen import segmen as potong
src = open(HERE / 'main_v13.py', encoding='utf-8').read().split('\n')
ns = {'re': re, 'os': os}; exec("RUN = 6\nCAP = 4.0\nP_Q = 0.31\n", ns); exec('\n'.join(src[131:240]), ns)
kata, lev, normalize_text = ns['kata'], ns['lev'], ns['normalize_text']

import torch, soundfile as sf, transformers
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
log(f'transformers {transformers.__version__} · torch {torch.__version__} · GPU {torch.cuda.get_device_name(0)}')

dev = [json.loads(l) for l in open(a.dev, encoding='utf-8')]
if a.limit: dev = dev[:a.limit]
t = time.time()
proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
# TAMBAL-KOMPAT #1 (17 Sep, insiden 0930mz): di transformers 4.57.6 (versi juri) kode kustom (ditulis utk 4.50.1) gagal:
#   AttributeError: 'MERaLiON2ForConditionalGeneration' object has no attribute '_supports_sdpa'. Batas yg DITETAPKAN sebelum menambal:
#   maksimal 2 tambalan kompat; galat versi ke-3 → MERaLiON DITUTUP (tumpukan tambalan terlalu rapuh utk juri). Tambalan ini deterministik
#   & tercatat (bukan fallback): kelas dimuat eksplisit, atribut kapabilitas atensi yang HILANG diisi False, atensi 'eager' (pasti didukung).
from transformers import AutoConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module
_cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
_ref = _cfg.auto_map['AutoModelForSpeechSeq2Seq']
_cls = get_class_from_dynamic_module(_ref, a.model)
for _atr in ('_supports_sdpa', '_supports_flash_attn', '_supports_flash_attn_2', '_supports_flex_attn'):
    if not hasattr(_cls, _atr):
        setattr(_cls, _atr, False); print(f'TAMBAL-KOMPAT {_cls.__name__}.{_atr}=False', flush=True)
model = _cls.from_pretrained(a.model, use_safetensors=True, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation='eager').to('cuda').eval()
log(f'model dimuat {a.model} ({time.time()-t:.0f}s) · VRAM {torch.cuda.memory_allocated()/2**30:.1f} GiB')
print('GERBANG-KOMPAT OK (kode kustom dimuat di transformers', transformers.__version__, ')', flush=True)

TPL = "Instruction: {query} \nFollow the text instruction based on the following audio: <SpeechHere>"
chat = proc.tokenizer.apply_chat_template(conversation=[[{"role": "user", "content": TPL.format(query="Please transcribe this speech.")}]],
                                          tokenize=False, add_generation_prompt=True)
import inspect
KW = 'audios' if 'audios' in inspect.signature(proc.__call__).parameters else 'audio'
log(f'argumen audio processor: {KW}')

hyp = open(OUT / 'hyp.jsonl', 'w', encoding='utf-8'); n_seg = 0; t_gen = 0.0; E = 0; N = 0; kosong = 0
for k, d in enumerate(dev):
    y, sr = sf.read(os.path.join(a.wav, d['id'] + '.wav'), dtype='float32'); assert sr == 16000
    if y.ndim > 1: y = y.mean(axis=1)
    teks = []
    for s in potong(y, sr, maks=28.0):
        inputs = proc(text=chat, **{KW: [s]})
        inputs = {kk: (v.to('cuda') if hasattr(v, 'to') else v) for kk, v in inputs.items()}
        for kk, v in inputs.items():
            if hasattr(v, 'dtype') and v.dtype in (torch.float32, torch.float64): inputs[kk] = v.to(torch.bfloat16)
        tg = time.time()
        with torch.no_grad(): o = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        t_gen += time.time() - tg; n_seg += 1
        teks.append(proc.batch_decode(o[:, inputs['input_ids'].size(1):], skip_special_tokens=True)[0].replace('\n', ' ').strip())
    h = ' '.join(x for x in teks if x); kosong += not h
    hyp.write(json.dumps({'id': d['id'], 'text': h}, ensure_ascii=False) + '\n')
    R = normalize_text(d['ref']).split(); E += lev(kata(h), R); N += len(R)
    if (k + 1) % 50 == 0 or k + 1 == len(dev):
        log(f'DENYUT {k+1}/{len(dev)} klip · WER berjalan {E/max(N,1):.4f} · {t_gen/max(n_seg,1):.2f} dtk/potongan')
hyp.close()
w = E / max(N, 1)
vonis = 'LANJUT-ROVER' if w <= 0.22 else ('KANDIDAT-FT' if w <= 0.28 else 'TUTUP')
hasil = {'model': a.model, 'n': len(dev), 'wer_v13norm': round(w, 4), 'kosong': kosong, 'potongan': n_seg,
         'dtk_per_potongan': round(t_gen / max(n_seg, 1), 3), 'vram_puncak_gib': round(torch.cuda.max_memory_allocated() / 2**30, 1),
         'transformers': transformers.__version__, 'vonis': vonis}
json.dump(hasil, open(OUT / 'hasil.json', 'w'), indent=1)
print('HASIL', json.dumps(hasil), flush=True)
