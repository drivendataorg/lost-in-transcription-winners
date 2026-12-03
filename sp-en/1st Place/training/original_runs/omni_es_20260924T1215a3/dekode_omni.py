#!/usr/bin/env python3
"""Dekode dev es-en dengan Qwen3-Omni-30B (thinker) + adapter LoRA opsional → TSV (nama\\tteks). HANYA statistik ke stdout.
DOKCEK: alur processor/generate disalin dari `lomba-transkripsi/v2/jobs/uji_omni30.py` (yang sendiri menyalin kartu HF
  Qwen3-Omni-30B-A3B-Instruct) — apply_chat_template → audio array 16 kHz → processor(text=, audio=, use_audio_in_video=False)
  → model.generate(..., return_audio=False, thinker_return_dict_in_generate=True) → batch_decode dgn slice panjang prompt.
  `enable_audio_output=False` (docs HF qwen3_omni_moe). Adapter dipasang ke model PENUH bila kuncinya berawalan 'thinker.',
  selain itu ke `model.thinker` — dibaca dari kunci safetensors, BUKAN ditebak (pelajaran jv 13 Sep).
  attn_implementation=flash_attention_2 (aturan keras user; wheel prebuilt).
RESUME per klip (berkas keluaran dibaca ulang). DENYUT tiap batch.
Pakai: dekode_omni.py --model <dir> --wav <dir> --out <tsv> [--adapter <dir>] [--batch 2] [--maxnew 448] [--limit N]"""
import argparse
import os
import time

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--wav', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--adapter', default='')
ap.add_argument('--batch', type=int, default=2)
ap.add_argument('--maxnew', type=int, default=448)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--attn', default='flash_attention_2')
# 23 Sep (ronde-2 lengan B): implementasi experts disamakan dgn saat latih, meniru uji_omni30 jv, bila kosong: bawaan ronde-1
ap.add_argument('--experts', default='')
a = ap.parse_args()

SYSMSG = 'You are a speech recognition system.'
INSTR = ('Transcribe this speech exactly as spoken. The speakers mix Spanish and English within the same sentence; '
         'keep every word in the language it was spoken and do not translate. Output only the transcript, nothing else.')

import soundfile as sf                                   # noqa: E402
import torch                                             # noqa: E402
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor   # noqa: E402


def log(*x):
    print(f'[{time.strftime("%H:%M:%S")}]', *x, flush=True)


files = sorted(f for f in os.listdir(a.wav) if f.endswith('.wav'))
if a.limit:
    files = files[:a.limit]
sudah = set()
if os.path.exists(a.out):
    sudah = {l.split('\t')[0] for l in open(a.out, encoding='utf-8') if l.strip()}
sisa = [f for f in files if f not in sudah]
log(f'klip {len(files)} · sudah {len(sudah)} · sisa {len(sisa)} · adapter={"ya" if a.adapter else "tidak"}')
if not sisa:
    log('SELESAI (tak ada sisa)')
    raise SystemExit(0)
assert torch.cuda.is_available(), 'CUDA tidak tersedia'

t0 = time.time()
processor = Qwen3OmniMoeProcessor.from_pretrained(a.model)
kw = dict(dtype=torch.bfloat16, device_map='cuda', enable_audio_output=False, attn_implementation=a.attn)
if a.experts:
    kw['experts_implementation'] = a.experts
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(a.model, **kw).eval()
log(f'model dimuat {time.time() - t0:.0f} dtk')
if a.adapter:
    from peft import PeftModel
    from safetensors import safe_open
    fsa = os.path.join(a.adapter, 'adapter_model.safetensors')
    with safe_open(fsa, framework='pt') as fh:
        kunci = list(fh.keys())[:50]
    if any('.thinker.' in k for k in kunci):
        pm = PeftModel.from_pretrained(model, a.adapter)
        model = pm.merge_and_unload()
        tempat = 'model penuh (kunci berawalan thinker)'
    else:
        pm = PeftModel.from_pretrained(model.thinker, a.adapter)
        model.thinker = pm.merge_and_unload()
        tempat = 'thinker'
    log(f'adapter digabung ke {tempat}')

conv = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSMSG}]},
        {'role': 'user', 'content': [{'type': 'audio', 'audio': 'x.wav'}, {'type': 'text', 'text': INSTR}]}]
prompt = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)

t0 = time.time()
n = 0
with open(a.out, 'a', encoding='utf-8') as fo:
    for i in range(0, len(sisa), a.batch):
        seg = sisa[i:i + a.batch]
        audios = []
        for f in seg:
            y, sr = sf.read(os.path.join(a.wav, f), dtype='float32')
            assert sr == 16000, f'sr {sr} != 16000: {f}'
            audios.append(y.mean(axis=1) if y.ndim > 1 else y)
        # 23 Sep (run 1511om GAGAL di sini): audio tower Omni TIDAK mengecast input_features → conv2d menerima float32
        # sementara bias bf16 ⇒ "Input type (float) and bias type (c10::BFloat16) should be the same".
        # Jebakan ini tercatat di CLAUDE.md §7c dan ditangani jv dgn `.to(model.device).to(model.dtype)` (uji_omni30.py:126).
        inputs = processor(text=[prompt] * len(seg), audio=audios, return_tensors='pt',
                           padding=True, use_audio_in_video=False).to(model.device).to(model.dtype)
        with torch.no_grad():
            g = model.generate(**inputs, max_new_tokens=a.maxnew, do_sample=False,
                               return_audio=False, thinker_return_dict_in_generate=True)
        seq = g.sequences if hasattr(g, 'sequences') else g
        hyps = processor.batch_decode(seq[:, inputs['input_ids'].shape[1]:],
                                      skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for f, h in zip(seg, hyps):
            fo.write(f'{f}\t{h.replace(chr(10), " ").replace(chr(9), " ").strip()}\n')
        fo.flush()
        n += len(seg)
        if (i // max(a.batch, 1)) % 5 == 0:
            log(f'DENYUT {n}/{len(sisa)} klip ({time.time() - t0:.0f}s · {(time.time() - t0) / max(n, 1):.2f} dtk/klip)')
tot = sum(1 for l in open(a.out, encoding='utf-8') if l.strip())
assert tot == len(files), f'baris {tot} != {len(files)}'
log(f'SELESAI klip={tot} laju={(time.time() - t0) / max(n, 1):.2f} dtk/klip → {a.out}')
