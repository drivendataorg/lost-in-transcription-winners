#!/usr/bin/env python3
"""KONVERSI checkpoint Cohere-FT (transformers 5.8.1 native, fp32, kunci 'model.*') → FORMAT RESMI CohereLabs (bf16, kunci tanpa 'model.', + buffer pra-pemroses
preprocessor.featurizer.{fb,window} dari bobot RESMI — tak dilatih) supaya dimuat vLLM 0.23 (cohere_asr.py: load_weights mengharapkan nama resmi) persis spt model resmi.
GERBANG: himpunan kunci == resmi · bentuk sama · tensor non-float (I64) disalin apa adanya. Berkas non-bobot = salinan repo RESMI (config/kode remote/tokenizer).
Pakai: konversi_cohere.py <ft_model.safetensors> <dir_resmi> <dir_keluar>"""
import os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
ft, dr, do = sys.argv[1:4]
F = load_file(ft); os.makedirs(do, exist_ok=True)
with safe_open(os.path.join(dr, 'model.safetensors'), 'pt') as h:
    OK = list(h.keys()); OS = {k: tuple(h.get_slice(k).get_shape()) for k in OK}; OD = {k: str(h.get_slice(k).get_dtype()) for k in OK}
    tambah = {k: h.get_tensor(k) for k in OK if k.startswith('preprocessor.featurizer.')}
N = {}
for k, v in F.items():
    k2 = k[6:] if k.startswith('model.') else k
    N[k2] = v.to(torch.bfloat16) if v.is_floating_point() and OD.get(k2, '').upper().startswith('BF16') else v
for k, v in tambah.items():
    if k not in N: N[k] = v
hilang = sorted(set(OK) - set(N)); lebih = sorted(set(N) - set(OK)); beda = [k for k in OK if k in N and tuple(N[k].shape) != OS[k]]
print(f'KONVERSI kunci {len(N)} (resmi {len(OK)}) · hilang {len(hilang)} {hilang[:3]} · lebih {len(lebih)} {lebih[:3]} · bentuk beda {len(beda)} {beda[:3]} · buffer resmi {sorted(tambah)}')
assert not hilang and not lebih and not beda, 'kunci/bentuk tak cocok dgn resmi'
save_file({k: N[k].contiguous() for k in OK}, os.path.join(do, 'model.safetensors'), metadata={'format': 'pt'})
for f in os.listdir(dr):
    p = os.path.join(dr, f)
    if os.path.isfile(p) and f != 'model.safetensors' and not f.startswith('.'): shutil.copy2(p, os.path.join(do, f))
print(f'KONVERSI-OK {sum(os.path.getsize(os.path.join(do, f)) for f in os.listdir(do)) / 1e9:.2f} GB → {do}')
