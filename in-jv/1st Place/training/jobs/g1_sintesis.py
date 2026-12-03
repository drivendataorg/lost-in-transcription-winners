#!/usr/bin/env python3
"""Sintesis paket sidang G1: tiap kalimat → wav 'base' (VoxCPM2 polos) + 'lora' (adapter jv).
Format nama: s{NN}_{jenis}_{varian}.wav — jenis dari prefiks baris (C=campur, J=jv murni)."""
import argparse, os
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True)
ap.add_argument('--lora', required=True)
ap.add_argument('--kalimat', required=True)
ap.add_argument('--keluar', required=True)
a = ap.parse_args()
os.makedirs(a.keluar, exist_ok=True)

kalimat = []
for l in open(a.kalimat, encoding='utf-8'):
    l = l.strip()
    if l and '\t' in l:
        jenis, teks = l.split('\t', 1)
        kalimat.append((jenis.strip(), teks.strip()))
print('kalimat:', len(kalimat), flush=True)

from voxcpm import VoxCPM

def render(model, tag):
    for i, (jenis, teks) in enumerate(kalimat):
        wav = model.generate(text=teks)
        sr = 48000   # keluaran VoxCPM2 = 48k (bug 3 Sep: fallback 16000 → putar 3x lambat)
        sf.write(f'{a.keluar}/s{i:02d}_{jenis}_{tag}.wav', wav, int(sr))
        print(f'{tag} {i+1}/{len(kalimat)}', flush=True)

m = VoxCPM.from_pretrained(a.base, load_denoiser=False)   # zipenhancer modelscope.cn macet dari Iowa; tak dibutuhkan (tanpa prompt)
render(m, 'base')
del m
import torch, gc
gc.collect(); torch.cuda.empty_cache()
m = VoxCPM.from_pretrained(a.base, load_denoiser=False, lora_weights_path=a.lora)
render(m, 'lora')
print('SINTESIS-SELESAI', flush=True)
