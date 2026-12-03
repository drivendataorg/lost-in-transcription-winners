#!/usr/bin/env python3
"""80_soup_lora_cat.py — UNIFORM SOUP adapter LoRA Omni lewat CAT: satu adapter rank n·r yang ΔW-nya = rata-rata ΔW semua bahan.

Best practice (17 Sep, riset): LoRA Soups (arXiv 2410.13025) — gabung LINEAR A & B memunculkan cross-terms dan kalah ±43 % dari CAT
(Σ α_i·B_i·A_i). CAT dgn α_i = 1/n ≡ rata-rata model tergabung (Model Soups, uniform). Rata-rata A dan B terpisah TIDAK setara:
mean(B)·mean(A) ≠ mean(B·A), apalagi benih berbeda → inisialisasi A berbeda.
Konstruksi: A_cat = concat_i(A_i) [dim 0, rank]; B_cat = concat_i(w_i·B_i) [dim 1]; rank baru R = Σ r_i; alpha baru = scale·R sehingga
scaling α/R SAMA dgn bahan (semua bahan wajib punya r & α sama). Maka scale·B_cat·A_cat = Σ w_i·scale·B_i·A_i  (terbukti di gerbang numerik).
GERBANG (gagal-nyaring): semua bahan punya himpunan kunci, r, α, target_modules identik; use_rslora mati; di 8 modul acak
||ΔW_soup − mean ΔW_i|| / ||mean ΔW_i|| < 1e-5.
Pakai: latih/80_soup_lora_cat.py --out DIR ADAPTER_DIR1 ADAPTER_DIR2 ...   (tiap dir berisi adapter_config.json + adapter_model.safetensors)
"""
import argparse, json, random, shutil
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('bahan', nargs='+')
a = ap.parse_args(); n = len(a.bahan); assert n >= 2, 'soup butuh ≥2 bahan'
cfg = [json.load(open(Path(d) / 'adapter_config.json')) for d in a.bahan]
T = [load_file(str(Path(d) / 'adapter_model.safetensors')) for d in a.bahan]
r, al = cfg[0]['r'], cfg[0]['lora_alpha']
for i, c in enumerate(cfg):
    assert c['r'] == r and c['lora_alpha'] == al, f'bahan {i}: r/alpha beda ({c["r"]},{c["lora_alpha"]}) vs ({r},{al})'
    assert not c.get('use_rslora'), f'bahan {i}: use_rslora aktif → rumus scaling beda'
    assert not c.get('rank_pattern') and not c.get('alpha_pattern'), f'bahan {i}: rank/alpha_pattern tak didukung (r per modul beda)'
    assert not c.get('use_dora'), f'bahan {i}: DoRA bukan ΔW=B·A murni'
    assert sorted(map(str, c.get('target_modules') or [])) == sorted(map(str, cfg[0].get('target_modules') or [])) or c.get('target_modules') == cfg[0].get('target_modules'), f'bahan {i}: target beda'
    assert set(T[i]) == set(T[0]), f'bahan {i}: himpunan kunci beda ({len(set(T[i]) ^ set(T[0]))} selisih)'
scale = al / r; R = r * n; w = 1.0 / n
kunciA = sorted(k for k in T[0] if 'lora_A' in k)
print(f'bahan {n} · r {r} α {al} (scaling {scale}) · modul LoRA {len(kunciA)} · rank soup {R}')
out = {}
for kA in kunciA:
    kB = kA.replace('lora_A', 'lora_B'); assert kB in T[0], kB
    out[kA] = torch.cat([t[kA].float() for t in T], dim=0).contiguous()
    out[kB] = torch.cat([w * t[kB].float() for t in T], dim=1).contiguous()
lain = [k for k in T[0] if 'lora_A' not in k and 'lora_B' not in k]
assert not lain, f'kunci non-LoRA tak didukung (mis. modules_to_save): {lain[:3]}'
# --- gerbang numerik ---
random.seed(0); cek = random.sample(kunciA, min(8, len(kunciA))); maks = 0.0
for kA in cek:
    kB = kA.replace('lora_A', 'lora_B')
    rata = sum(scale * t[kB].float() @ t[kA].float() for t in T) / n
    soup = scale * out[kB] @ out[kA]
    rel = ((soup - rata).norm() / rata.norm().clamp_min(1e-12)).item(); maks = max(maks, rel)
print(f'gerbang numerik: galat relatif maks {maks:.2e} di {len(cek)} modul')
assert maks < 1e-5, 'soup TIDAK setara rata-rata ΔW'
dt = next(iter(T[0].values())).dtype
Path(a.out).mkdir(parents=True, exist_ok=True)
save_file({k: v.to(dt) for k, v in out.items()}, str(Path(a.out) / 'adapter_model.safetensors'))
c = dict(cfg[0]); c['r'] = R; c['lora_alpha'] = scale * R
json.dump(c, open(Path(a.out) / 'adapter_config.json', 'w'), indent=1)
json.dump({'metode': 'uniform soup via CAT (ΔW rata-rata)', 'bahan': a.bahan, 'bobot': [w] * n, 'r_bahan': r, 'alpha_bahan': al,
           'rank_soup': R, 'alpha_soup': scale * R, 'galat_relatif_maks': maks}, open(Path(a.out) / 'soup_info.json', 'w'), indent=1)
print('SOUP-OK', a.out)
