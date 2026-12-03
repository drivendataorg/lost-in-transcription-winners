#!/usr/bin/env python3
"""82_soup_lora_cat_experts.py — UNIFORM SOUP adapter LoRA Omni (atensi + audio_tower + EXPERTS ParamWrapper) lewat CAT (29 Sep 2026; audit vonis §4.1).
Perluasan 80_soup_lora_cat.py utk adapter resep inti B (r 64 α 128 pada q/k/v/o + experts r 8 α 16 via target_parameters, tensor fused
lora_A (E·r, in) / lora_B (out, E·r)). Konstruksi CAT: ΔW_soup = Σ_i w_i·scale·B_i·A_i, w_i = 1/n; rank baru = n·r per modul, alpha baru = scale·n·r
(scaling tetap). Untuk tensor experts sumbu fused E·r harus di-CAT PER EXPERT: tata letaknya (expert-major e·r+j · rank-major j·E+e · atau matriks
bersama tanpa expert) DITENTUKAN EMPIRIS di peft yang terpasang (uji modul kecil: param 3D dibungkus LoraConfig(target_parameters), merge_and_unload,
Δ dibandingkan dgn 3 hipotesis; wajib tepat satu yang cocok < 1e-5). Lalu gerbang numerik pada tensor nyata: di 8 modul atensi + 8 tensor experts acak
||ΔW_soup − mean ΔW_i|| / ||mean ΔW_i|| < 1e-5 (per expert utk experts).
Pakai: 82_soup_lora_cat_experts.py --out DIR ADAPTER_DIR1 ADAPTER_DIR2 ...  (tiap dir: adapter_config.json + adapter_model.safetensors). Cetak SOUP-OK DIR."""
import argparse, json, random, re, sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('bahan', nargs='+')
a = ap.parse_args(); n = len(a.bahan); assert n >= 2, 'soup butuh ≥2 bahan'
cfg = [json.load(open(Path(d) / 'adapter_config.json')) for d in a.bahan]
c0 = cfg[0]
for i, c in enumerate(cfg):
    for k in ('r', 'lora_alpha', 'rank_pattern', 'alpha_pattern', 'use_rslora', 'use_dora', 'lora_dropout'):
        assert c.get(k) == c0.get(k), f'bahan {i}: {k} beda: {c.get(k)} vs {c0.get(k)}'
    # 29 Sep (soup-6 FAIL 19s6): target_parameters disimpan peft dari SET → urutan daftar acak antar-run (F3: [down, gate_up]); penamaan kunci/nesting TIDAK ikut urutan itu
    #   (header F3 = B: experts.lora_A (1024,768), base_layer.lora_A (1024,2048)) → bandingkan sbg himpunan + wajibkan BENTUK per kunci identik (di bawah).
    assert sorted(c.get('target_parameters') or []) == sorted(c0.get('target_parameters') or []), f'bahan {i}: target_parameters beda: {c.get("target_parameters")} vs {c0.get("target_parameters")}'
    assert sorted(map(str, c.get('target_modules') or [])) == sorted(map(str, c0.get('target_modules') or [])), f'bahan {i}: target_modules beda'
    assert not c.get('use_rslora') and not c.get('use_dora'), f'bahan {i}: rslora/dora tak didukung'
T = [load_file(str(Path(d) / 'adapter_model.safetensors')) for d in a.bahan]
for i in range(1, n): assert set(T[i]) == set(T[0]), f'bahan {i}: himpunan kunci beda ({len(set(T[i]) ^ set(T[0]))} selisih)'
for i in range(1, n):
    beda = [k for k in T[0] if tuple(T[i][k].shape) != tuple(T[0][k].shape)]; assert not beda, f'bahan {i}: bentuk tensor beda di {len(beda)} kunci, mis. {beda[:2]}'
RP = c0.get('rank_pattern') or {}; AP = c0.get('alpha_pattern') or {}
def r_alpha(kA):
    """rank & alpha yang peft pakai utk modul ini (rank_pattern/alpha_pattern regex pada nama modul, spt peft)."""
    nm = kA.replace('.lora_A.weight', '')
    r, al = c0['r'], c0['lora_alpha']
    for pat, v in RP.items():
        if re.search(pat, nm): r = v
    for pat, v in AP.items():
        if re.search(pat, nm): al = v
    return r, al
kunciA = sorted(k for k in T[0] if 'lora_A' in k)
lain = [k for k in T[0] if 'lora_A' not in k and 'lora_B' not in k]; assert not lain, f'kunci non-LoRA tak didukung: {lain[:3]}'
is_exp = lambda kA: bool(c0.get('target_parameters')) and 'experts' in kA
n_exp_keys = sum(is_exp(k) for k in kunciA)
print(f'bahan {n} · r {c0["r"]} α {c0["lora_alpha"]} · rank_pattern {RP} · modul LoRA {len(kunciA)} (experts {n_exp_keys})', flush=True)

# ---------- uji tata letak sumbu fused E·r pada peft yang terpasang ----------
LAYOUT = None
if n_exp_keys:
    import torch.nn as nn
    from peft import LoraConfig, get_peft_model
    import peft
    torch.manual_seed(0); E, OUT_, IN_, r_t = 4, 6, 5, 2
    class Exp(nn.Module):
        def __init__(s): super().__init__(); s.gate_up_proj = nn.Parameter(torch.randn(E, OUT_, IN_))
        def forward(s, x): return x
    class M(nn.Module):
        def __init__(s): super().__init__(); s.experts = Exp()
        def forward(s, x): return s.experts(x)
    m = M(); base = m.experts.gate_up_proj.detach().clone()
    pm = get_peft_model(m, LoraConfig(r=r_t, lora_alpha=2 * r_t, lora_dropout=0.0, target_parameters=['experts.gate_up_proj']))
    sd = {k: v for k, v in pm.state_dict().items() if 'lora_' in k}
    kA_t = [k for k in sd if 'lora_A' in k]; kB_t = [k for k in sd if 'lora_B' in k]; assert len(kA_t) == 1 and len(kB_t) == 1, list(sd)
    A_t, B_t = sd[kA_t[0]], sd[kB_t[0]]
    with torch.no_grad():
        A_t.copy_(torch.randn_like(A_t)); B_t.copy_(torch.randn_like(B_t))
    A_t, B_t = A_t.detach().clone().float(), B_t.detach().clone().float()
    merged = pm.merge_and_unload(); W = merged.experts.gate_up_proj.detach().float(); delta = W - base.float()
    sc = (2 * r_t) / r_t
    print(f'uji tata letak (peft {peft.__version__}): A {tuple(A_t.shape)} B {tuple(B_t.shape)} param {tuple(W.shape)}', flush=True)
    hip = {}
    if A_t.shape == (E * r_t, IN_) and B_t.shape == (OUT_, E * r_t):
        Ae = A_t.view(E, r_t, IN_); Be = B_t.view(OUT_, E, r_t); hip['expert-major'] = sc * torch.einsum('oer,eri->eoi', Be, Ae)
        Ar = A_t.view(r_t, E, IN_); Br = B_t.view(OUT_, r_t, E); hip['rank-major'] = sc * torch.einsum('ore,rei->eoi', Br, Ar)
        hip['bersama'] = (sc * B_t @ A_t).unsqueeze(0).expand(E, OUT_, IN_)
        # peft 0.21.0 ParamWrapper (layer.py:2507-2533, dibaca dari wheel 29 Sep): A.reshape(E, r, in) [expert-major] · B.reshape(out, r, E) [RANK-major] · einsum('o r e, e r i -> e o i')
        Bm = B_t.view(OUT_, r_t, E).permute(0, 2, 1); hip['campuran'] = sc * torch.einsum('oer,eri->eoi', Bm, Ae)
    elif A_t.shape == (E, r_t, IN_) and B_t.shape == (E, OUT_, r_t):
        hip['3d-per-expert'] = sc * torch.einsum('eor,eri->eoi', B_t, A_t)
    else: raise AssertionError(f'bentuk lora tak dikenal: A {tuple(A_t.shape)} B {tuple(B_t.shape)}')
    cocok = [h for h, d in hip.items() if ((d - delta).norm() / delta.norm().clamp_min(1e-12)).item() < 1e-5]
    print('hipotesis cocok:', cocok, {h: round(((d - delta).norm() / delta.norm().clamp_min(1e-12)).item(), 6) for h, d in hip.items()}, flush=True)
    assert len(cocok) == 1, f'tata letak experts tak tunggal/tak cocok: {cocok}'
    LAYOUT = cocok[0]
    # tensor nyata harus berbentuk fused 2D (E·r, in)/(out, E·r) bila tata letaknya expert/rank-major
    assert LAYOUT != '3d-per-expert', 'tensor adapter nyata 2D fused, uji memberi 3D — versi peft berbeda dari yang melatih'

def pecah(kA, t):
    """kembalikan (A_view, B_view, r, scale, E) dgn sumbu rank eksplisit utk CAT & gerbang; A (…, r, in) B (out, …, r)."""
    kB = kA.replace('lora_A', 'lora_B'); A = t[kA].float(); B = t[kB].float(); r, al = r_alpha(kA); sc = al / r
    if is_exp(kA):
        E = A.shape[0] // r; assert A.shape[0] == E * r and B.shape[1] == E * r, (kA, A.shape, B.shape, r)
        if LAYOUT == 'expert-major': return A.view(E, r, A.shape[1]), B.view(B.shape[0], E, r), r, sc, E
        if LAYOUT == 'rank-major': return A.view(r, E, A.shape[1]).transpose(0, 1), B.view(B.shape[0], r, E).transpose(1, 2), r, sc, E
        if LAYOUT == 'campuran': return A.view(E, r, A.shape[1]), B.view(B.shape[0], r, E).permute(0, 2, 1), r, sc, E
        if LAYOUT == 'bersama': return A.view(1, E * r, A.shape[1]), B.view(B.shape[0], 1, E * r), E * r, sc, 1
        raise AssertionError(LAYOUT)
    assert A.shape[0] == r and B.shape[1] == r, (kA, A.shape, B.shape, r); return A.view(1, r, A.shape[1]), B.view(B.shape[0], 1, r), r, sc, 1
def delta_of(Av, Bv, sc): return sc * torch.einsum('oer,eri->eoi', Bv, Av)
def satukan(kA, Av, Bv, E, r):
    """balik ke bentuk tersimpan peft dgn rank r (baru) sesuai tata letak."""
    if is_exp(kA) and LAYOUT == 'rank-major': return Av.transpose(0, 1).reshape(r * E, -1), Bv.transpose(1, 2).reshape(Bv.shape[0], r * E)
    if is_exp(kA) and LAYOUT == 'campuran': return Av.reshape(E * r, -1), Bv.permute(0, 2, 1).reshape(Bv.shape[0], r * E)
    return Av.reshape(E * r, -1), Bv.reshape(Bv.shape[0], E * r)

w = 1.0 / n; out = {}; info_r = {}
for kA in kunciA:
    kB = kA.replace('lora_A', 'lora_B'); parts = [pecah(kA, t) for t in T]
    r, sc, E = parts[0][2], parts[0][3], parts[0][4]
    Acat = torch.cat([p[0] for p in parts], dim=1); Bcat = torch.cat([w * p[1] for p in parts], dim=2)   # sumbu rank
    A2, B2 = satukan(kA, Acat.contiguous(), Bcat.contiguous(), E, r * n)
    out[kA] = A2.contiguous(); out[kB] = B2.contiguous(); info_r[kA] = (r, r * n, sc)
# ---------- gerbang numerik pada tensor nyata ----------
random.seed(0); att = [k for k in kunciA if not is_exp(k)]; exp = [k for k in kunciA if is_exp(k)]
cek = random.sample(att, min(8, len(att))) + random.sample(exp, min(8, len(exp))); maks = 0.0
for kA in cek:
    parts = [pecah(kA, t) for t in T]; sc = parts[0][3]
    rata = sum(delta_of(p[0], p[1], sc) for p in parts) / n
    r, rn, _ = info_r[kA]
    # baca ulang hasil cat dgn pecah() memakai rank baru
    def pecah_out(kA):
        kB = kA.replace('lora_A', 'lora_B'); A = out[kA]; B = out[kB]
        if is_exp(kA):
            E = parts[0][4]
            if LAYOUT == 'expert-major': return A.view(E, rn, A.shape[1]), B.view(B.shape[0], E, rn)
            if LAYOUT == 'rank-major': return A.view(rn, E, A.shape[1]).transpose(0, 1), B.view(B.shape[0], rn, E).transpose(1, 2)
            if LAYOUT == 'campuran': return A.view(E, rn, A.shape[1]), B.view(B.shape[0], rn, E).permute(0, 2, 1)
            return A.view(1, rn, A.shape[1]), B.view(B.shape[0], 1, rn)
        return A.view(1, rn, A.shape[1]), B.view(B.shape[0], 1, rn)
    Ao, Bo = pecah_out(kA); soup = delta_of(Ao, Bo, sc)
    rel = ((soup - rata).norm() / rata.norm().clamp_min(1e-12)).item(); maks = max(maks, rel)
print(f'gerbang numerik: galat relatif maks {maks:.2e} di {len(cek)} modul (atensi {min(8, len(att))} + experts {min(8, len(exp))}) · tata letak {LAYOUT}', flush=True)
assert maks < 1e-5, 'soup TIDAK setara rata-rata ΔW'
dt = next(iter(T[0].values())).dtype
Path(a.out).mkdir(parents=True, exist_ok=True)
save_file({k: v.to(dt) for k, v in out.items()}, str(Path(a.out) / 'adapter_model.safetensors'))
c = dict(c0); c['r'] = c0['r'] * n; c['lora_alpha'] = (c0['lora_alpha'] / c0['r']) * c['r']
c['rank_pattern'] = {p: v * n for p, v in RP.items()}; c['alpha_pattern'] = {p: (AP.get(p, c0['lora_alpha']) / RP[p]) * RP[p] * n for p in RP}
json.dump(c, open(Path(a.out) / 'adapter_config.json', 'w'), indent=1)
json.dump({'metode': 'uniform soup via CAT per modul (ΔW rata-rata), experts per expert', 'bahan': a.bahan, 'bobot': [w] * n, 'tata_letak_experts': LAYOUT,
           'r': c['r'], 'lora_alpha': c['lora_alpha'], 'rank_pattern': c['rank_pattern'], 'alpha_pattern': c['alpha_pattern'], 'galat_relatif_maks': maks,
           'n_kunci': len(out)}, open(Path(a.out) / 'soup_info.json', 'w'), indent=1)
print('SOUP-OK', a.out, flush=True)
