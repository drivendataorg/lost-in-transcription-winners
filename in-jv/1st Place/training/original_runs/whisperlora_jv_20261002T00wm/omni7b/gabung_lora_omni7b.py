#!/usr/bin/env python3
"""gabung_lora_omni7b.py — v23 LENGAN A (27 Sep 2026): lebur hasil latih_omni7b_jv.py (LoRA encoder + decoder penuh) ke bobot port OmniHF
→ direktori port baru yang dimuat omni_hf.muat TANPA kode tambahan (dump_dev.py / main_v14 jalur OA = jalur paket, tak berubah).
Encoder: W' = W + (α/r)·B@A per modul LoRA (kunci enc 'encoder.layers.N.<sasaran>.A/B' ↔ port 'encoder.encoder.layers.N.<sasaran>.weight').
Decoder: kunci berawalan decoder./encoder_proj./text_embed./lang_embed./final_proj. diganti isi decoder.safetensors. omni_config.json disalin + lang_ids
(jav_Latn 623, ind_Latn 601; tabel resmi, = kemas_v14.sh). Gagal-nyaring: tiap kunci LoRA/decoder harus menemukan pasangannya tepat sekali.
Pakai: gabung_lora_omni7b.py --omni DIR_DASAR --latih DIR_HASIL_LATIH --out DIR_BARU   ·   uji: gabung_lora_omni7b.py --uji (model kecil acak, CPU)"""
import argparse, json, os, shutil, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'port_omni3b'))
from safetensors.torch import load_file, save_file
PREFIX = ('decoder.', 'encoder_proj.', 'text_embed.', 'lang_embed.', 'final_proj.')

def lebur(sd_port, lora, meta, dec):
    """sd_port: dict kunci port → tensor (satu atau semua shard). Ubah di tempat; kembalikan (n_lora_terpakai, n_dec_terpakai)."""
    skala = meta['alpha'] / meta['r']; pakai_l = set(); pakai_d = set()
    for k in list(sd_port):
        if k.startswith('encoder.encoder.layers.') and k.endswith('.weight'):
            kl = k[len('encoder.'):-len('.weight')]   # 'encoder.layers.N.attention.q_proj'
            if kl + '.A' in lora:
                A, B = lora[kl + '.A'].float(), lora[kl + '.B'].float(); W = sd_port[k]
                assert B.shape[0] == W.shape[0] and A.shape[1] == W.shape[1], (k, W.shape, A.shape, B.shape)
                sd_port[k] = (W.float() + skala * (B @ A)).to(W.dtype); pakai_l.add(kl)
        if k.startswith(PREFIX) and k in dec:
            assert dec[k].shape == sd_port[k].shape, (k, dec[k].shape, sd_port[k].shape); sd_port[k] = dec[k].to(sd_port[k].dtype); pakai_d.add(k)
    return pakai_l, pakai_d

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--omni'); ap.add_argument('--latih'); ap.add_argument('--out'); ap.add_argument('--uji', action='store_true')
    a = ap.parse_args()
    if a.uji: return uji()
    meta = json.load(open(os.path.join(a.latih, 'lora.json'))); lora = load_file(os.path.join(a.latih, 'lora.safetensors')); dec = load_file(os.path.join(a.latih, 'decoder.safetensors'))
    modul_lora = {k[:-2] for k in lora if k.endswith('.A')}; assert all(k[:-2] in modul_lora for k in lora), 'pasangan A/B tak lengkap'
    os.makedirs(a.out, exist_ok=True); semua_l = set(); semua_d = set()
    for f in sorted(x for x in os.listdir(a.omni) if x.endswith('.safetensors')):
        sd = load_file(os.path.join(a.omni, f)); pl, pd = lebur(sd, lora, meta, dec); assert not (pl & semua_l) and not (pd & semua_d), 'kunci ganda antar shard'
        semua_l |= pl; semua_d |= pd; save_file(sd, os.path.join(a.out, f)); print(f'{f}: LoRA dilebur {len(pl)} · decoder diganti {len(pd)}', flush=True)
    dec_perlu = {k for k in dec if k.startswith(PREFIX) and not k.startswith('decoder.embed_tokens')}
    assert semua_l == modul_lora, f'GAGAL-NYARING: modul LoRA tak terlebur: {sorted(modul_lora - semua_l)[:5]}'
    assert semua_d == dec_perlu, f'GAGAL-NYARING: kunci decoder tak terganti: {sorted(dec_perlu - semua_d)[:5]}'
    c = json.load(open(os.path.join(a.omni, 'omni_config.json'))); assert c['n_langs'] == 1694, c['n_langs']
    c['lang_ids'] = {**(c.get('lang_ids') or {}), 'jav_Latn': 623, 'ind_Latn': 601}; c['source'] = c.get('source', '') + f" + LoRA-jv {meta} (latih_omni7b_jv, dilebur)"
    json.dump(c, open(os.path.join(a.out, 'omni_config.json'), 'w'), indent=1)
    for x in os.listdir(a.omni):
        if not x.endswith('.safetensors') and x != 'omni_config.json' and os.path.isfile(os.path.join(a.omni, x)): shutil.copy(os.path.join(a.omni, x), a.out)
    print(f'GABUNG-SELESAI: {len(semua_l)} modul LoRA dilebur · {len(semua_d)} tensor decoder diganti → {a.out}')

def uji():
    """Bukti numerik di CPU: keluaran encoder port hasil lebur == encoder ber-LoRA (latih_encoder.pasang_lora) untuk input acak; decoder terganti persis."""
    from omni_hf import OmniHF
    from latih_encoder import pasang_lora, lora_state
    torch.manual_seed(0)
    cfg = dict(encoder=dict(dim=32, layers=2, heads=4, ffn=64), decoder=dict(dim=32, ffn=48, layers=2, heads=4, kv_heads=4), vocab=40, n_special=1, n_langs=700,
               lid_marker=40, bos=0, eos=2, pad=1, stacking=1)
    try:
        dasar = OmniHF(cfg).float().eval()
    except Exception as e:
        print('uji: OmniHF kecil tak bisa dibangun (conv_dim 512 bawaan) →', type(e).__name__, str(e)[:120]); raise
    sd0 = {k: v.clone() for k, v in dasar.state_dict().items()}
    enc = dasar.encoder; n = pasang_lora(enc, 4, 8, ['q_proj', 'k_proj', 'v_proj', 'out_proj', 'feed_forward.intermediate_dense', 'feed_forward.output_dense'])
    for nm, p in enc.named_parameters():
        if nm.endswith('.B'): torch.nn.init.normal_(p, std=0.05)
    lora = lora_state(enc); x = torch.randn(1, 16000)
    with torch.no_grad(): ref = enc(x).last_hidden_state
    dec = {k: (v + 0.01 * torch.randn_like(v)) for k, v in sd0.items() if k.startswith(PREFIX)}
    sd = {k: v.clone() for k, v in sd0.items()}; pl, pd = lebur(sd, lora, {'r': 4, 'alpha': 8}, dec)
    assert len(pl) == n, (len(pl), n)
    baru = OmniHF(cfg).float().eval(); baru.load_state_dict(sd)
    with torch.no_grad(): out = baru.encoder(x).last_hidden_state
    selisih = (out - ref).abs().max().item(); print(f'uji lebur: {n} modul LoRA · selisih maks keluaran encoder {selisih:.2e} · decoder diganti {len(pd)} tensor')
    assert selisih < 1e-4, 'GAGAL: keluaran encoder hasil lebur ≠ encoder ber-LoRA'
    assert all(torch.equal(baru.state_dict()[k], dec[k]) for k in pd), 'GAGAL: decoder tak terganti persis'
    print('UJI-LEBUR LULUS')

if __name__ == '__main__': main()
