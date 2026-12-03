"""Routing decoder per dialek utk omniASR 7B port HF: encoder (beku, dari OmniHF) dipakai bersama; tiap dialek memakai satu 'DecSet'
(decoder Llama + encoder_proj + text_embed + lang_embed + final_proj). 'base' = modul milik OmniHF; 'dec_<x>' = bobot fine-tune (safetensors bf16,
kunci decoder.*, encoder_proj.*, text_embed.*, lang_embed.*, final_proj.*). Greedy identik dgn OmniHF.transcribe_ids (diverifikasi: eval-0 39,50 = pipeline resmi 39,47)."""
import os, json, torch, torch.nn as nn, torch.nn.functional as F
from transformers import LlamaConfig, LlamaModel

class DecSet(nn.Module):
    def __init__(self, cfg: dict, dari=None):
        super().__init__(); self.cfg = cfg; d = cfg['decoder']; e = cfg['encoder']
        if dari is not None:   # berbagi modul dgn OmniHF (base)
            self.decoder, self.encoder_proj, self.text_embed, self.lang_embed, self.final_proj = dari.decoder, dari.encoder_proj, dari.text_embed, dari.lang_embed, dari.final_proj; return
        self.decoder = LlamaModel(LlamaConfig(hidden_size=d['dim'], intermediate_size=d['ffn'], num_hidden_layers=d['layers'], num_attention_heads=d['heads'],
            num_key_value_heads=d['kv_heads'], rms_norm_eps=d.get('eps', 1e-5), rope_theta=d.get('rope_theta', 10000.0), max_position_embeddings=d.get('max_pos', 8192),
            vocab_size=8, attention_bias=False, mlp_bias=False, tie_word_embeddings=False)); self.decoder.embed_tokens = None
        self.encoder_proj = nn.Linear(e['dim'] * cfg.get('stacking', 1), d['dim'], bias=cfg.get('encoder_proj_bias', True))
        self.text_embed = nn.Embedding(cfg['vocab'] + cfg['n_special'], d['dim']); self.lang_embed = nn.Embedding(cfg['n_langs'], d['dim'])
        self.final_proj = nn.Linear(d['dim'], cfg['vocab'], bias=cfg.get('final_proj_bias', False))
    @staticmethod
    def muat(cfg: dict, path: str, device, dtype) -> 'DecSet':
        from safetensors.torch import load_file
        ds = DecSet(cfg); sd = load_file(path); missing, unexpected = ds.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith('decoder.embed_tokens')]; assert not missing and not unexpected, (path, missing[:5], unexpected[:5])
        return ds.to(device=device, dtype=dtype).eval()
    @torch.inference_mode()
    def prefix(self, h, lang_idx: int):
        c = self.cfg; dev = h.device; a = self.encoder_proj(h.to(self.encoder_proj.weight.dtype))
        return torch.cat([a, self.text_embed(torch.tensor([[c['lid_marker']]], device=dev)), self.lang_embed(torch.tensor([[lang_idx]], device=dev)), self.text_embed(torch.tensor([[c['bos']]], device=dev))], dim=1)
    @torch.inference_mode()
    def greedy(self, h, lang_idx: int, max_new: int):
        """h: keluaran encoder pra-proyeksi [1,S,d_enc] → daftar token (greedy; = OmniHF.transcribe_ids)"""
        import dekode; return dekode.greedy(self, self.prefix(h, lang_idx), max_new)[0]
    @torch.inference_mode()
    def dekode(self, h, lang_idx: int, max_new: int, beam: int = 1, alpha: float = 0.6):
        """→ (toks, skor). beam=1: greedy (skor = jumlah log-prob); beam>1: beam search (skor ternormalisasi)."""
        import dekode; pre = self.prefix(h, lang_idx)
        return dekode.greedy(self, pre, max_new) if beam <= 1 else dekode.beam(self, pre, max_new, beam, alpha)

@torch.inference_mode()
def fitur_encoder(m, wav16k: torch.Tensor):
    """= OmniHF.embed_audio tanpa encoder_proj: layer_norm per ujaran → encoder → [1,S,d_enc]"""
    x = wav16k[None]; x = F.layer_norm(x, x.shape[1:]).to(m.encoder_proj.weight.dtype)
    h = m.encoder(x).last_hidden_state
    if m.stacking > 1:
        pad = (-h.size(1)) % m.stacking
        if pad: h = F.pad(h, (0, 0, 0, pad))
        h = h.view(1, h.size(1) // m.stacking, h.size(2) * m.stacking)
    return h

def muat_routing(m, models_dir: str, device, dtype, log=print):
    """models/routing.json {dialek: nama_decset}; 'base' = modul OmniHF; lainnya dimuat dari models/<nama>/decoder.safetensors. Tanpa fallback senyap."""
    p = os.path.join(models_dir, 'routing.json'); rt = json.load(open(p)) if os.path.exists(p) else {}
    sets = {'base': DecSet(m.cfg, dari=m)}
    for dialek, nama in rt.items():
        if nama == 'base' or nama in sets: continue
        f = os.path.join(models_dir, nama, 'decoder.safetensors'); assert os.path.exists(f), f'routing {dialek}→{nama} tapi {f} tidak ada'
        sets[nama] = DecSet.muat(m.cfg, f, device, dtype); log(f'decset {nama} dimuat utk {dialek}')
    log(f'routing: {rt or "semua→base"}'); return rt, sets

class LIDDialek:
    """Pengenal dialek dari fitur encoder pra-proyeksi: x=[mean,std] frame (4096) → (x-mu)/sd @ W.T + b → argmax kelas."""
    def __init__(self, d: str):
        from safetensors.torch import load_file
        t = load_file(os.path.join(d, 'lid.safetensors')); self.W, self.b, self.mu, self.sd = t['W'].float(), t['b'].float(), t['mu'].float(), t['sd'].float()
        self.kelas = json.load(open(os.path.join(d, 'lid.json')))['kelas']; self.hitung = {}
    @torch.inference_mode()
    def prediksi(self, hs):
        """hs: list [1,S,d_enc] (segmen satu klip) → kode dialek"""
        x = torch.cat([h[0].float().cpu() for h in hs], 0); v = torch.cat([x.mean(0), x.std(0, unbiased=False)])
        logit = (v - self.mu) / self.sd @ self.W.T + self.b; prob = torch.softmax(logit, 0); k = self.kelas[int(prob.argmax())]; self.hitung[k] = self.hitung.get(k, 0) + 1
        return k, {kl: float(prob[i]) for i, kl in enumerate(self.kelas)}

@torch.inference_mode()
def encoder_lora(m, lora_path: str, log=print):
    """Salinan encoder (bf16) dgn LoRA DIGABUNG ke bobot: W += scale * B @ A (A,B fp32 dari lora.safetensors; scale dari lora.json alpha/r).
    Encoder dasar m.encoder tetap utuh (utk LID & rute nhi→base)."""
    import copy, json as _j
    from safetensors.torch import load_file
    st = load_file(lora_path); meta = _j.load(open(os.path.join(os.path.dirname(lora_path), 'lora.json'))); scale = meta['alpha'] / meta['r']
    enc = copy.deepcopy(m.encoder); n = 0; mods = dict(enc.named_modules())   # 4 Sep: generik — kunci '<path>.A/.B' → modul Linear mana pun (attention & feed_forward)
    for ka in [k for k in st if k.endswith('.A')]:
        path = ka[:-2]; kb = path + '.B'; lin = mods[path]; W = lin.weight.data
        W.add_((st[kb].to(W.device, torch.float32) @ st[ka].to(W.device, torch.float32) * scale).to(W.dtype)); n += 1
    assert n == len(st) // 2, (n, len(st))
    log(f'encoder LoRA digabung: {n} proyeksi, r={meta["r"]} alpha={meta["alpha"]}'); return enc.eval()

@torch.inference_mode()
def fitur_encoder_dgn(enc, m, wav16k: torch.Tensor):
    """= fitur_encoder tetapi memakai encoder tertentu (adaptif)."""
    x = wav16k[None]; x = F.layer_norm(x, x.shape[1:]).to(m.encoder_proj.weight.dtype)
    h = enc(x).last_hidden_state
    if m.stacking > 1:
        pad = (-h.size(1)) % m.stacking
        if pad: h = F.pad(h, (0, 0, 0, pad))
        h = h.view(1, h.size(1) // m.stacking, h.size(2) * m.stacking)
    return h
