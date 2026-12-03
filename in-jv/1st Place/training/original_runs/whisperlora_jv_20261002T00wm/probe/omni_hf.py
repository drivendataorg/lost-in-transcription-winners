"""omniASR_LLM_7B_v2 dalam transformers murni (tanpa fairseq2): Wav2Vec2Model (encoder 7b) + Linear encoder_proj + LlamaModel (decoder 12L d4096)
+ embedding teks (vocab+1 token khusus) + embedding bahasa + final_proj; decoding greedy (= beam nbest=1 fairseq2).
Sintaks input decoder (LID): [audio_emb] [emb(lid_marker)] [lang_emb(idx)] [emb(bos)] → token … <eos>.
Konvensi terverifikasi dari sumber fairseq2 0.6: RoPE interleaved (pasangan bersebelahan, posisi 0-based) → bobot q/k dipermutasi ke rotate-half HF saat port;
RMSNorm eps 1e-5; GLU FFN silu(gate)*inner → output; input audio 16 kHz float32 + layer_norm per ujaran (sama dgn CTC)."""
import json, os, torch, torch.nn as nn, torch.nn.functional as F
from transformers import Wav2Vec2Config, Wav2Vec2Model, LlamaConfig, LlamaModel

class OmniHF(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__(); self.cfg = cfg
        e = cfg['encoder']
        self.encoder = Wav2Vec2Model(Wav2Vec2Config(hidden_size=e['dim'], num_hidden_layers=e['layers'], num_attention_heads=e['heads'], intermediate_size=e['ffn'],
            conv_dim=[512]*7, conv_kernel=[10,3,3,3,3,2,2], conv_stride=[5,2,2,2,2,2,2], conv_bias=True, feat_extract_norm='layer', do_stable_layer_norm=True,
            num_conv_pos_embeddings=128, num_conv_pos_embedding_groups=16, feat_extract_activation='gelu', hidden_act='gelu', layer_norm_eps=1e-5,
            apply_spec_augment=False, mask_time_prob=0.0, hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0, layerdrop=0.0, vocab_size=32))
        d = cfg['decoder']
        self.decoder = LlamaModel(LlamaConfig(hidden_size=d['dim'], intermediate_size=d['ffn'], num_hidden_layers=d['layers'], num_attention_heads=d['heads'],
            num_key_value_heads=d['kv_heads'], rms_norm_eps=d.get('eps', 1e-5), rope_theta=d.get('rope_theta', 10000.0), max_position_embeddings=d.get('max_pos', 8192),
            vocab_size=8, attention_bias=False, mlp_bias=False, tie_word_embeddings=False))
        self.decoder.embed_tokens = None   # embedding teks dipegang terpisah (vocab+special)
        self.encoder_proj = nn.Linear(e['dim'] * cfg.get('stacking', 1), d['dim'], bias=cfg.get('encoder_proj_bias', True))
        self.text_embed = nn.Embedding(cfg['vocab'] + cfg['n_special'], d['dim'])
        self.lang_embed = nn.Embedding(cfg['n_langs'], d['dim'])
        self.final_proj = nn.Linear(d['dim'], cfg['vocab'], bias=cfg.get('final_proj_bias', False))
        self.stacking = cfg.get('stacking', 1)
    @torch.inference_mode()
    def embed_audio(self, wav16k: torch.Tensor) -> torch.Tensor:
        """wav16k [T] float32 → [1, S, d_dec]"""
        x = wav16k[None]; x = F.layer_norm(x, x.shape[1:]).to(self.encoder_proj.weight.dtype)
        h = self.encoder(x).last_hidden_state   # [1, S, d_enc]
        if self.stacking > 1:
            pad = (-h.size(1)) % self.stacking
            if pad: h = F.pad(h, (0, 0, 0, pad))
            h = h.view(1, h.size(1) // self.stacking, h.size(2) * self.stacking)
        return self.encoder_proj(h)
    @torch.inference_mode()
    def transcribe_ids(self, wav16k: torch.Tensor, lang_idx: int, max_new: int = 512, return_logits: bool = False):
        c = self.cfg; a = self.embed_audio(wav16k)
        pre = torch.cat([a, self.text_embed(torch.tensor([[c['lid_marker']]], device=a.device)), self.lang_embed(torch.tensor([[lang_idx]], device=a.device)),
                         self.text_embed(torch.tensor([[c['bos']]], device=a.device))], dim=1)   # [1, S+3, d]
        out = self.decoder(inputs_embeds=pre, use_cache=True); past = out.past_key_values
        logits = self.final_proj(out.last_hidden_state[:, -1]); toks = []; first = logits.float().cpu() if return_logits else None
        for _ in range(max_new):
            t = int(logits.argmax(-1)); 
            if t == c['eos']: break
            toks.append(t)
            out = self.decoder(inputs_embeds=self.text_embed(torch.tensor([[t]], device=a.device)), past_key_values=past, use_cache=True); past = out.past_key_values
            logits = self.final_proj(out.last_hidden_state[:, -1])
        return (toks, first, a) if return_logits else toks

def muat(d: str, device='cuda', dtype=torch.bfloat16) -> 'OmniHF':
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(d, 'omni_config.json'))); m = OmniHF(cfg)
    sd = {}
    for f in sorted(x for x in os.listdir(d) if x.endswith('.safetensors')): sd.update(load_file(os.path.join(d, f)))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith('decoder.embed_tokens')]
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return m.to(device=device, dtype=dtype).eval()

# ---------- opsi int8 (ukuran zip ½): simpan bobot Linear besar sebagai int8 + skala per baris, dikembalikan ke bf16 saat muat ----------
def kuantisasi_int8(sd: dict, min_numel: int = 1 << 20) -> dict:
    """sd float → dict: tensor besar 2D jadi {k+'.q': int8, k+'.s': skala bf16}; sisanya apa adanya (bf16)."""
    out = {}
    for k, v in sd.items():
        if v.ndim == 2 and v.numel() >= min_numel and v.is_floating_point():
            f = v.float(); s = f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            out[k + '.q'] = torch.round(f / s).clamp(-127, 127).to(torch.int8).contiguous(); out[k + '.s'] = s.to(torch.bfloat16).contiguous()
        else: out[k] = v.to(torch.bfloat16).contiguous()
    return out
def dekuantisasi(sd: dict, dtype=torch.bfloat16) -> dict:
    out = {}
    for k, v in sd.items():
        if k.endswith('.q'): base = k[:-2]; out[base] = (v.float() * sd[base + '.s'].float()).to(dtype)
        elif k.endswith('.s'): continue
        else: out[k] = v.to(dtype)
    return out
def muat_int8(d: str, device='cuda', dtype=torch.bfloat16) -> 'OmniHF':
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(d, 'omni_config.json'))); m = OmniHF(cfg)
    sd = {}
    for f in sorted(x for x in os.listdir(d) if x.endswith('.safetensors')): sd.update(load_file(os.path.join(d, f)))
    sd = dekuantisasi(sd, dtype); missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith('decoder.embed_tokens')]; assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return m.to(device=device, dtype=dtype).eval()
