"""omniASR_LLM_7B_v2 dalam transformers murni (tanpa fairseq2): Wav2Vec2Model (encoder 7b) + Linear encoder_proj + LlamaModel (decoder 12L d4096)
+ embedding teks (vocab+1 token khusus) + embedding bahasa + final_proj; decoding greedy (= beam nbest=1 fairseq2).
Sintaks input decoder (LID): [audio_emb] [emb(lid_marker)] [lang_emb(idx)] [emb(bos)] → token … <eos>.
Konvensi terverifikasi dari sumber fairseq2 0.6: RoPE interleaved (pasangan bersebelahan, posisi 0-based) → bobot q/k dipermutasi ke rotate-half HF saat port;
RMSNorm eps 1e-5; GLU FFN silu(gate)*inner → output; input audio 16 kHz float32 + layer_norm per ujaran (sama dgn CTC)."""
import json, os, torch, torch.nn as nn, torch.nn.functional as F
from transformers import Wav2Vec2Config, Wav2Vec2Model, LlamaConfig, LlamaModel

def _ulang(toks, jendela=100, ambang=4.0):
    """Pengaman ulangan. 27 Sep 2026 — CACAT DITEMUKAN: versi lama (rasio panjang/unik jendela 100 > 4) MENYALA pada 371/372 rujukan dev yang BENAR
    (tokenizer written_v2 ±295 token/klip, hampir per-karakter → rasio 4,3–5,9 wajar) → keluaran omniASR terpotong di ±100–130 token (7B-jv 39 % kata;
    anggota v14 juga terpotong). Versi baru = deteksi SIKLUS nyata: ekor mengulang pola periode 1–24 token ≥ 5 kali, atau 60 token terakhir == 60 sebelumnya.
    OMNI_ULANG=lama → perilaku lama persis (hanya utk mereproduksi dump lama)."""
    mode = os.environ.get('OMNI_ULANG', 'off')   # 27 Sep 16:4x (jawaban nah: tanpa pengaman di dalam loop; loop ditangani pasca-dekode di level kata = jaga_run/ringkas paket): bawaan OFF
    if mode == 'off': return False
    if mode == 'lama':
        w = toks[-jendela:]; return len(w) >= jendela and len(w) / max(len(set(w)), 1) > ambang
    n = len(toks)
    if n >= 120 and toks[-60:] == toks[-120:-60]: return True
    for p in range(1, 25):
        if n >= 5 * p and all(toks[n - 1 - i] == toks[n - 1 - i - p] for i in range(4 * p)): return True
    return False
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
            if _ulang(toks): break
            out = self.decoder(inputs_embeds=self.text_embed(torch.tensor([[t]], device=a.device)), past_key_values=past, use_cache=True); past = out.past_key_values
            logits = self.final_proj(out.last_hidden_state[:, -1])
        return (toks, first, a) if return_logits else toks

    @torch.inference_mode()
    def transcribe_batch(self, wavs: list, lang_idx: int, max_new: int = 512) -> list:
        """Greedy BATCH (17 Sep: bs1 ±2,9 dtk/klip 3B → tak muat anggaran juri). Tiap wav di-layer_norm SENDIRI (= embed_audio), encoder diberi attention_mask,
        frame keluaran dipotong ke panjang asli, prefiks [audio][lid][lang][bos] di-PAD KIRI + attention_mask + position_ids per baris → setara transcribe_ids per item."""
        c = self.cfg; dev = self.encoder_proj.weight.device; dt = self.encoder_proj.weight.dtype; B = len(wavs)
        lens = torch.tensor([int(w.shape[0]) for w in wavs]); T = int(lens.max())
        x = torch.zeros(B, T, device=dev); am = torch.zeros(B, T, dtype=torch.long, device=dev)
        for i, w in enumerate(wavs):
            w = w.to(dev).float(); x[i, :w.shape[0]] = F.layer_norm(w[None], w[None].shape[1:])[0]; am[i, :w.shape[0]] = 1
        h = self.encoder(x.to(dt), attention_mask=am).last_hidden_state
        n_fr = self.encoder._get_feat_extract_output_lengths(lens).tolist()
        pre = []
        for i in range(B):
            hi = h[i:i + 1, :n_fr[i]]
            if self.stacking > 1:
                pad = (-hi.size(1)) % self.stacking
                if pad: hi = F.pad(hi, (0, 0, 0, pad))
                hi = hi.view(1, hi.size(1) // self.stacking, hi.size(2) * self.stacking)
            a = self.encoder_proj(hi)
            pre.append(torch.cat([a, self.text_embed(torch.tensor([[c['lid_marker']]], device=dev)), self.lang_embed(torch.tensor([[lang_idx]], device=dev)),
                                  self.text_embed(torch.tensor([[c['bos']]], device=dev))], dim=1)[0])
        L = max(p.shape[0] for p in pre); d = pre[0].shape[1]
        emb = torch.zeros(B, L, d, device=dev, dtype=pre[0].dtype); mask = torch.zeros(B, L, dtype=torch.long, device=dev)
        for i, p in enumerate(pre): emb[i, L - p.shape[0]:] = p; mask[i, L - p.shape[0]:] = 1
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        out = self.decoder(inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=True); past = out.past_key_values
        logits = self.final_proj(out.last_hidden_state[:, -1]); toks = [[] for _ in range(B)]; done = torch.zeros(B, dtype=torch.bool, device=dev)
        nxt_pos = pos[:, -1:] + 1
        for _ in range(max_new):
            t = logits.argmax(-1); done |= (t == c['eos'])
            if bool(done.all()): break
            tl = t.tolist(); dl = done.tolist()
            for i in range(B):
                if not dl[i]:
                    toks[i].append(tl[i])
                    if _ulang(toks[i]): done[i] = True
            mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=dev)], dim=1)
            out = self.decoder(inputs_embeds=self.text_embed(t[:, None]), attention_mask=mask, position_ids=nxt_pos, past_key_values=past, use_cache=True); past = out.past_key_values
            nxt_pos = nxt_pos + 1; logits = self.final_proj(out.last_hidden_state[:, -1])
        return toks

def muat(d: str, device='cuda', dtype=torch.bfloat16) -> 'OmniHF':
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(d, 'omni_config.json'))); m = OmniHF(cfg)
    sd = {}
    for f in sorted(x for x in os.listdir(d) if x.endswith('.safetensors')): sd.update(load_file(os.path.join(d, f)))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith('decoder.embed_tokens')]
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return atur_atensi(m.to(device=device, dtype=dtype).eval())

def atur_atensi(m):
    """27 Sep (aturan user 19 Sep: sdpa haram, flash-attn 2 wajib): env OMNI_ATTN (mis. flash_attention_2) → dipasang di config encoder & decoder
    (transformers 4.57 membaca config._attn_implementation saat forward). KOSONG = perilaku lama PERSIS (jalur paket v14 tak berubah)."""
    impl = os.environ.get('OMNI_ATTN', '')
    if impl:
        if impl == 'flash_attention_2': import flash_attn   # gagal-nyaring bila wheel tak terpasang (tanpa jatuh diam-diam ke sdpa)
        for nama, sub in (('encoder', m.encoder), ('decoder', m.decoder)): sub.config._attn_implementation = atensi_untuk(impl, sub.config, nama)
    return m

def atensi_untuk(impl, cfg, nama=''):
    """27 Sep: FA2 hanya mendukung head dim ≤256 (galat nyata lengan A 20260927T1310a7: dekoder omniASR-7B dim 4096/8 head = 512).
    Izin user 27 Sep 2026 verbatim: "selain fa2 boleh dipakai jika memang harus" → sdpa HANYA bila FA2 mustahil secara teknis; DICETAK, bukan senyap."""
    hd = cfg.hidden_size // cfg.num_attention_heads
    if impl == 'flash_attention_2' and hd > 256:
        print(f'ATENSI {nama}: head dim {hd} > 256 → FA2 mustahil → sdpa (izin user 27 Sep)', flush=True)
        return 'sdpa'   # IZIN-SDPA-USER 27 Sep 2026
    return impl

# ---------- opsi int8 (ukuran zip ½): simpan bobot Linear besar sebagai int8 + skala per baris, dikembalikan ke bf16 saat muat ----------
# 18 Sep (uji 0515q8): int8 pada SEMUA tensor 2D besar merusak (WER 7B 0,2434 → 0,6983, 286 klip terpotong). Lapisan peka DIKECUALIKAN:
#   embedding teks/bahasa (baris = token, skala baris tak wajar), final_proj (logit kosakata), encoder_proj (jembatan audio→dekoder).
KECUALI = ('text_embed', 'lang_embed', 'final_proj', 'encoder_proj')
def kuantisasi_int8(sd: dict, min_numel: int = 1 << 20, kecuali=KECUALI) -> dict:
    """sd float → dict: tensor besar 2D jadi {k+'.q': int8, k+'.s': skala bf16}; sisanya apa adanya (bf16)."""
    out = {}
    for k, v in sd.items():
        if v.ndim == 2 and v.numel() >= min_numel and v.is_floating_point() and not any(x in k for x in kecuali):
            f = v.float(); s = f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            out[k + '.q'] = torch.round(f / s).clamp(-127, 127).to(torch.int8).contiguous(); out[k + '.s'] = s.to(torch.bfloat16).contiguous()
        else: out[k] = v.to(torch.bfloat16).contiguous()
    return out
# 18 Sep: int8 per-baris GUGUR dua kali (7B 0,2434 → 0,698). FP8 e4m3 (rentang dinamis jauh lebih lebar) dgn skala per-tensor = resep kuantisasi bobot yang lazim.
def kuantisasi_fp8(sd: dict, min_numel: int = 1 << 20, kecuali=KECUALI) -> dict:
    out = {}
    for k, v in sd.items():
        if v.ndim == 2 and v.numel() >= min_numel and v.is_floating_point() and not any(x in k for x in kecuali):
            f = v.float(); s = (f.abs().amax() / 448.0).clamp(min=1e-12)
            out[k + '.f8'] = (f / s).to(torch.float8_e4m3fn).contiguous(); out[k + '.fs'] = s.reshape(1).to(torch.float32)
        else: out[k] = v.to(torch.bfloat16).contiguous()
    return out

def dekuantisasi(sd: dict, dtype=torch.bfloat16) -> dict:
    out = {}
    for k, v in sd.items():
        if k.endswith('.q'): base = k[:-2]; out[base] = (v.float() * sd[base + '.s'].float()).to(dtype)
        elif k.endswith('.f8'): base = k[:-3]; out[base] = (v.float() * sd[base + '.fs'].float()).to(dtype)
        elif k.endswith(('.s', '.fs')): continue
        else: out[k] = v.to(dtype)
    return out
def muat_int8(d: str, device='cuda', dtype=torch.bfloat16) -> 'OmniHF':
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(d, 'omni_config.json'))); m = OmniHF(cfg)
    sd = {}
    for f in sorted(x for x in os.listdir(d) if x.endswith('.safetensors')): sd.update(load_file(os.path.join(d, f)))
    sd = dekuantisasi(sd, dtype); missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith('decoder.embed_tokens')]; assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return atur_atensi(m.to(device=device, dtype=dtype).eval())
