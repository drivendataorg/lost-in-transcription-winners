"""Port omniASR_LLM_7B_v2 (fairseq2 .pt) → OmniHF (transformers). Gagal nyaring bila ada kunci tak terpetakan/bentuk beda.
Uji fidelitas: (a) audio_emb (keluaran encoder_proj) vs referensi fairseq2 (max|d|), (b) logit langkah-1 vs referensi, (c) transkrip greedy identik.
Pakai: port_omni.py --ckpt omniASR-LLM-7B-v2.pt --ref out_ref/ --out hf_omni7b/ [--device cpu]"""
import argparse, json, os, re, sys, time, torch   # DENYUT: log per klip; resume tidak berlaku (satu lintasan)
from safetensors.torch import save_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from omni_hf import OmniHF
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--ref', required=True); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cpu'); ap.add_argument('--dtype', default='float32'); ap.add_argument('--spm', default='omniASR_tokenizer_written_v2.model'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--no-save', action='store_true')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
def log(*x): print(f'[{time.strftime("%H:%M:%S")}]', *x, flush=True)
info = json.load(open(os.path.join(a.ref, 'info.json'))); log('info ref:', {k: info.get(k) for k in ('special_lid_marker', 'bos', 'eos', 'vocab', 'lang_ids', 'encoder_stacking')})
t0 = time.time(); ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
if any(k.startswith('module.') for k in sd): sd = {k[len('module.'):]: v for k, v in sd.items()}
log('ckpt dimuat', round(time.time() - t0), 's; kunci', len(sd))
# --- dimensi dari bobot (bukan tebakan) ---
def shp(k): return tuple(sd[k].shape)
enc_layers = 1 + max(int(m.group(1)) for k in sd for m in [re.match(r'encoder\.layers\.(\d+)\.', k)] if m)
dec_layers = 1 + max(int(m.group(1)) for k in sd for m in [re.match(r'llama_decoder\.layers\.(\d+)\.', k)] if m)
enc_dim = shp('encoder.layers.0.self_attn.q_proj.weight')[0]; enc_ffn = shp('encoder.layers.0.ffn.inner_proj.weight')[0]
dec_dim = shp('llama_decoder.layers.0.self_attn.q_proj.weight')[0]; dec_kv = shp('llama_decoder.layers.0.self_attn.k_proj.weight')[0]; dec_ffn = shp('llama_decoder.layers.0.ffn.gate_proj.weight')[0]
enc_heads = 16 if enc_dim == 2048 else (16 if enc_dim == 1280 else None); dec_heads = 8 if dec_dim == 4096 else None
head_dim = dec_dim // dec_heads; kv_heads = dec_kv // head_dim
vocab = info['vocab']; n_special = shp('text_frontend.weight')[0] - vocab; n_langs = shp('lang_embeddings.weight')[0]
stacking = int(info.get('encoder_stacking') or 1); assert shp('encoder_proj.weight')[1] == enc_dim * stacking, (shp('encoder_proj.weight'), enc_dim, stacking)
cfg = {'encoder': {'dim': enc_dim, 'layers': enc_layers, 'heads': enc_heads, 'ffn': enc_ffn}, 'decoder': {'dim': dec_dim, 'ffn': dec_ffn, 'layers': dec_layers, 'heads': dec_heads, 'kv_heads': kv_heads, 'eps': 1e-5, 'rope_theta': 10000.0, 'max_pos': 8192},
       'vocab': vocab, 'n_special': n_special, 'n_langs': n_langs, 'lid_marker': info['special_lid_marker'], 'bos': info['bos'], 'eos': info['eos'], 'pad': info['pad'], 'stacking': stacking,
       'encoder_proj_bias': 'encoder_proj.bias' in sd, 'final_proj_bias': 'final_proj.bias' in sd, 'lang_ids': info.get('lang_ids'), 'source': 'omniASR_LLM_7B_v2 (fairseq2) → OmniHF', 'ref_run': a.ref}
log('cfg', json.dumps({k: v for k, v in cfg.items() if k != 'lang_ids'}))
dt = getattr(torch, a.dtype)
with torch.device(a.device): model = OmniHF(cfg).to(dtype=dt).eval()   # bangun langsung di device target (VRAM 96 GB) → RAM box cukup utk ckpt 29 GB
hf = model.state_dict(); hf = {k: v for k, v in hf.items() if not k.startswith('decoder.embed_tokens')}
def permute(w, n_heads):   # fairseq2 RoPE interleaved → HF rotate-half (sama dgn convert_llama_weights_to_hf)
    d1, d2 = w.shape; return w.view(n_heads, d1 // n_heads // 2, 2, d2).transpose(1, 2).reshape(d1, d2)
R = [  # encoder (= port CTC 1B, tanpa lm_head)
    (r'^encoder_frontend\.feature_extractor\.layers\.(\d+)\.conv\.(weight|bias)$', r'encoder.feature_extractor.conv_layers.\1.conv.\2'),
    (r'^encoder_frontend\.feature_extractor\.layers\.(\d+)\.layer_norm\.(weight|bias)$', r'encoder.feature_extractor.conv_layers.\1.layer_norm.\2'),
    (r'^encoder_frontend\.post_extract_layer_norm\.(weight|bias)$', r'encoder.feature_projection.layer_norm.\1'),
    (r'^encoder_frontend\.model_dim_proj\.(weight|bias)$', r'encoder.feature_projection.projection.\1'),
    (r'^encoder_frontend\.pos_encoder\.conv\.bias$', r'encoder.encoder.pos_conv_embed.conv.bias'),
    (r'^encoder_frontend\.pos_encoder\.conv\.weight_g$', r'encoder.encoder.pos_conv_embed.conv.parametrizations.weight.original0'),
    (r'^encoder_frontend\.pos_encoder\.conv\.weight_v$', r'encoder.encoder.pos_conv_embed.conv.parametrizations.weight.original1'),
    (r'^encoder_frontend\.pos_encoder\.conv\.parametrizations\.weight\.original0$', r'encoder.encoder.pos_conv_embed.conv.parametrizations.weight.original0'),
    (r'^encoder_frontend\.pos_encoder\.conv\.parametrizations\.weight\.original1$', r'encoder.encoder.pos_conv_embed.conv.parametrizations.weight.original1'),
    (r'^encoder\.layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)$', r'encoder.encoder.layers.\1.attention.q_proj.\2'),
    (r'^encoder\.layers\.(\d+)\.self_attn\.k_proj\.(weight|bias)$', r'encoder.encoder.layers.\1.attention.k_proj.\2'),
    (r'^encoder\.layers\.(\d+)\.self_attn\.v_proj\.(weight|bias)$', r'encoder.encoder.layers.\1.attention.v_proj.\2'),
    (r'^encoder\.layers\.(\d+)\.self_attn\.output_proj\.(weight|bias)$', r'encoder.encoder.layers.\1.attention.out_proj.\2'),
    (r'^encoder\.layers\.(\d+)\.self_attn_layer_norm\.(weight|bias)$', r'encoder.encoder.layers.\1.layer_norm.\2'),
    (r'^encoder\.layers\.(\d+)\.ffn\.inner_proj\.(weight|bias)$', r'encoder.encoder.layers.\1.feed_forward.intermediate_dense.\2'),
    (r'^encoder\.layers\.(\d+)\.ffn\.output_proj\.(weight|bias)$', r'encoder.encoder.layers.\1.feed_forward.output_dense.\2'),
    (r'^encoder\.layers\.(\d+)\.ffn_layer_norm\.(weight|bias)$', r'encoder.encoder.layers.\1.final_layer_norm.\2'),
    (r'^encoder\.layer_norm\.(weight|bias)$', r'encoder.encoder.layer_norm.\1'),
    # decoder llama
    (r'^llama_decoder\.layers\.(\d+)\.self_attn\.q_proj\.weight$', r'decoder.layers.\1.self_attn.q_proj.weight'),
    (r'^llama_decoder\.layers\.(\d+)\.self_attn\.k_proj\.weight$', r'decoder.layers.\1.self_attn.k_proj.weight'),
    (r'^llama_decoder\.layers\.(\d+)\.self_attn\.v_proj\.weight$', r'decoder.layers.\1.self_attn.v_proj.weight'),
    (r'^llama_decoder\.layers\.(\d+)\.self_attn\.output_proj\.weight$', r'decoder.layers.\1.self_attn.o_proj.weight'),
    (r'^llama_decoder\.layers\.(\d+)\.self_attn_layer_norm\.weight$', r'decoder.layers.\1.input_layernorm.weight'),
    (r'^llama_decoder\.layers\.(\d+)\.ffn\.gate_proj\.weight$', r'decoder.layers.\1.mlp.gate_proj.weight'),
    (r'^llama_decoder\.layers\.(\d+)\.ffn\.inner_proj\.weight$', r'decoder.layers.\1.mlp.up_proj.weight'),
    (r'^llama_decoder\.layers\.(\d+)\.ffn\.output_proj\.weight$', r'decoder.layers.\1.mlp.down_proj.weight'),
    (r'^llama_decoder\.layers\.(\d+)\.ffn_layer_norm\.weight$', r'decoder.layers.\1.post_attention_layernorm.weight'),
    (r'^llama_decoder\.layer_norm\.weight$', r'decoder.norm.weight'),
    # sisanya
    (r'^encoder_proj\.(weight|bias)$', r'encoder_proj.\1'), (r'^text_frontend\.weight$', r'text_embed.weight'), (r'^lang_embeddings\.weight$', r'lang_embed.weight'), (r'^final_proj\.(weight|bias)$', r'final_proj.\1'),
]
new = {}; unmapped = []
for k, v in sd.items():
    for pat, rep in R:
        if re.match(pat, k):
            nk = re.sub(pat, rep, k)
            if re.search(r'decoder\.layers\.\d+\.self_attn\.q_proj\.weight', nk): v = permute(v, dec_heads)
            elif re.search(r'decoder\.layers\.\d+\.self_attn\.k_proj\.weight', nk): v = permute(v, kv_heads)
            new[nk] = v; break
    else: unmapped.append(k)
unmapped = [k for k in unmapped if not k.startswith(('masker.', 'encoder_frontend.first_pass_dropout')) and 'pos_encoder.freqs' not in k and 'rotary' not in k]
missing = [k for k in hf if k not in new]; extra = [k for k in new if k not in hf]
bad = [(k, tuple(new[k].shape), tuple(hf[k].shape)) for k in new if k in hf and tuple(new[k].shape) != tuple(hf[k].shape)]
log('unmapped', len(unmapped), unmapped[:8]); log('missing', len(missing), missing[:8]); log('extra', len(extra), extra[:8]); log('shape bad', bad[:5])
if unmapped or missing or extra or bad: log('PORT-FAILED mapping'); sys.exit(2)
model.load_state_dict({k: v.to(device=a.device, dtype=dt) for k, v in new.items()}, strict=False); log('state dict dimuat (strict pada kunci non-embed_tokens)'); del sd, ck, new
import gc; gc.collect()
# --- fidelitas ---
import soundfile as sf
REFT = os.path.join(a.ref, 'ref_omni.tsv'); CEK = os.path.isfile(REFT)   # reference outputs are only for this check; info.json above is the required part
if not CEK: log('reference outputs (ref_omni.tsv, antara_*.pt, clips) not found: fidelity check skipped')
rows = [l.rstrip('\n').split('\t') for l in open(REFT, encoding='utf-8')] if CEK else []
if a.limit: rows = rows[:a.limit]
import sentencepiece as spm; sp = spm.SentencePieceProcessor(model_file=a.spm); assert sp.get_piece_size() == vocab, (sp.get_piece_size(), vocab)
res = []; ok = 0
for i, (w, lang, ref_hyp) in enumerate(rows):
    wav, sr = sf.read(os.path.join(a.ref, 'clips', w), dtype='float32'); assert sr == 16000
    lid = cfg['lang_ids'][f'{lang}_Latn']; toks, first, aemb = model.transcribe_ids(torch.from_numpy(wav).to(a.device), lid, return_logits=True)
    ant = torch.load(os.path.join(a.ref, f'antara_{i}.pt'), weights_only=False); ra = ant['audio_emb'][0][0] if ant['audio_emb'] else None; rl = ant['logits'][0] if ant['logits'] else None
    d_emb = (aemb[0].float().cpu()[:ra.shape[0]] - ra[:aemb.shape[1]]).abs() if ra is not None else None
    d_log = (first[0] - rl.reshape(-1, rl.shape[-1])[-1]).abs() if rl is not None else None
    hyp = sp.decode(toks) if sp else ' '.join(map(str, toks))
    same = (hyp.strip() == ref_hyp.strip()); ok += same
    r = {'clip': w, 'lang': lang, 'frames': [int(aemb.shape[1]), int(ra.shape[0]) if ra is not None else None], 'emb_max_abs': float(d_emb.max()) if d_emb is not None else None, 'emb_mean_abs': float(d_emb.mean()) if d_emb is not None else None,
         'logit1_max_abs': float(d_log.max()) if d_log is not None else None, 'argmax1_same': bool(int(first.argmax()) == int(rl.reshape(-1, rl.shape[-1])[-1].argmax())) if rl is not None else None, 'hyp_port': hyp, 'hyp_ref': ref_hyp, 'same': same}
    res.append(r); log(('OK  ' if same else 'DIFF'), w[:8], lang, f"emb max|d| {r['emb_max_abs']} logit1 max|d| {r['logit1_max_abs']} argmax1 {r['argmax1_same']}", '| port:', hyp[:70], '| ref:', ref_hyp[:70])
json.dump(res, open(os.path.join(a.out, 'fidelity.json'), 'w'), ensure_ascii=False, indent=1); log(f'transkrip identik {ok}/{len(rows)}')
# --- simpan bf16 safetensors (shard 4 GB) ---
SKIP = '' if CEK else ' (fidelity check skipped)'
if a.no_save: print(('PORT-SMOKE-OK' + SKIP) if ok == len(rows) else f'PORT-SMOKE-PARTIAL {ok}/{len(rows)}', flush=True); sys.exit(0)
st = {k: v.detach().to('cpu', dtype=torch.bfloat16).contiguous() for k, v in model.state_dict().items() if not k.startswith('decoder.embed_tokens')}   # salin per-tensor ke CPU bf16 (±15 GB)
shard, size, n, idx = {}, 0, 0, {}
for k, v in st.items():
    if size + v.numel() * 2 > 4e9 and shard: save_file(shard, os.path.join(a.out, f'model-{n:05d}.safetensors')); n += 1; shard, size = {}, 0
    shard[k] = v; size += v.numel() * 2; idx[k] = n
if shard: save_file(shard, os.path.join(a.out, f'model-{n:05d}.safetensors'))
json.dump(cfg, open(os.path.join(a.out, 'omni_config.json'), 'w'), indent=1); log('tersimpan', n + 1, 'shard →', a.out)
print(('PORT-OK' + SKIP) if ok == len(rows) else f'PORT-PARTIAL {ok}/{len(rows)}', flush=True)
