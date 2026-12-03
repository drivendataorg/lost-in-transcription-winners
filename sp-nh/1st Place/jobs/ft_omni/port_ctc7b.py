"""14 Sep: PORT omniASR_CTC_7B_v2 (fairseq2 .pt, 26 GB fp32) → transformers Wav2Vec2ForCTC bf16 safetensors. Aturan pemetaan = port CTC-1B (port_nhi/port_ctc.py,
terbukti 6/6 identik fairseq2) + dimensi dari bobot (bukan tebakan). torch.load(mmap=True) → RAM rendah (bisa di CPU.8V.32G). Gagal nyaring: kunci tak terpetakan /
hilang / bentuk beda. Sanity (bukan fidelitas fairseq2 — tak ada referensi): greedy CTC pada N klip dev nhi + WER vs transkrip (port rusak → WER ≈1). Resume/skip-done: keluaran ada → lewati.
Pakai: port_ctc7b.py --ckpt omniASR-CTC-7B-v2.pt --spm omniASR_tokenizer_written_v2.model --dev $LIT_DATA/dev16k --dev-meta … --out $LIT_DATA/hf_ctc7b [--n-sanity 20] [--device cuda]"""
import argparse, os, re, sys, json, time, csv, shutil
import numpy as np, torch, soundfile as sf, sentencepiece as spm
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from konvensi import terapkan; from score_official import normalize_text; import jiwer
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--spm', required=True); ap.add_argument('--dev', required=True); ap.add_argument('--dev-meta', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--n-sanity', type=int, default=20); ap.add_argument('--device', default='cpu'); ap.add_argument('--wer-maks', type=float, default=0.9)
a = ap.parse_args()
def log(*x): print(time.strftime('[%H:%M:%S]'), *x, flush=True)
if os.path.exists(os.path.join(a.out, 'PORT-NOTES.json')): log('skip-done: sudah ada', a.out); sys.exit(0)
t0 = time.time()
try: ck = torch.load(a.ckpt, map_location='cpu', weights_only=False, mmap=True); log('ckpt mmap')
except Exception as e: log('mmap gagal:', repr(e)[:100], '→ load biasa'); ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
if any(k.startswith('module.') for k in sd): sd = {k[len('module.'):]: v for k, v in sd.items()}
log('ckpt dimuat', round(time.time() - t0), 's; kunci', len(sd))
def shp(k): return tuple(sd[k].shape)
L = 1 + max(int(m.group(1)) for k in sd for m in [re.match(r'encoder\.layers\.(\d+)\.', k)] if m); D = shp('encoder.layers.0.self_attn.q_proj.weight')[0]; FF = shp('encoder.layers.0.ffn.inner_proj.weight')[0]
V = shp('final_proj.weight')[0]; heads = 16; assert D in (1280, 2048), D
cfg = Wav2Vec2Config(vocab_size=V, hidden_size=D, num_hidden_layers=L, num_attention_heads=heads, intermediate_size=FF, conv_dim=[512] * 7, conv_kernel=[10, 3, 3, 3, 3, 2, 2], conv_stride=[5, 2, 2, 2, 2, 2, 2], conv_bias=True,
                    feat_extract_norm='layer', do_stable_layer_norm=True, num_conv_pos_embeddings=128, num_conv_pos_embedding_groups=16, feat_extract_activation='gelu', hidden_act='gelu', layer_norm_eps=1e-5,
                    apply_spec_augment=False, mask_time_prob=0.0, hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0, final_dropout=0.0, layerdrop=0.0, pad_token_id=0, ctc_loss_reduction='mean', ctc_zero_infinity=True)
log(f'cfg: L={L} D={D} FF={FF} V={V}')
with torch.device('meta'): model = Wav2Vec2ForCTC(cfg)
hf_keys = set(model.state_dict().keys())
RULES = [
    (r'^encoder_frontend\.feature_extractor\.layers\.(\d+)\.conv\.(weight|bias)$', r'wav2vec2.feature_extractor.conv_layers.\1.conv.\2'),
    (r'^encoder_frontend\.feature_extractor\.layers\.(\d+)\.layer_norm\.(weight|bias)$', r'wav2vec2.feature_extractor.conv_layers.\1.layer_norm.\2'),
    (r'^encoder_frontend\.post_extract_layer_norm\.(weight|bias)$', r'wav2vec2.feature_projection.layer_norm.\1'),
    (r'^encoder_frontend\.model_dim_proj\.(weight|bias)$', r'wav2vec2.feature_projection.projection.\1'),
    (r'^encoder_frontend\.pos_encoder\.conv\.bias$', r'wav2vec2.encoder.pos_conv_embed.conv.bias'),
    (r'^encoder_frontend\.pos_encoder\.conv\.weight_g$', r'wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original0'),
    (r'^encoder_frontend\.pos_encoder\.conv\.weight_v$', r'wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original1'),
    (r'^encoder_frontend\.pos_encoder\.conv\.parametrizations\.weight\.original0$', r'wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original0'),
    (r'^encoder_frontend\.pos_encoder\.conv\.parametrizations\.weight\.original1$', r'wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original1'),
    (r'^encoder\.layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)$', r'wav2vec2.encoder.layers.\1.attention.q_proj.\2'),
    (r'^encoder\.layers\.(\d+)\.self_attn\.k_proj\.(weight|bias)$', r'wav2vec2.encoder.layers.\1.attention.k_proj.\2'),
    (r'^encoder\.layers\.(\d+)\.self_attn\.v_proj\.(weight|bias)$', r'wav2vec2.encoder.layers.\1.attention.v_proj.\2'),
    (r'^encoder\.layers\.(\d+)\.self_attn\.output_proj\.(weight|bias)$', r'wav2vec2.encoder.layers.\1.attention.out_proj.\2'),
    (r'^encoder\.layers\.(\d+)\.self_attn_layer_norm\.(weight|bias)$', r'wav2vec2.encoder.layers.\1.layer_norm.\2'),
    (r'^encoder\.layers\.(\d+)\.ffn\.inner_proj\.(weight|bias)$', r'wav2vec2.encoder.layers.\1.feed_forward.intermediate_dense.\2'),
    (r'^encoder\.layers\.(\d+)\.ffn\.output_proj\.(weight|bias)$', r'wav2vec2.encoder.layers.\1.feed_forward.output_dense.\2'),
    (r'^encoder\.layers\.(\d+)\.ffn_layer_norm\.(weight|bias)$', r'wav2vec2.encoder.layers.\1.final_layer_norm.\2'),
    (r'^encoder\.layer_norm\.(weight|bias)$', r'wav2vec2.encoder.layer_norm.\1'),
    (r'^final_proj\.(weight|bias)$', r'lm_head.\1'),
]
peta = {}; unmapped = []
for k in sd:
    for pat, rep in RULES:
        if re.match(pat, k): peta[k] = re.sub(pat, rep, k); break
    else: unmapped.append(k)
unmapped = [k for k in unmapped if not k.startswith(('masker.', 'encoder_frontend.first_pass_dropout'))]
missing = sorted(hf_keys - set(peta.values())); extra = sorted(set(peta.values()) - hf_keys)
log('unmapped', len(unmapped), unmapped[:5], '| missing', len(missing), missing[:5], '| extra', len(extra), extra[:5])
assert not unmapped and not missing and not extra, 'PORT-FAILED: pemetaan tak lengkap'
# muat per tensor ke bf16 (RAM rendah): bangun model sungguhan di CPU bf16 lalu isi
model = Wav2Vec2ForCTC(cfg).to(torch.bfloat16).eval(); hf = model.state_dict(); bad = []
with torch.no_grad():
    for i, (k, hk) in enumerate(peta.items()):
        v = sd[k]
        if tuple(v.shape) != tuple(hf[hk].shape): bad.append((k, tuple(v.shape), tuple(hf[hk].shape))); continue
        hf[hk].copy_(v.to(torch.bfloat16))
        if (i + 1) % 400 == 0: log(f'DENYUT salin {i + 1}/{len(peta)}')
assert not bad, f'PORT-FAILED: bentuk beda {bad[:5]}'
model.load_state_dict(hf, strict=True); del sd, ck; log('bobot terisi', round(time.time() - t0), 's')
# sanity: greedy CTC pada klip dev nhi (tanpa fine-tune) — blank = pad_token_id 0 (port CTC-1B: ctc_blank 0)
sp = spm.SentencePieceProcessor(model_file=a.spm); assert sp.get_piece_size() == V, (sp.get_piece_size(), V)
rows = [r for r in csv.DictReader(open(a.dev_meta, encoding='utf-8'), delimiter='\t') if r['language'] == 'nhi'][:a.n_sanity]
dev = a.device; model.to(dev); R = []; Hy = []
for i, r in enumerate(rows):
    k = os.path.splitext(r['audio_filename'])[0]; w, sr = sf.read(os.path.join(a.dev, k + '.wav'), dtype='float32'); assert sr == 16000
    if w.ndim > 1: w = w.mean(1)
    x = torch.from_numpy(w)[None]; x = torch.nn.functional.layer_norm(x, x.shape[1:]).to(dev, torch.bfloat16)
    with torch.inference_mode(): ids = model(x).logits[0].float().argmax(-1).tolist()
    out = []; prev = None
    for t in ids:
        if t != prev and t != 0: out.append(t)
        prev = t
    hyp = terapkan(sp.decode(out)); R.append(normalize_text(r['transcript'])); Hy.append(normalize_text(hyp))
    if i < 3: log('contoh', k[:8], '| ref:', R[-1][:70], '| hyp:', Hy[-1][:70])
    if (i + 1) % 5 == 0: log(f'DENYUT sanity {i + 1}/{len(rows)}')
wer = jiwer.wer(R, Hy); log(f'sanity WER nhi zero-shot CTC-7B ({len(rows)} klip): {100 * wer:.1f}')
assert wer < a.wer_maks, f'PORT-FAILED: WER sanity {wer:.3f} ≥ {a.wer_maks} (port rusak?)'
os.makedirs(a.out, exist_ok=True); model.to('cpu').save_pretrained(a.out, safe_serialization=True); shutil.copy(a.spm, os.path.join(a.out, 'omniASR_tokenizer_written_v2.model'))
json.dump({'source': 'omniASR-CTC-7B-v2.pt (fairseq2) → Wav2Vec2ForCTC bf16', 'ctc_blank': 0, 'input': '16 kHz mono, layer_norm per ujaran', 'L': L, 'D': D, 'FF': FF, 'V': V, 'sanity_wer_nhi': round(100 * wer, 2), 'n_sanity': len(rows)}, open(os.path.join(a.out, 'PORT-NOTES.json'), 'w'), indent=1)
print(f'PORT-OK n={len(peta)} tensor L={L} D={D} sanity_wer_nhi={100 * wer:.1f}', flush=True)
