#!/usr/bin/env python3
"""EKSPOR PARAKEET-TDT (.nemo) → format runtime tanpa NeMo (kemas/parakeet_rt.py): meta.json · enc.safetensors (kunci transformers ParakeetEncoder)
· dec.safetensors (emb/lstm/j_enc/j_pred/j_out). Jalan di venv NeMo. Pemetaan kunci encoder EKSPLISIT + cek bentuk; kunci NeMo yang tak terpetakan ⇒ gagal
(kecuali buffer pos_enc.pe yang dihitung ulang transformers). Pembanding kesetaraan = hyp NeMo dari dekode_parakeet.py (uji_setara.py).
Pakai: ekspor_parakeet.py --nemo X.nemo --out DIR"""
import argparse, json, os, re
import torch
from safetensors.torch import save_file
from nemo.collections.asr.models import ASRModel
ap = argparse.ArgumentParser(); ap.add_argument('--nemo', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
m = ASRModel.restore_from(a.nemo, map_location='cpu').eval(); c = m.cfg
E, P, Dc, Jc = c.encoder, c.preprocessor, c.decoder, c.joint
print('encoder', {k: E.get(k) for k in ('feat_in', 'n_layers', 'd_model', 'n_heads', 'ff_expansion_factor', 'conv_kernel_size', 'subsampling', 'subsampling_factor',
                                       'subsampling_conv_channels', 'xscaling', 'self_attention_model', 'pos_emb_max_len', 'untie_biases', 'use_bias', 'conv_norm_type')}, flush=True)
print('preprocessor', {k: P.get(k) for k in ('features', 'n_fft', 'window_size', 'window_stride', 'window', 'dither', 'normalize', 'preemph', 'log', 'mag_power',
                                            'pad_to', 'frame_splicing', 'log_zero_guard_type', 'log_zero_guard_value')}, flush=True)
assert E.subsampling == 'dw_striding' and E.self_attention_model == 'rel_pos', 'arsitektur encoder bukan FastConformer dw_striding/rel_pos'
assert P.get('normalize') == 'per_feature' and P.get('window', 'hann') == 'hann' and P.get('log', True), 'preprocessor tak standar'
sr = int(P.get('sample_rate', 16000)); assert sr == 16000
enc_cfg = dict(hidden_size=E.d_model, num_hidden_layers=E.n_layers, num_attention_heads=E.n_heads, num_key_value_heads=E.n_heads,
               intermediate_size=E.d_model * E.ff_expansion_factor, hidden_act='silu', attention_bias=bool(E.get('use_bias', True)),
               conv_kernel_size=E.conv_kernel_size, subsampling_conv_kernel_size=3, subsampling_conv_stride=2, subsampling_factor=E.subsampling_factor,
               subsampling_conv_channels=E.subsampling_conv_channels, num_mel_bins=E.feat_in, dropout=0.0, dropout_positions=0.0, layerdrop=0.0,
               activation_dropout=0.0, attention_dropout=0.0, max_position_embeddings=max(5000, int(E.get('pos_emb_max_len', 5000))),
               scale_input=bool(E.get('xscaling', True)))
pre = dict(n_mels=int(P.features), hop=int(round(P.window_stride * sr)), win=int(round(P.window_size * sr)), n_fft=int(P.n_fft or 512),
           preemph=float(P.get('preemph', 0.97) if P.get('preemph', 0.97) is not None else 0.0))
# --- encoder: NeMo → transformers ---
ganti = [(r'^encoder\.pre_encode\.conv\.(\d+)\.', r'subsampling.layers.\1.'), (r'^encoder\.pre_encode\.out\.', 'subsampling.linear.'),
         (r'\.self_attn\.linear_q\.', '.self_attn.q_proj.'), (r'\.self_attn\.linear_k\.', '.self_attn.k_proj.'), (r'\.self_attn\.linear_v\.', '.self_attn.v_proj.'),
         (r'\.self_attn\.linear_out\.', '.self_attn.o_proj.'), (r'\.self_attn\.linear_pos\.', '.self_attn.relative_k_proj.'),
         (r'\.self_attn\.pos_bias_u$', '.self_attn.bias_u'), (r'\.self_attn\.pos_bias_v$', '.self_attn.bias_v'), (r'\.conv\.batch_norm\.', '.conv.norm.'),
         (r'^encoder\.', '')]
sd = m.state_dict(); enc = {}
for k, v in sd.items():
    if not k.startswith('encoder.') or k.startswith('encoder.pos_enc.'): continue
    h = k
    for pat, rep in ganti: h = re.sub(pat, rep, h)
    enc[h] = v.detach().float().contiguous()
# 28 Sep (1112ek FAIL): v3 use_bias=False ⇒ konv NeMo TANPA bias, sedangkan transformers 4.57 ParakeetEncoderConvolutionModule selalu bias=True
#   ⇒ isi bias konv yang tak ada dgn NOL (setara persis). Kunci lain tetap harus cocok ketat di runtime.
nol = 0
for n in range(E.n_layers):
    for cv in ('pointwise_conv1', 'depthwise_conv', 'pointwise_conv2'):
        kw, kb = f'layers.{n}.conv.{cv}.weight', f'layers.{n}.conv.{cv}.bias'
        if kw in enc and kb not in enc: enc[kb] = torch.zeros(enc[kw].shape[0]); nol += 1
print(f'bias konv diisi nol: {nol} (use_bias={E.get("use_bias")})', flush=True)
# cek kunci/bentuk vs transformers ParakeetEncoder dilakukan di venv RUNTIME (uji_setara.py → ParakeetRT: strict), bukan di venv NeMo
# --- dekoder & joint ---
V = m.tokenizer.vocab_size; blank = m.decoder.blank_idx; assert blank == V, (blank, V)
dur = list(c.model_defaults.get('tdt_durations') or c.get('decoding', {}).get('durations') or []); assert dur and dur[0] == 0, f'durasi TDT {dur}'
lstm = [x for x in m.decoder.prediction['dec_rnn'].modules() if isinstance(x, torch.nn.LSTM)]; assert len(lstm) == 1, 'LSTM prediction net tak tunggal'
lstm = lstm[0]; assert lstm.proj_size == 0 and not lstm.bidirectional and not lstm.batch_first, 'LSTM tak standar'
lin = [x for x in m.joint.joint_net if isinstance(x, torch.nn.Linear)]; assert len(lin) == 1, 'joint_net tak tunggal-Linear'
assert isinstance(m.joint.joint_net[0], torch.nn.ReLU), f'aktivasi joint {m.joint.joint_net[0]}'
dec = {}
for nm, mod in (('emb', m.decoder.prediction['embed']), ('lstm', lstm), ('j_enc', m.joint.enc), ('j_pred', m.joint.pred), ('j_out', lin[0])):
    for k, v in mod.state_dict().items(): dec[f'{nm}.{k}'] = v.detach().float().contiguous()
assert dec['j_out.weight'].shape[0] == V + 1 + len(dur), (dec['j_out.weight'].shape, V, dur)
tk = m.tokenizer
pieces = [tk.tokenizer.id_to_piece(i) for i in range(V)] if hasattr(tk, 'tokenizer') and hasattr(tk.tokenizer, 'id_to_piece') else tk.ids_to_tokens(list(range(V)))
ms = c.get('decoding', {}).get('greedy', {}).get('max_symbols', 10)
meta = dict(enc_cfg=enc_cfg, pre=pre, vocab_size=V, pred_hidden=lstm.hidden_size, pred_layers=lstm.num_layers, joint_hidden=m.joint.enc.out_features,
            enc_hidden=E.d_model, durations=dur, pieces=pieces, max_symbols=ms, sumber=os.path.basename(a.nemo))
json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False)
fz = m.preprocessor.featurizer; assert int(fz.n_fft) == pre['n_fft'] and int(fz.hop_length) == pre['hop'] and int(fz.win_length) == pre['win'], 'param STFT beda'
pre['preemph'] = float(fz.preemph) if fz.preemph is not None else 0.0; assert fz.mag_power == 2.0 and fz.log_zero_guard_type == 'add' and fz.normalize == 'per_feature', 'fitur tak standar'
assert abs(fz.log_zero_guard_value_fn(torch.zeros(1)) - 2 ** -24) < 1e-12 if callable(getattr(fz, 'log_zero_guard_value_fn', None)) else True
save_file({'fb': fz.fb.detach().float().contiguous(), 'window': fz.window.detach().float().contiguous()}, os.path.join(a.out, 'pre.safetensors'))
json.dump(meta | {'pre': pre}, open(os.path.join(a.out, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False)
save_file(enc, os.path.join(a.out, 'enc.safetensors')); save_file(dec, os.path.join(a.out, 'dec.safetensors'))
tot = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out))
print(f'EKSPOR-OK kunci enc {len(enc)} · dec {len(dec)} · vocab {V} · durasi {dur} · max_symbols {ms} · pred {lstm.hidden_size}×{lstm.num_layers} · joint {m.joint.enc.out_features}'
      f' · mel {pre} · xscaling {enc_cfg["scale_input"]} · ukuran {tot/1e9:.2f} GB', flush=True)
