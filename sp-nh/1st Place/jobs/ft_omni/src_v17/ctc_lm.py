"""v13 (29 Sep 2026): anggota CTC-7B + KenLM (pyctcdecode) untuk ROVER sebagai PEMILIH (bobot di models/ctc/ctc.json).
Identik dgn instrumen ukur jobs/ft_omni/dekode_ctclm.py: LoRA (r/alpha/sasaran dari lora.json; A/B fp32, autocast bf16), layer_norm per ujaran,
lm_head, log_softmax, label pyctcdecode (0 = blank; bidak kontrol/unk/byte → penanda unik yang dibuang), alpha/beta/beam dari ctc.json, keluaran → terapkan.
Tiap klip diproses independen (tanpa statistik lintas klip). Log hanya progres i/N."""
import json, os, re, multiprocessing as mp
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from konvensi import terapkan

class LoRALinear(nn.Module):   # = latih_encoder.LoRALinear (tanpa dropout; inferensi)
    def __init__(self, base, r, alpha):
        super().__init__(); self.base = base; self.r = r; self.scale = alpha / r
        self.A = nn.Parameter(torch.zeros(r, base.in_features)); self.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x):
        return self.base(x) + (x.to(self.A.dtype) @ self.A.T @ self.B.T).to(x.dtype) * self.scale

def pasang_lora(enc, r, alpha, sasaran):   # = latih_encoder.pasang_lora
    n = 0
    for layer in enc.encoder.layers:
        for nm in sasaran:
            induk, attr = (layer.attention, nm) if '.' not in nm else (getattr(layer, nm.split('.')[0]), nm.split('.')[1])
            setattr(induk, attr, LoRALinear(getattr(induk, attr), r, alpha)); n += 1
    return n

def _enc(enc, w, dev):   # = latih_encoder.encoder_forward utk satu ujaran
    t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)); x = F.layer_norm(t, t.shape).unsqueeze(0).to(dev, enc.feature_projection.projection.weight.dtype)
    mask = torch.ones(1, x.shape[1], dtype=torch.long, device=dev)
    h = enc(x, attention_mask=mask).last_hidden_state; fl = int(enc._get_feat_extract_output_lengths(torch.tensor([x.shape[1]]))[0])
    return h[0, :fl]

def jalankan(ctc_dir, audios, dev, log):
    """audios: list np.float32 16 kHz (satu per klip). Kembalikan list teks (setelah terapkan), urutan sama."""
    from transformers import Wav2Vec2ForCTC
    from safetensors.torch import load_file
    import sentencepiece as spm
    from pyctcdecode import build_ctcdecoder
    K = json.load(open(ctc_dir / 'ctc.json')); cfg = json.load(open(ctc_dir / 'lora.json'))
    model = Wav2Vec2ForCTC.from_pretrained(str(ctc_dir / 'base'), torch_dtype=torch.bfloat16); enc = model.wav2vec2; head = model.lm_head.float()
    pasang_lora(enc, cfg['r'], cfg['alpha'], cfg['sasaran'])
    st = load_file(str(ctc_dir / 'lora.safetensors')); nab = sorted(k for k in enc.state_dict() if k.endswith('.A') or k.endswith('.B'))
    assert sorted(st) == nab, f'GAGAL-NYARING: LoRA CTC {len(st)} tensor vs {len(nab)} modul'
    enc.load_state_dict(st, strict=False); head.load_state_dict(load_file(str(ctc_dir / 'head.safetensors'))); enc.to(dev).eval(); head.to(dev).eval()
    sp = spm.SentencePieceProcessor(model_file=str(ctc_dir / 'base' / 'omniASR_tokenizer_written_v2.model')); V = sp.get_piece_size(); assert V == head.out_features, (V, head.out_features)
    labels = ['' if i == 0 else (f'<x{i}>' if (sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i)) else sp.id_to_piece(i)) for i in range(V)]
    assert len(set(labels)) == V, 'GAGAL-NYARING: label pyctcdecode tidak unik'
    dec = build_ctcdecoder(labels, kenlm_model_path=str(ctc_dir / K['lm']), alpha=float(K['alpha']), beta=float(K['beta']))
    XRE = re.compile(r'<x\d+>'); out = [''] * len(audios); CH = int(K.get('chunk', 48)); ac = torch.autocast('cuda', dtype=torch.bfloat16) if dev == 'cuda' else torch.autocast('cpu', enabled=False)
    with mp.get_context('fork').Pool(max(1, min(16, (os.cpu_count() or 2) - 1))) as pool:
        for s in range(0, len(audios), CH):
            L = []
            with torch.inference_mode(), ac:
                for w in audios[s:s + CH]: L.append(torch.log_softmax(head(_enc(enc, w, dev).float()), -1).float().cpu().numpy())
            for j, t in enumerate(dec.decode_batch(pool, L, beam_width=int(K['beam']))): out[s + j] = terapkan(re.sub(r'\s+', ' ', XRE.sub('', t)).strip())
            log(f'CTC {min(s + CH, len(audios))}/{len(audios)}')
    del model, enc, head
    if dev == 'cuda': torch.cuda.empty_cache()
    return out
