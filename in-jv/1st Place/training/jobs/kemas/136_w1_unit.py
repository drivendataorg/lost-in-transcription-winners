#!/usr/bin/env python3
"""136_w1_unit.py — dump W1 (w2v-BERT CTC + KenLM jv 5-gram) PER UNIT ≤28 dtk (lib_segmen = jalur paket) utk evaluator 128 sbg anggota keluarga lain
(28 Sep 2026; user: "kandidat utama bisakah dikembangkan, anggota baru beda keluarga"). Dekoder = 60_ctc_w2vbert.py eval persis: labels dari tokenizer
(pad → '', '|' → ' ', unk → '⁇' dibuang), pyctcdecode build_ctcdecoder(alpha, beta), beam 64; setelan terbaik w2_skor: alpha 0,3 beta −1,0 (WER 0,2392 vs greedy 0,2816).
Keluaran JSONL per konfigurasi: {"id": klip, "u": [teks per unit]} — format anggota 'oa' evaluator (97/128).
Pakai: 136_w1_unit.py --clips DIR --ids FILE --ckpt DIR --lm jv_5g.bin --out DIR --lib DIR [--cfg greedy,a0.3_b-1.0,a0.5_b-1.0] [--bs 8] [--limit N]"""
import argparse, json, os, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--clips', required=True); ap.add_argument('--ids', required=True); ap.add_argument('--ckpt', required=True); ap.add_argument('--lm', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--lib', required=True); ap.add_argument('--cfg', default='greedy,a0.3_b-1.0,a0.5_b-1.0')
ap.add_argument('--bs', type=int, default=8); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--segmen', type=float, default=28.0)
ap.add_argument('--unigram', default='', help='unigrams.txt (= main.py paket: semua baris; sapuan w2_skor 0,2392 memakai 77.336 unigram)')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, a.lib); from lib_segmen import segmen as potong
import librosa, torch
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
proc = Wav2Vec2BertProcessor.from_pretrained(a.ckpt); model = Wav2Vec2BertForCTC.from_pretrained(a.ckpt).to(dev).eval()
ids = [l.strip() for l in open(a.ids) if l.strip()][: a.limit or None]
U = []   # (klip, unit, audio)
for i in ids:
    y, _ = librosa.load(os.path.join(a.clips, i + '.mp3'), sr=16000, mono=True); y = y.astype(np.float32)
    for ui, s in enumerate(potong(y, 16000, maks=a.segmen)): U.append((i, ui, s))
print(f'klip {len(ids)} · unit {len(U)} · device {dev}', flush=True)
# logits per unit (batch diurut panjang)
urut = sorted(range(len(U)), key=lambda j: len(U[j][2])); LG = [None] * len(U); t0 = time.time()
with torch.no_grad():
    for b0 in range(0, len(urut), a.bs):
        blok = urut[b0:b0 + a.bs]; inp = proc([U[j][2] for j in blok], sampling_rate=16000, return_tensors='pt', padding=True).to(dev)
        lg = model(**inp).logits.float().cpu().numpy()
        # potong padding per unit: panjang logit ∝ panjang audio (fbank 80×2, stride adapter) → pakai attention mask bila ada
        am = inp.get('attention_mask')
        for k, j in enumerate(blok):
            if am is not None:
                n = int(model._get_feat_extract_output_lengths(int(am[k].sum())) if hasattr(model, '_get_feat_extract_output_lengths') else lg.shape[1])
                n = max(1, min(n, lg.shape[1])); LG[j] = lg[k, :n]
            else: LG[j] = lg[k]
        if (b0 // a.bs) % 20 == 0: print(f'DENYUT {min(b0 + a.bs, len(U))}/{len(U)} unit ({time.time()-t0:.0f}s)', flush=True)
print(f'logits {len(U)} unit {time.time()-t0:.0f}s', flush=True)
tok = proc.tokenizer; nlog = LG[0].shape[-1]; v = {t: i for t, i in tok.get_vocab().items() if i < nlog}; labels = [''] * nlog
WB, PAD, UNK = tok.word_delimiter_token, tok.pad_token, tok.unk_token
for tkn, i in v.items(): labels[i] = ' ' if tkn == WB else ('' if tkn == PAD else ('⁇' if tkn == UNK else tkn))
from pyctcdecode import build_ctcdecoder
UNI = [l.strip() for l in open(a.unigram, encoding='utf-8') if l.strip()] if a.unigram else None   # = main.py: _uni semua baris
print(f'unigram {len(UNI) if UNI else 0}', flush=True)
for cfg in a.cfg.split(','):
    t1 = time.time()
    if cfg == 'greedy': hyps = [' '.join(tok.decode(np.argmax(l, -1), skip_special_tokens=True).split()) for l in LG]
    else:
        al = float(cfg.split('_')[0][1:]); be = float(cfg.split('_')[1][1:]); dec = build_ctcdecoder(labels, kenlm_model_path=a.lm, unigrams=UNI, alpha=al, beta=be)
        hyps = [' '.join(dec.decode(l, beam_width=64).replace('⁇', ' ').split()) for l in LG]
    H = {}
    for (ci, ui, _), h in zip(U, hyps): H.setdefault(ci, []).append((ui, h))
    with open(os.path.join(a.out, f'w1_{cfg}.jsonl'), 'w', encoding='utf-8') as f:
        for i in ids: f.write(json.dumps({'id': i, 'u': [s for _, s in sorted(H.get(i, []))], 'cfg': cfg}, ensure_ascii=False) + '\n')
    print(f'SELESAI cfg={cfg} klip={len(ids)} unit={len(U)} detik={time.time()-t1:.0f} contoh={hyps[0][:80]!r}', flush=True)
