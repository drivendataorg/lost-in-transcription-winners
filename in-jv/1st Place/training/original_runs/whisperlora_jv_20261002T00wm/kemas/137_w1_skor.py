#!/usr/bin/env python3
"""137_w1_skor.py — W1 (w2v-BERT CTC) sebagai HAKIM AKUSTIK sampel Omni (28 Sep 2026; pra-registrasi RENCANA-V2 23:4x).
Untuk tiap unit ≤28 dtk (lib_segmen = pemotong paket) hitung log p(teks | audio) = −CTC loss dari W1 untuk TIAP kandidat Omni di dump inti2_B
(u_g greedy + u_s 16 sampel = 17 kandidat per unit per dump). Teks kandidat → normalize_text resmi (lib_teks, salinan score.py) → ' ' → '|' → id vocab W1
(huruf di luar vocab → [UNK]); blank = pad_token_id. Kandidat dengan target lebih panjang dari kapasitas frame → skor None (bukan angka palsu).
DOKCEK: 60_ctc_w2vbert.py (teks_label = normalize_text(ref).replace(' ', '|'); Wav2Vec2BertProcessor(audio, sampling_rate=16000) → input_features;
  model._get_feat_extract_output_lengths(mask.sum()) = panjang logit sah per unit) · torch.nn.functional.ctc_loss(log_probs (T,N,C), targets, input_lengths,
  target_lengths, blank, reduction='none', zero_infinity=False) · 136_w1_unit.py (jalur logits per unit, batch diurut panjang).
CHECKPOINT PER BATCH (aturan user 28 Sep: spot wajib checkpoint): parts_skor.jsonl (flush+fsync); resume melewati batch yang semua unitnya sudah ada;
  baris terpotong (eviksi saat tulis) dibuang dan batchnya diulang.
Keluaran per dump: skor_<nama dump>.jsonl {id, n_unit, nfr [frame per unit], skor [[17 float|None] per unit], nch [[17 int] per unit]} urut ids.
Pakai: python 137_w1_skor.py --clips <dir mp3> --ids ids_dev_all.txt --ckpt <W1 final> --dumps a.jsonl,b.jsonl --out <dir> --lib <dir lib_segmen> [--bs 8] [--limit n]"""
import argparse, json, os, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--clips', required=True); ap.add_argument('--ids', required=True); ap.add_argument('--ckpt', required=True)
ap.add_argument('--dumps', required=True, help='daftar jsonl dump Omni (u_g, u_s) dipisah koma'); ap.add_argument('--out', required=True)
ap.add_argument('--lib', required=True); ap.add_argument('--bs', type=int, default=8); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--segmen', type=float, default=28.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, a.lib); sys.path.insert(0, os.path.join(a.lib, '..', 'latih'))
from lib_segmen import segmen as potong
from lib_teks import normalize_text
import librosa, torch
import torch.nn.functional as F
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
def log(*x): print(*x, flush=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
proc = Wav2Vec2BertProcessor.from_pretrained(a.ckpt); model = Wav2Vec2BertForCTC.from_pretrained(a.ckpt).to(dev).eval()
tok = proc.tokenizer; V = tok.get_vocab(); WB, PAD, UNK = tok.word_delimiter_token, tok.pad_token, tok.unk_token
BLANK = int(model.config.pad_token_id); assert V[PAD] == BLANK, (V[PAD], BLANK)
UNK_ID = V[UNK]; NLOG = int(model.config.vocab_size)
def ke_id(teks):
    t = normalize_text(teks or '').strip().replace(' ', WB)
    return [V.get(c, UNK_ID) for c in t]
ids = [l.strip() for l in open(a.ids) if l.strip()][: a.limit or None]
# dump: nama → {id: (n_unit, [[17 kandidat] per unit])}
D = {}
for p in a.dumps.split(','):
    nm = os.path.splitext(os.path.basename(p))[0]; D[nm] = {}
    for l in open(p, encoding='utf-8'):
        d = json.loads(l); n = d['n_unit']; assert len(d['u_g']) == n and all(len(s) == n for s in d['u_s']), (nm, d['id'])
        D[nm][d['id']] = (n, [[d['u_g'][u]] + [s[u] for s in d['u_s']] for u in range(n)])
    hilang = [i for i in ids if i not in D[nm]]; assert not hilang, f'dump {nm}: {len(hilang)} id tak ada, mis. {hilang[:2]}'
NK = len(next(iter(D[next(iter(D))].values()))[1][0]); assert NK == 17, NK
log(f'dump: {list(D)} · kandidat/unit {NK}')
U = []   # (klip, unit, audio)
for i in ids:
    y, _ = librosa.load(os.path.join(a.clips, i + '.mp3'), sr=16000, mono=True); y = y.astype(np.float32)
    seg = potong(y, 16000, maks=a.segmen)
    for nm in D: assert D[nm][i][0] == len(seg), f'{nm} {i}: n_unit dump {D[nm][i][0]} ≠ segmen {len(seg)} (pemotong tak sama)'
    for ui, s in enumerate(seg): U.append((i, ui, s))
log(f'klip {len(ids)} · unit {len(U)} · device {dev} · blank {BLANK} · vocab {NLOG}')
PARTS = os.path.join(a.out, 'parts_skor.jsonl'); kunci = lambda j: f'{U[j][0]}#{U[j][1]}'; G = {}
if os.path.exists(PARTS):
    for l in open(PARTS, encoding='utf-8'):
        try: d = json.loads(l)
        except json.JSONDecodeError: continue
        G[d['kunci']] = d
    with open(PARTS + '.tmp', 'w', encoding='utf-8') as ft:
        for k in G: ft.write(json.dumps(G[k], ensure_ascii=False) + '\n')
    os.replace(PARTS + '.tmp', PARTS); log(f'RESUME parts: {len(G)} unit sudah ada dari {len(U)}')
fp = open(PARTS, 'a', encoding='utf-8')
urut = sorted(range(len(U)), key=lambda j: len(U[j][2])); t0 = time.time(); n_none = 0; n_skor = 0
with torch.no_grad():
    for b0 in range(0, len(urut), a.bs):
        blok = urut[b0:b0 + a.bs]
        if all(kunci(j) in G for j in blok): continue
        inp = proc([U[j][2] for j in blok], sampling_rate=16000, return_tensors='pt', padding=True).to(dev)
        lg = model(**inp).logits.float(); am = inp.get('attention_mask'); assert am is not None, 'attention_mask tak ada (padding batch tak sah)'
        lp_all = F.log_softmax(lg, dim=-1)
        for k, j in enumerate(blok):
            n = int(model._get_feat_extract_output_lengths(int(am[k].sum()))); n = max(1, min(n, lp_all.shape[1]))
            lp = lp_all[k, :n]   # (T, C)
            rec = {'kunci': kunci(j), 'nfr': n, 'skor': {}, 'nch': {}}
            for nm in D:
                kand = D[nm][U[j][0]][1][U[j][1]]; assert len(kand) == NK
                tg = [ke_id(t) for t in kand]; uniq = {}
                for t in tg: uniq.setdefault(tuple(t), None)
                keys = list(uniq); tl = torch.tensor([len(t) for t in keys], dtype=torch.long)
                flat = torch.tensor([c for t in keys for c in t], dtype=torch.long)
                il = torch.full((len(keys),), n, dtype=torch.long)
                lpN = lp.unsqueeze(1).expand(n, len(keys), lp.shape[-1])   # (T, N, C)
                loss = F.ctc_loss(lpN, flat.to(dev), il.to(dev), tl.to(dev), blank=BLANK, reduction='none', zero_infinity=False).cpu()
                for kk, t in enumerate(keys):
                    v = float(loss[kk]); uniq[t] = None if not np.isfinite(v) else -v
                sk = [uniq[tuple(t)] for t in tg]; n_none += sum(s is None for s in sk); n_skor += len(sk)
                rec['skor'][nm] = sk; rec['nch'][nm] = [len(t) for t in tg]
            G[rec['kunci']] = rec; fp.write(json.dumps(rec, ensure_ascii=False) + '\n')
        fp.flush(); os.fsync(fp.fileno())
        if (b0 // a.bs) % 10 == 0: log(f'DENYUT {min(b0 + a.bs, len(U))}/{len(U)} unit ({time.time()-t0:.0f}s) none={n_none}/{n_skor}')
fp.close(); log(f'skor selesai {len(U)} unit {time.time()-t0:.0f}s · skor tak-hingga (target > frame) {n_none}/{n_skor}')
for nm in D:
    with open(os.path.join(a.out, f'skor_{nm}.jsonl'), 'w', encoding='utf-8') as fo:
        for i in ids:
            n = D[nm][i][0]; R = [G[f'{i}#{u}'] for u in range(n)]
            fo.write(json.dumps({'id': i, 'n_unit': n, 'nfr': [r['nfr'] for r in R], 'skor': [r['skor'][nm] for r in R], 'nch': [r['nch'][nm] for r in R]}, ensure_ascii=False) + '\n')
    log(f'SELESAI dump={nm} klip={len(ids)} unit={len(U)} kandidat={NK}')
