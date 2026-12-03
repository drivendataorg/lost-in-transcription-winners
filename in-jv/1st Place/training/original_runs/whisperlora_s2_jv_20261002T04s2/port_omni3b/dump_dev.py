#!/usr/bin/env python3
"""dump_dev.py — dekode dev 372 dgn OmniHF (port omniASR-3B, transformers murni = dekoder yang akan DIKEMAS), greedy per klip, bahasa jav_Latn.
Keluaran: <out>/hyp_port_<lang>.jsonl {id, text, sec} + <out>/laju.json {sec_per_klip, sec_muat, n}. DENYUT tiap 50 klip. Gagal-nyaring bila klip hilang.
Pakai: dump_dev.py --port DIR --spm TOKENIZER.model --dev dev_all_nbest.jsonl --out DIR [--lang jav_Latn] [--limit N] [--int8]"""
import argparse, json, os, sys, time
import numpy as np, torch, soundfile as sf, sentencepiece as spm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omni_hf import muat, muat_int8
ap = argparse.ArgumentParser(); ap.add_argument('--port', required=True); ap.add_argument('--spm', required=True); ap.add_argument('--dev', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--lang', default='jav_Latn'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--int8', action='store_true')
ap.add_argument('--max_new', type=int, default=0, help='0 (27 Sep, resep nah) = adaptif per batch: min(1024, 60 + 24×detik unit terpanjang); angka >0 = tetap (perilaku lama, 512 memotong: laju rujukan ≤21,6 tok/dtk × 28 dtk > 512)')
ap.add_argument('--segmen', type=float, default=0.0, help='>0: klip dipotong ≤segmen dtk (lib_segmen = jalur paket main_v14 tahap_omniasr), teks unit digabung per klip')
ap.add_argument('--device', default='cuda')
ap.add_argument('--batch', type=int, default=0, help='>0: transcribe_batch per kelompok unit (diurut panjang) = jalur cepat paket; 0 = per unit (transcribe_ids)')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
def log(*x): print(f'[{time.strftime("%H:%M:%S")}]', *x, flush=True)
rows = [json.loads(l) for l in open(a.dev, encoding='utf-8') if l.strip()]
if a.limit: rows = rows[:a.limit]
t0 = time.time(); m = (muat_int8 if a.int8 else muat)(a.port, device=a.device, dtype=torch.bfloat16 if a.device == 'cuda' else torch.float32); t_muat = time.time() - t0
sp = spm.SentencePieceProcessor(model_file=a.spm); assert sp.get_piece_size() == m.cfg['vocab'], (sp.get_piece_size(), m.cfg['vocab'])
lid = m.cfg['lang_ids'][a.lang]; log(f'model dimuat {t_muat:.0f}s · lang {a.lang} idx {lid} · int8={a.int8}')
if a.segmen > 0:   # 17 Sep 23:20: dump klip UTUH ≠ paket (unit ≤28 dtk; 120/372 klip dev >28 dtk) → kelas rancu 89; jalur paket ditiru persis
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kemas')); from lib_segmen import segmen as potong
suf = (f'_seg{a.segmen:g}' if a.segmen > 0 else '') + (f'_b{a.batch}' if a.batch > 0 else '')
out = open(os.path.join(a.out, f'hyp_port_{a.lang}{suf}.jsonl'), 'w', encoding='utf-8'); t1 = time.time(); kosong = 0; n_max = 0
if a.batch > 0:   # 17 Sep 23:40: bs1 3B ±2,9 dtk/klip → 2.118 klip ±100 mnt (tak muat); batch diurut panjang, hasil dirakit per klip
    U = []
    for k, r in enumerate(rows):
        wav, sr = sf.read(r['audio'], dtype='float32'); assert sr == 16000, r['audio']
        if wav.ndim > 1: wav = wav.mean(axis=1)
        for ui, y in enumerate(potong(wav, 16000, maks=a.segmen) if a.segmen > 0 else [wav]): U.append((k, ui, np.ascontiguousarray(y)))
    urut = sorted(range(len(U)), key=lambda j: len(U[j][2])); H = {}
    for b0 in range(0, len(urut), a.batch):
        blok = urut[b0:b0 + a.batch]
        mx = a.max_new or min(1024, int(60 + 24 * max(len(U[j][2]) for j in blok) / 16000))
        TT = m.transcribe_batch([torch.from_numpy(U[j][2]) for j in blok], lid, max_new=mx)
        for j, toks in zip(blok, TT): H[(U[j][0], U[j][1])] = toks; n_max += len(toks) >= mx
        log(f'DENYUT port batch {min(b0 + a.batch, len(urut))}/{len(urut)} unit {time.time()-t1:.0f} dtk')
    for k, r in enumerate(rows):
        nu = sum(1 for (kk, _) in H if kk == k); tt = [sp.decode(H[(k, ui)]).strip() for ui in range(nu)]
        txt = ' '.join(t_ for t_ in tt if t_); kosong += not txt
        out.write(json.dumps({'id': r['id'], 'text': txt, 'ntok': sum(len(H[(k, ui)]) for ui in range(nu)), 'n_unit': nu, 'u': tt}, ensure_ascii=False) + '\n')   # 19 Sep: u = teks PER UNIT (wasit-lipat)
    rows_iter = []
else: rows_iter = rows
for k, r in enumerate(rows_iter):
    wav, sr = sf.read(r['audio'], dtype='float32'); assert sr == 16000, r['audio']
    if wav.ndim > 1: wav = wav.mean(axis=1)
    tk = time.time(); units = potong(wav, 16000, maks=a.segmen) if a.segmen > 0 else [wav]; teks = []; ntok = 0
    for y in units:
        toks = m.transcribe_ids(torch.from_numpy(np.ascontiguousarray(y)).to(a.device), lid, max_new=a.max_new); n_max += len(toks) >= a.max_new; ntok += len(toks)
        t_ = sp.decode(toks).strip()
        if t_: teks.append(t_)
    txt = ' '.join(teks); kosong += not txt
    out.write(json.dumps({'id': r['id'], 'text': txt, 'sec': round(time.time() - tk, 3), 'ntok': ntok, 'n_unit': len(units)}, ensure_ascii=False) + '\n')
    if (k + 1) % 50 == 0 or k + 1 == len(rows): log(f'DENYUT port {k+1}/{len(rows)} {time.time()-t1:.0f} dtk')
out.close(); dt = time.time() - t1
laju = {'n': len(rows), 'kosong': kosong, 'capai_max_new': n_max, 'sec_muat': round(t_muat, 1), 'sec_per_klip': round(dt / len(rows), 3), 'lang': a.lang, 'int8': a.int8,
        'segmen': a.segmen, 'batch': a.batch, 'vram_gib': round(torch.cuda.max_memory_allocated() / 2**30, 1) if a.device == 'cuda' else None}
json.dump(laju, open(os.path.join(a.out, f'laju{suf}.json'), 'w'), indent=1); print('HASIL-PORT', json.dumps(laju), flush=True)
