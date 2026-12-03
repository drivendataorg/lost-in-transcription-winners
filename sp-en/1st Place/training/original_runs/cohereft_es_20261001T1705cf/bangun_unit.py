#!/usr/bin/env python3
"""OMNI DI AUDIO PANJANG (25 Sep) — bangun ulang 3 lengan audio panjang (k4 ±54 dtk · k8 ±108 dtk · k18 ±230 dtk) dari manifest B2
(klip dev penutur sama disambung dgn jeda 0,3 dtk — PERSIS jobs/panjang8_es/bangun_p8.py), lalu potong tiap klip panjang menjadi unit
Omni utk tiap varian panjang potongan L ∈ POTONG (pemotong = salinan qwen_asr 0.0.6 split_audio_into_chunks = pemotong paket) + unit UTUH.
Gerbang: tiap klip dev di manifest ada di --wav; durasi bangunan = durasi manifest ± 0,05 dtk (bukti audio sama dgn yang didekode anggota lain).
Keluaran: <out>/unit/<lengan>/<L>/<id>_<j>.wav · <out>/peta.json {lengan: {L|'utuh': {id: [unit...]}}} · spec_potong.json · spec_utuh.json.
Rujukan manifest TIDAK dibaca/ditulis di sini (hanya id, dur, klip). Pakai: bangun_unit.py --wav DIR --man DIR --out DIR --model DIR"""
import argparse, json, os
import numpy as np, soundfile as sf
ap = argparse.ArgumentParser()
for k in ('wav', 'man', 'out', 'model'): ap.add_argument(f'--{k}', required=True)
ap.add_argument('--potong', default='12,20,28,40'); ap.add_argument('--smoke', type=int, default=0); a = ap.parse_args()
LENGAN = ('k4', 'k8', 'k18'); POTONG = [int(x) for x in a.potong.split(',')]; SR = 16000


def split_audio_into_chunks(wav, sr, max_chunk_sec, search_expand_sec=5.0, min_window_ms=100.0):
    """salinan qwen_asr/inference/utils.py (qwen-asr 0.0.6) — potong di titik energi terendah, tanpa tumpang/celah; potongan <0,5 dtk dipad."""
    wav = np.asarray(wav, dtype=np.float32); total_len = int(wav.shape[0])
    if total_len / float(sr) <= max_chunk_sec: return [wav]
    max_len = int(max_chunk_sec * sr); expand = int(search_expand_sec * sr); win = max(4, int((min_window_ms / 1000.0) * sr))
    chunks = []; start = 0
    while (total_len - start) > max_len:
        cut = start + max_len; left = max(start, cut - expand); right = min(total_len, cut + expand)
        if right - left <= win:
            boundary = cut
        else:
            seg_abs = np.abs(wav[left:right]); ws = np.convolve(seg_abs, np.ones(win, dtype=np.float32), mode='valid')
            mp = int(np.argmin(ws)); boundary = left + mp + int(np.argmin(seg_abs[mp:mp + win]))
        boundary = int(min(max(boundary, start + 1), total_len)); chunks.append(wav[start:boundary]); start = boundary
    chunks.append(wav[start:total_len])
    mn = int(0.5 * sr)
    return [np.pad(c, (0, mn - len(c))).astype(np.float32) if len(c) < mn else c for c in chunks]


peta = {}; potong_units, utuh_units = [], []
for ln in LENGAN:
    man = [json.loads(l) for l in open(os.path.join(a.man, f'man_{ln}.jsonl'), encoding='utf-8') if l.strip()]
    if a.smoke: man = man[:1]
    peta[ln] = {str(L): {} for L in POTONG}; peta[ln]['utuh'] = {}
    dw = os.path.join(a.out, 'wav', ln); os.makedirs(dw, exist_ok=True); maks = 0.0
    for m in man:
        dst = os.path.join(dw, m['id'] + '.wav')
        if not os.path.exists(dst):
            parts = []
            for n in m['klip']:
                p = os.path.join(a.wav, n); assert os.path.exists(p), f'klip dev tak ada di --wav: {n}'
                y, sr = sf.read(p, dtype='float32'); assert sr == SR, (n, sr)
                parts += [y.mean(axis=1) if y.ndim > 1 else y, np.zeros(int(0.3 * SR), np.float32)]
            sf.write(dst, np.concatenate(parts[:-1]), SR)
        y, _ = sf.read(dst, dtype='float32'); d = len(y) / SR; maks = max(maks, abs(d - m['dur']))
        assert abs(d - m['dur']) <= 0.05, f'durasi {m["id"]} {d:.2f} ≠ manifest {m["dur"]}'
        peta[ln]['utuh'][m['id']] = [dst]; utuh_units.append(dst)
        for L in POTONG:
            du = os.path.join(a.out, 'unit', ln, str(L)); os.makedirs(du, exist_ok=True); us = []
            for j, c in enumerate(split_audio_into_chunks(y, SR, L)):
                q = os.path.join(du, f'{m["id"]}_{j:02d}.wav')
                if not os.path.exists(q) or sf.info(q).frames != len(c): sf.write(q, c, SR)
                us.append(q)
            peta[ln][str(L)][m['id']] = us; potong_units += us
    print(f'{ln}: klip {len(man)} · selisih durasi maks {maks:.3f} dtk · unit ' +
          ' · '.join(f'L{L} {sum(len(v) for v in peta[ln][str(L)].values())}' for L in POTONG), flush=True)
json.dump(peta, open(os.path.join(a.out, 'peta.json'), 'w'))
base = {'model': a.model, 'maxseq': 16, 'gpu_util': 0.85, 'chunk': 64}
json.dump(dict(base, keluar=os.path.join(a.out, 'omni_potong.json'), units=potong_units, maxlen=8192, maxnew=448), open(os.path.join(a.out, 'spec_potong.json'), 'w'))
# utuh: klip s/d ±364 dtk → token audio ±4,6 rb + keluaran s/d 2.048 ⇒ max_model_len 12.288
json.dump(dict(base, keluar=os.path.join(a.out, 'omni_utuh.json'), units=utuh_units, maxlen=12288, maxnew=2048, maxseq=8), open(os.path.join(a.out, 'spec_utuh.json'), 'w'))
print(f'n unit potong={len(potong_units)} utuh={len(utuh_units)}', flush=True)
