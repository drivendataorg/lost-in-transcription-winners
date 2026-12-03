#!/usr/bin/env python3
"""probe_omni7b.py — ukur omniASR_LLM_7B_v2 (bobot port HF, jalur teruji track Nahuatl) ZERO-SHOT di dev 372 LiT jv-id,
jalur dekode yang SAMA dengan zip kita (segmentasi ≤28 dtk, penjaga loop, K3, K4), dua lang-id: jav_Latn dan ind_Latn.

HIPOTESIS (ditulis sebelum terbang, 15 Sep 00:20 WIB): keluarga omniASR adalah spesialis Jawa (MMS FLEURS jav 32,8 vs Whisper-large 67,9);
3B zero-shot kita = 0,2699 dev (julukan 'pembanding kolam lemah'). 7B diprediksi 0,22–0,25 → bila ≤0,25 keluarga ini layak di-FT
decoder-nya utk jv-id; bila >0,30 ditutup. Pembanding Qwen3-Omni: zero-shot 0,2182 (13 Sep, marker UJI_OMNI30_DONE-20260910T1050om) ·
LoRA run-2 mentah 0,2312 / dgn penjaga 0,1739.

CATATAN: lang-id diambil dari paket resmi 0.2.0 (`omnilingual_asr/models/wav2vec2_llama/languges_lookup_table.parquet`, index+1);
peta ini diverifikasi: azz_Latn=104, nhw_Latn=1073, nhi_Latn=1069 — ketiganya cocok PERSIS dengan info.json model (omni_ref).
Maka jav_Latn=623, ind_Latn=601. Tanpa fallback: lang tak dikenal → gagal nyaring (bukan diam-diam 0).

Pakai: probe_omni7b.py --model $LIT_DATA/omni7b --sp $LIT_DATA/omni7b/omniASR_tokenizer_written_v2.model --dev $LIT_DATA/manifest/dev_all.jsonl
       --out $LIT_DATA/out_probe7b [--langs jav,ind] [--limit N] [--segmen 28] [--maxnew 448]
Resume per klip (hyp.jsonl). Keluaran: hyp.jsonl + eval_omni7b.json
"""
import argparse, json, os, sys, time

import numpy as np
import torch
import soundfile as sf
import sentencepiece as spm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                      # omni_hf, lib_segmen (salinan teruji)
sys.path.insert(0, os.path.dirname(HERE))    # uji_omni30 (k3/k4/lev/normalize_text = salinan resmi)
from omni_hf import muat                     # noqa: E402
from lib_segmen import segmen as potong      # noqa: E402
from uji_omni30 import k3, k4, lev, normalize_text  # noqa: E402

LANG = {'jav': 623, 'ind': 601}   # lihat docstring: parquet index+1, diverifikasi thd info.json model
RUN = 6                           # penjaga loop: ringkas bila kata sama muncul ≥6 kali berturut-turut (sama dgn main.py v10)


def log(*x):
    print(f"[{time.strftime('%H:%M:%S')}]", *x, flush=True)


def maxrun(ws):
    b = c = 1
    for x, y in zip(ws, ws[1:]):
        c = c + 1 if x == y else 1
        b = max(b, c)
    return b


def ringkas(ws):
    out = []
    for x in ws:
        if len(out) >= RUN - 1 and all(o == x for o in out[-(RUN - 1):]):
            continue
        out.append(x)
    return out


def jaga(c, dur):
    ws = c.split()
    if maxrun([x.lower() for x in ws]) < RUN and len(ws) <= 4.0 * dur + 8:
        return c, 0
    return " ".join(ringkas(ws)), -1


@torch.inference_mode()
def greedy_dari_fitur(m, a, lang_idx, max_new):
    """Greedy dari fitur audio yang SUDAH dihitung (a) — logika disalin dari omni_hf.transcribe_ids (teruji fidelitas 6/6 di track nah)."""
    c = m.cfg
    pre = torch.cat([a,
                     m.text_embed(torch.tensor([[c['lid_marker']]], device=a.device)),
                     m.lang_embed(torch.tensor([[lang_idx]], device=a.device)),
                     m.text_embed(torch.tensor([[c['bos']]], device=a.device))], dim=1)
    out = m.decoder(inputs_embeds=pre, use_cache=True)
    past = out.past_key_values
    logits = m.final_proj(out.last_hidden_state[:, -1])
    toks = []
    for _ in range(max_new):
        t = int(logits.argmax(-1))
        if t == c['eos']:
            break
        toks.append(t)
        out = m.decoder(inputs_embeds=m.text_embed(torch.tensor([[t]], device=a.device)), past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = m.final_proj(out.last_hidden_state[:, -1])
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--sp', default=None)
    ap.add_argument('--dev', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--langs', default='jav,ind')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--segmen', type=float, default=28.0)
    ap.add_argument('--maxnew', type=int, default=448)
    a = ap.parse_args()
    langs = [x for x in a.langs.split(',') if x]
    for L in langs:
        assert L in LANG, f'lang {L} tak ada di peta terverifikasi {list(LANG)}'
    os.makedirs(a.out, exist_ok=True)
    sp = spm.SentencePieceProcessor(model_file=a.sp or os.path.join(a.model, 'omniASR_tokenizer_written_v2.model'))
    log('tokenizer', sp.get_piece_size())

    rows = [json.loads(l) for l in open(a.dev, encoding='utf-8') if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    hypf = os.path.join(a.out, 'hyp.jsonl')
    sudah = {}
    if os.path.exists(hypf):
        for l in open(hypf, encoding='utf-8'):
            d = json.loads(l)
            sudah[d['id']] = d
    todo = [r for r in rows if r['id'] not in sudah]
    log(f'klip {len(rows)} (sudah {len(sudah)}, sisa {len(todo)}) lang={langs} segmen≤{a.segmen} maxnew={a.maxnew}')

    m = muat(a.model, device='cuda', dtype=torch.bfloat16)
    log('model siap', os.path.basename(a.model))
    f = open(hypf, 'a', encoding='utf-8')
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        y, sr = sf.read(r['audio'], dtype='float32')
        assert sr == 16000, (r['audio'], sr)
        if y.ndim > 1:
            y = y.mean(axis=1)
        segs = potong(y, sr, maks=a.segmen) if a.segmen > 0 else [y]
        d = {'id': r['id'], 'n_seg': len(segs), 'dur': round(len(y) / sr, 2)}
        for L in langs:
            teks = []
            for s in segs:
                w = torch.from_numpy(np.ascontiguousarray(s, dtype=np.float32)).to('cuda')
                feat = m.embed_audio(w)                      # sekali per segmen: encoder mahal, dekode murah
                toks = greedy_dari_fitur(m, feat, LANG[L], a.maxnew)
                teks.append(sp.decode(toks) if toks else '')
            d[L] = ' '.join(t for t in teks if t).strip()
        f.write(json.dumps(d, ensure_ascii=False) + '\n')
        f.flush()
        if i % 25 == 0 or i == len(todo):
            laju = (time.time() - t0) / i
            log(f'DENYUT {i}/{len(todo)} {laju:.2f} dtk/klip sisa≈{laju * (len(todo) - i) / 60:.1f} mnt')

    semua = list(sudah.values()) + [json.loads(l) for l in open(hypf, encoding='utf-8') if l.strip()]
    hyp = {}
    for d in semua:
        hyp[d['id']] = d
    hasil = {'n': 0, 'varian': {}, 'per_tag': {}, 'langs': langs, 'model': a.model, 'segmen': a.segmen, 'maxnew': a.maxnew}
    for L in langs:
        for v in ('polos', 'k3k4', 'jaga_k3k4'):
            hasil['varian'][f'{L}_{v}'] = {'E': 0}
    N = 0
    per = {}
    njaga = 0
    for r in rows:
        d = hyp.get(r['id'])
        if not d:
            continue
        ref = normalize_text(r.get('ref') or r['text'].split('<asr_text>')[-1]).split()
        N += len(ref)
        tag = r.get('tag') or '?'
        per.setdefault(tag, [0, 0])
        per[tag][1] += len(ref)
        hasil['n'] += 1
        for L in langs:
            h = d.get(L, '')
            e = {}
            e['polos'] = lev(normalize_text(h).split(), ref)
            e['k3k4'] = lev(normalize_text(k4(k3(h))).split(), ref)
            hj, k = jaga(h, d['dur'])
            e['jaga_k3k4'] = lev(normalize_text(k4(k3(hj))).split(), ref)
            if k < 0:
                njaga += 1
            for v in e:
                hasil['varian'][f'{L}_{v}']['E'] += e[v]
            if L == langs[0]:
                per[tag][0] += e['jaga_k3k4']
    for kk, v in hasil['varian'].items():
        v['wer'] = round(v['E'] / max(N, 1), 4)
    hasil['N_kata'] = N
    hasil['klip_diringkas_jaga'] = njaga
    hasil['per_tag'] = {t: round(e / max(n, 1), 4) for t, (e, n) in sorted(per.items())}
    log('HASIL', json.dumps({k: v['wer'] for k, v in hasil['varian'].items()}), 'N=', N, 'per_tag=', hasil['per_tag'])
    json.dump(hasil, open(os.path.join(a.out, 'eval_omni7b.json'), 'w'), indent=1)
    print('SELESAI', json.dumps(hasil['varian']), flush=True)


if __name__ == '__main__':
    main()
