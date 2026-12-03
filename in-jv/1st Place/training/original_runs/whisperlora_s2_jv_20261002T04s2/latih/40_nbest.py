"""40_nbest.py — panen N-best per klip dari model Qwen3-ASR (transformers backend, meniru qwen_asr._infer_asr_transformers): beam search (num_beams=B, kembalikan B)
+ sampling (T=0,7, top_p 0,95, S kandidat). Prompt dipaksa 'language {LANG}<asr_text>' (sama dgn inferensi). Keluaran jsonl per klip {id, cands:[{text, score, kind}]} —
resumable, DENYUT tiap 16 klip. Untuk MBR (41_mbr), pasangan GER, dan pasangan DPO. Tanpa fallback."""
import argparse, json, os, sys, time
import numpy as np, soundfile as sf, torch
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--manifest', required=True, help='jsonl dgn id, audio (wav 16k)'); ap.add_argument('--out', required=True)
ap.add_argument('--lang', default='Indonesian'); ap.add_argument('--beams', type=int, default=4); ap.add_argument('--samples', type=int, default=4); ap.add_argument('--temp', type=float, default=0.7)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--max_new', type=int, default=448); ap.add_argument('--batch', type=int, default=4)
ap.add_argument('--lp', type=float, default=1.0, help='length_penalty beam search (7 Sep: sapuan 1,0–1,3; hanya berarti utk beams>1)')
ap.add_argument('--segmen', type=float, default=0.0, help='>0: klip > segmen+2 dtk dipotong jadi segmen ≤segmen dtk pada jeda sunyi (lib_segmen), dekode per segmen, top-1 digabung (8 Sep H4)')
a = ap.parse_args(); os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib_segmen import segmen as potong
from qwen_asr import Qwen3ASRModel
rows = [json.loads(l) for l in open(a.manifest, encoding='utf-8')]
if a.limit: rows = rows[:a.limit]
done = set()
if os.path.exists(a.out): done = {json.loads(l)['id'] for l in open(a.out, encoding='utf-8')}
todo = [r for r in rows if r['id'] not in done]; print(f'sudah {len(done)}, sisa {len(todo)}', flush=True)
w = Qwen3ASRModel.from_pretrained(a.ckpt, dtype=torch.bfloat16, device_map='cuda', attn_implementation='flash_attention_2'); model, proc = w.model, w.processor   # 27 Sep: ATURAN USER 19 Sep (sdpa haram) — pola eval_dev.py
msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + (f"language {a.lang}<asr_text>" if a.lang and a.lang != 'None' else '')
def dekode(seqs, plen):
    return [t.replace('\n', ' ').strip() for t in proc.batch_decode(seqs[:, plen:], skip_special_tokens=True, clean_up_tokenization_spaces=False)]
t0 = time.time(); fo = open(a.out, 'a', encoding='utf-8')
def generate_batch(wavs):
    """dekode satu batch potongan audio → list kandidat per potongan (beam + sampling)."""
    inputs = proc(text=[prompt] * len(wavs), audio=wavs, return_tensors='pt', padding=True).to(model.device).to(model.dtype); plen = inputs['input_ids'].shape[1]
    cands = [[] for _ in wavs]
    with torch.no_grad():
        g = model.generate(**inputs, max_new_tokens=a.max_new, num_beams=a.beams, num_return_sequences=a.beams, do_sample=False, output_scores=True, length_penalty=a.lp)   # return_dict_in_generate sudah dipasang qwen_asr.generate (duplikat → TypeError, 04:19)
        txt = dekode(g.sequences, plen); sc = g.sequences_scores.tolist() if getattr(g, 'sequences_scores', None) is not None else [0.0] * len(txt)
        for j, (t, s) in enumerate(zip(txt, sc)): cands[j // a.beams].append({'text': t, 'score': round(float(s), 4), 'kind': f'beam{j % a.beams}'})
        if a.samples > 0:
            g2 = model.generate(**inputs, max_new_tokens=a.max_new, do_sample=True, temperature=a.temp, top_p=0.95, num_return_sequences=a.samples)
            for j, t in enumerate(dekode(g2.sequences, plen)): cands[j // a.samples].append({'text': t, 'score': None, 'kind': f'samp{j % a.samples}'})
    return cands
for i in range(0, len(todo), a.batch):
    b = todo[i:i + a.batch]; units = []   # (idx klip, potongan audio) — tanpa --segmen: satu potongan per klip (perilaku lama persis)
    for k, r in enumerate(b):
        y, sr = sf.read(r['audio'], dtype='float32'); assert sr == 16000
        y = y.mean(axis=1) if y.ndim > 1 else y
        for s in (potong(y, sr, maks=a.segmen) if a.segmen > 0 else [y]): units.append((k, s))
    hasil = []
    for u in range(0, len(units), a.batch): hasil.extend(generate_batch([s for _, s in units[u:u + a.batch]]))
    cands = [[] for _ in b]; nseg = [0] * len(b)
    for (k, _), c in zip(units, hasil):
        nseg[k] += 1
        if not cands[k]: cands[k] = c   # klip tak terpotong: kandidat apa adanya
        else:   # klip terpotong: gabung top-1 tiap segmen; skor dijumlahkan; kandidat lain dibuang
            cands[k] = [{'text': (cands[k][0]['text'] + ' ' + c[0]['text']).strip(), 'score': round(float(cands[k][0]['score'] or 0) + float(c[0]['score'] or 0), 4), 'kind': 'segmen'}]
    for r, c in zip(b, cands):
        uniq = []; seen = set()
        for x in c:
            if x['text'] not in seen: seen.add(x['text']); uniq.append(x)
        fo.write(json.dumps({'id': r['id'], 'ref': r.get('ref'), 'cands': uniq}, ensure_ascii=False) + '\n')
    fo.flush()
    if (i // a.batch) % 4 == 3 or i + a.batch >= len(todo): print(f'DENYUT nbest {min(i + a.batch, len(todo))}/{len(todo)} {time.time()-t0:.0f} dtk', flush=True)
print('SELESAI nbest', a.out, flush=True)
