"""eval_dev.py — evaluasi checkpoint Qwen3-ASR pada fold dev: transcribe (language=Indonesian dan None), WER resmi (normalize_text verbatim), kesalahan per bahasa kata
(tag_dev.tsv), per penutur, CI bootstrap 95 % (1.000 resampel per ujaran). Resumable: hyp ditulis per klip ke <out>/hyp_<lang>.tsv (EVAL-DENYUT tiap 25). Tanpa fallback."""
import argparse, json, os, sys, time, random, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_teks import normalize_text, toks, low, align
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--dev_file', required=True); ap.add_argument('--tag_dev', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--langs', default='Indonesian,None'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--batch', type=int, default=16); ap.add_argument('--context', default='', help='prompt sistem (context biasing), sama untuk semua klip')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
rows = [json.loads(l) for l in open(a.dev_file, encoding='utf-8')]
if a.limit: rows = rows[:a.limit]
tag = {}
if not os.path.isfile(a.tag_dev): print(f'tag file {a.tag_dev} not found: per-language breakdown skipped (WER unaffected)', flush=True)
for l in (open(a.tag_dev, encoding='utf-8') if os.path.isfile(a.tag_dev) else []):
    k, rest = l.rstrip('\n').split('\t', 1); tag[k[:-4]] = [w.rsplit('/', 1)[1] for w in rest.split()]
langs = [None if x == 'None' else x for x in a.langs.split(',')]
model = None
def load():
    global model
    if model is None:
        import torch; from qwen_asr import Qwen3ASRModel
        model = Qwen3ASRModel.from_pretrained(a.ckpt, max_inference_batch_size=a.batch, dtype=torch.bfloat16, device_map='cuda', attn_implementation='flash_attention_2')   # 19 Sep ATURAN USER: sdpa haram; print('model dimuat', a.ckpt, flush=True)
    return model
hasil = {}
for lang in langs:
    key = lang or 'none'; hp = os.path.join(a.out, f'hyp_{key}.tsv'); hyp = {}
    if os.path.exists(hp):
        for l in open(hp, encoding='utf-8'):
            if '\t' in l: k, v = l.rstrip('\n').split('\t', 1); hyp[k] = v
    todo = [r for r in rows if r['id'] not in hyp]; print(f'[{key}] sudah {len(hyp)}, sisa {len(todo)}', flush=True); t0 = time.time()
    with open(hp, 'a', encoding='utf-8') as f:
        for i in range(0, len(todo), a.batch):
            b = todo[i:i + a.batch]; res = load().transcribe(audio=[r['audio'] for r in b], language=lang, context=[a.context] * len(b))
            for r, o in zip(b, res): hyp[r['id']] = re.sub(r'\s+', ' ', re.sub(r'\[(?:jv|id)\]', ' ', o.text.replace('\n', ' '))).strip(); f.write(f"{r['id']}\t{hyp[r['id']]}\n")   # 15 Sep: buang penanda LID inline (tuas #4); tanpa tag = identik
            f.flush(); 
            if (i // a.batch) % 2 == 1 or i + a.batch >= len(todo): print(f"EVAL-DENYUT [{key}] {min(i + a.batch, len(todo))}/{len(todo)} {time.time()-t0:.0f} dtk", flush=True)
    # skor
    N = 0; E = 0; per_utt = []; per_lang = {}; per_spk = {}
    for r in rows:
        R = toks(r['ref']); H = toks(hyp[r['id']]); ops = align(H, R); e = sum(o[0] != '=' for o in ops); N += len(R); E += e; per_utt.append((e, len(R)))
        sp = per_spk.setdefault(str(r.get('speaker')), [0, 0]); sp[0] += e; sp[1] += len(R)
        tg = tag.get(r['id']); 
        if tg is not None:
            tl = []; j = 0
            for w in R:
                if not any(ch.isalnum() for ch in w): tl.append('tanda')
                else: tl.append(tg[j] if j < len(tg) else 'unk'); j += 1
            j = 0
            for o in ops:
                if o[0] == 'I': continue
                t = tl[j]; c = per_lang.setdefault(t, [0, 0]); c[1] += 1; c[0] += (o[0] != '='); j += 1
    rng = random.Random(0); ws = []
    for _ in range(1000):
        s = [per_utt[rng.randrange(len(per_utt))] for _ in per_utt]; ws.append(sum(e for e, _ in s) / max(1, sum(n for _, n in s)))
    ws.sort(); wer = E / N
    hasil[key] = {'wer': round(wer, 4), 'N': N, 'E': E, 'ci95': [round(ws[25], 4), round(ws[974], 4)], 'per_bahasa': {k: {'rate': round(v[0] / v[1], 4), 'N': v[1]} for k, v in per_lang.items()},
                  'per_penutur': {k: round(v[0] / v[1], 4) for k, v in per_spk.items()}, 'n_ujaran': len(rows)}
    print(f"HASIL [{key}] WER {wer:.4f} CI [{ws[25]:.4f},{ws[974]:.4f}] per_bahasa {hasil[key]['per_bahasa']}", flush=True)
json.dump({'ckpt': a.ckpt, 'dev_file': a.dev_file, 'context': a.context, 'hasil': hasil}, open(os.path.join(a.out, 'eval.json'), 'w'), ensure_ascii=False, indent=1)
print('EVAL SELESAI', json.dumps({k: v['wer'] for k, v in hasil.items()}), flush=True)
