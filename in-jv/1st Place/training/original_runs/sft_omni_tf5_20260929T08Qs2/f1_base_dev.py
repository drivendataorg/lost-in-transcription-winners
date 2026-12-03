"""FASE 1.0 (GPU) — untuk tiap klip dev: (A) hypothesis Qwen3-ASR-1.7B BASE zero-shot, language=None dan language='Indonesian';
(B) penjajaran paksa kata ground truth (MMS_FA) + embedding WavLM per kata → emb/<id>.npz.
Resumable: skip-done per klip (baris tsv yang sudah ada / npz yang sudah ada). DENYUT tiap 16 klip. Gagal = exception (tanpa fallback).
Ground truth dinormalisasi persis seperti penilai resmi (normalize_text disalin verbatim dari score.py runtime resmi)."""
import argparse, csv, os, re, sys, time, json
import numpy as np, torch, librosa, soundfile as sf

def normalize_text(text):  # DOKCEK: salinan verbatim score.py resmi (devset/score_official.py)
    BRACKETED = re.compile(r"\[[^\]]+\]"); UNINTELLIGIBLE_PAREN = re.compile(r"\(\?+\)"); WORD_PAREN = re.compile(r"\(([^()]*)\)")
    PUNCTUATION_OTHER = re.compile('[¿¡";:]+'); COMMA = re.compile(",+")
    SENTENCE_INITIAL = re.compile(r"(^\s*|[.!?—]\s*)([^\W\d_])([^\W\d_]?)"); SENTENCE_END = re.compile("[!?]+"); MULTISPACE = re.compile("  +")
    def _low(m):
        d, f, s = m.group(1), m.group(2), m.group(3)
        if f.isupper() and not (s and s.isupper()): f = f.lower()
        return d + f + s
    text = text.replace("~", ""); text = re.sub(BRACKETED, " ", text); text = re.sub(UNINTELLIGIBLE_PAREN, " ", text); text = re.sub(WORD_PAREN, r"\1", text)
    text = text.replace("#x27;", "'"); text = re.sub(PUNCTUATION_OTHER, " ", text); text = re.sub(SENTENCE_INITIAL, _low, text)
    text = text.replace("—", ", "); text = re.sub(COMMA, " ", text); text = re.sub(SENTENCE_END, " ", text)
    text = text.replace("...", "!ELLIPSIS!").replace(".", " ").replace("!ELLIPSIS!", "...")
    while " ... " in text: text = text.replace(" ... ", " ")
    return re.sub(MULTISPACE, " ", text)

T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
ap = argparse.ArgumentParser(); ap.add_argument('--dev', required=True); ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--cpu-dryrun', action='store_true', help='uji lokal: lewati Qwen, jalankan align+WavLM di CPU')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(os.path.join(a.out, 'emb'), exist_ok=True)
rows = list(csv.DictReader(open(os.path.join(a.dev, 'metadata.tsv'), encoding='utf-8'), delimiter='\t'))
if a.limit: rows = rows[:a.limit]
names = [r['audio_filename'] for r in rows]; ref = {r['audio_filename']: r['transcript'] for r in rows}
log(f'klip: {len(names)} | cuda={torch.cuda.is_available()} | dryrun={a.cpu_dryrun}')
assert a.cpu_dryrun or torch.cuda.is_available()

# audio → wav 16k (cache di out/wav16)
W = os.path.join(a.out, 'wav16'); os.makedirs(W, exist_ok=True)
def wav(n):
    p = os.path.join(W, n + '.wav')
    if not os.path.exists(p):
        y, _ = librosa.load(os.path.join(a.dev, 'clips', n), sr=16000, mono=True); sf.write(p, y.astype(np.float32), 16000)
    return p
paths = [wav(n) for n in names]; log('audio siap')

# (A) Qwen3-ASR base, dua pass — resume per baris
def done_ids(path):
    return {l.split('\t')[0] for l in open(path, encoding='utf-8')} if os.path.exists(path) else set()
qwen = None
for tag, lang in (() if a.cpu_dryrun else (('none', None), ('id', 'Indonesian'))):
    outp = os.path.join(a.out, f'hyp_base_{tag}.tsv'); have = done_ids(outp)
    todo = [(n, p) for n, p in zip(names, paths) if n not in have]
    log(f'qwen base language={lang}: sudah {len(have)}, sisa {len(todo)}')
    if not todo: continue
    if qwen is None:
        from qwen_asr import Qwen3ASRModel
        qwen = Qwen3ASRModel.from_pretrained('Qwen/Qwen3-ASR-1.7B', max_inference_batch_size=32, dtype=torch.bfloat16, device_map='cuda'); log('qwen base dimuat')
    with open(outp, 'a', encoding='utf-8') as f:
        for i in range(0, len(todo), 16):
            seg = todo[i:i+16]; res = qwen.transcribe(audio=[p for _, p in seg], language=lang)
            for (n, _), r in zip(seg, res):
                t = (r.text if hasattr(r, 'text') else str(r)).replace('\n', ' ').replace('\t', ' ').strip(); f.write(f'{n}\t{t}\n')
            f.flush(); log(f'DENYUT qwen[{tag}] {min(i+16, len(todo))}/{len(todo)}')
if qwen is not None: del qwen; torch.cuda.empty_cache()

# (B) MMS_FA penjajaran + WavLM embedding per kata
import torchaudio
from transformers import WavLMModel, Wav2Vec2FeatureExtractor
dev = 'cpu' if a.cpu_dryrun else 'cuda'
bundle = torchaudio.pipelines.MMS_FA; fa_model = bundle.get_model(with_star=False).to(dev).eval(); tokenizer = bundle.get_tokenizer(); aligner = bundle.get_aligner()
fe = Wav2Vec2FeatureExtractor.from_pretrained('microsoft/wavlm-base-plus'); wl = WavLMModel.from_pretrained('microsoft/wavlm-base-plus').to(dev).eval()
log('MMS_FA + WavLM dimuat')
DIAC = str.maketrans('éèêëěáàâäóòôöúùûüíìîïÉÈÊËĚÁÀÂÄÓÒÔÖÚÙÛÜÍÌÎÏ', 'eeeeeaaaaoooouuuuiiiiEEEEEAAAAOOOOUUUUIIII')
def fa_token(w):  # bentuk kata untuk kamus MMS_FA: huruf a-z dan apostrof
    return re.sub(r"[^a-z']", '', w.translate(DIAC).lower())
n_emb = 0
for k, n in enumerate(names):
    outn = os.path.join(a.out, 'emb', n.replace('.mp3', '') + '.npz')
    if os.path.exists(outn): n_emb += 1; continue
    words = normalize_text(ref[n]).split(); toks = [fa_token(w) for w in words]
    keep = [i for i, t in enumerate(toks) if t]
    y, _ = sf.read(paths[k], dtype='float32'); x = torch.from_numpy(y)[None].to(dev)
    with torch.inference_mode():
        em, _ = fa_model(x); spans = aligner(em[0], tokenizer([toks[i] for i in keep]))
        feats = fe(y, sampling_rate=16000, return_tensors='pt').input_values.to(dev)
        hs = wl(feats, output_hidden_states=True).hidden_states
    n_fr = em.shape[1]; ratio = x.shape[1] / n_fr; hs6 = hs[6][0].float().cpu().numpy(); hsl = hs[-1][0].float().cpu().numpy(); n_h = hs6.shape[0]
    starts = np.full(len(words), -1.0); ends = np.full(len(words), -1.0); e6 = np.zeros((len(words), hs6.shape[1]), np.float16); el = np.zeros_like(e6)
    for i, sp in zip(keep, spans):
        f0, f1 = sp[0].start, sp[-1].end; starts[i] = f0 * ratio / 16000; ends[i] = f1 * ratio / 16000
        h0, h1 = min(int(f0 * n_h / n_fr), n_h - 1), max(min(int(f1 * n_h / n_fr), n_h), int(f0 * n_h / n_fr) + 1)
        e6[i] = hs6[h0:h1].mean(0); el[i] = hsl[h0:h1].mean(0)
    np.savez_compressed(outn, words=np.array(words, dtype=object), start=starts, end=ends, emb6=e6, emb_last=el, aligned=np.array([i in keep for i in range(len(words))]))
    n_emb += 1
    if n_emb % 16 == 0: log(f'DENYUT align/emb {n_emb}/{len(names)}')
json.dump({'n_clips': len(names), 'n_emb': n_emb, 'elapsed_s': round(time.time() - T0)}, open(os.path.join(a.out, 'manifest_f1.json'), 'w'))
log(f'SELESAI n={len(names)} emb={n_emb}')
