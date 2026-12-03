"""50_kemas.py — kemas submisi v2: salin model (dir HF Qwen3-ASR hasil SFT/soup) ke submission_src_v2/assets/model, buat vocab_latih.tsv dari manifest teks latih
(untuk DIAG OOV), verifikasi dengan MEMBUKA (config.json, safetensors terbaca, tensor finite sampel), zip penuh + zip pipeline-only (smoke), sha256, ukuran.
Pakai: 50_kemas.py --model /path/final --out submission_v2.zip [--manifest v2/data/manifest] . Tanpa fallback."""
import argparse, hashlib, json, os, shutil, sys, zipfile, collections, re
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--out', required=True); ap.add_argument('--manifest', default='v2/data/manifest'); ap.add_argument('--src', default='submission_src_v2')
ap.add_argument('--whisper', default='', help='dir Whisper-large-v3 (v9)'); ap.add_argument('--w1', default='', help='dir w2v-BERT CTC (v9)')
ap.add_argument('--lm', default='', help='KenLM .bin (v9)'); ap.add_argument('--unigram', default='', help='daftar unigram (v9)')
a = ap.parse_args()
SRC = Path(a.src); ASSET = SRC / 'assets' / 'model'
from safetensors.torch import load_file
import torch
m = Path(a.model); assert (m / 'config.json').exists() and list(m.glob('*.safetensors')), f'model tidak utuh: {m}'
for f in m.glob('*.safetensors'):
    t = load_file(str(f)); k = next(iter(t)); assert torch.isfinite(t[k]).all(), f'tensor non-finite di {f.name}'; print(f'buka {f.name}: {len(t)} tensor OK', flush=True)
if ASSET.exists(): shutil.rmtree(ASSET)
ASSET.parent.mkdir(parents=True, exist_ok=True); shutil.copytree(m, ASSET, ignore=shutil.ignore_patterns('optimizer.pt', 'scheduler.pt', 'rng_state*', 'trainer_state.json', 'training_args.bin', '.complete'))
# --- aset v9: Whisper + W1 + LM (TANPA fallback: bila argumen diberi, isinya wajib utuh) ---
def salin_aset(sumber, tujuan, wajib):
    src = Path(sumber); dst = SRC / 'assets' / tujuan
    assert src.exists(), f'aset v9 tidak ada: {src}'
    for f in wajib: assert (src / f).exists(), f'aset v9 tak utuh: {src}/{f}'
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('optimizer.pt', 'scheduler.pt', 'rng_state*', 'trainer_state.json', 'training_args.bin', '.complete', '.ok'))
    print(f'aset {tujuan}: {sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())/1e9:.2f} GB', flush=True)
if a.whisper: salin_aset(a.whisper, 'whisper', ['config.json', 'preprocessor_config.json', 'tokenizer_config.json'])
if a.w1: salin_aset(a.w1, 'w1', ['config.json', 'vocab.json', 'preprocessor_config.json'])
if a.lm or a.unigram:
    d = SRC / 'assets' / 'lm'; d.mkdir(parents=True, exist_ok=True)
    assert a.lm and a.unigram, 'LM dan unigram harus diberikan bersama'
    assert Path(a.lm).exists() and Path(a.unigram).exists(), 'berkas LM/unigram tidak ada'
    shutil.copy(a.lm, d / 'jv_5g.bin'); shutil.copy(a.unigram, d / 'unigrams.txt')
    print(f'aset lm: {(d/"jv_5g.bin").stat().st_size/1e6:.0f} MB + unigram {(d/"unigrams.txt").stat().st_size/1e6:.1f} MB', flush=True)
c = collections.Counter()
for fn in ('jember', 'slr35', 'slr41', 'cv_jv', 'cv_id', 'dev'):
    p = Path(a.manifest) / f'{fn}.jsonl'
    if p.exists():
        for l in open(p, encoding='utf-8'):
            for w in re.sub(r"[.,?!\"';:]", ' ', json.loads(l)['text']).lower().split(): c[w] += 1
with open(SRC / 'vocab_latih.tsv', 'w', encoding='utf-8') as f:
    for w, n in c.most_common(): f.write(f'{w}\t{n}\n')
def zipdir(out, include_assets):
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED if not include_assets else zipfile.ZIP_STORED) as z:
        for p in SRC.rglob('*'):
            if p.is_dir() or 'wav16' in p.parts or p.name == 'submission.csv' or p.name == 'main_smoke.py': continue
            if not include_assets and 'assets' in p.parts: continue
            if not include_assets and p.name == 'main.py':   # zip pipeline-only (smoke): main.py = main_smoke.py (placeholder, tanpa model) — build terpisah, bukan fallback
                z.write(SRC / 'main_smoke.py', 'main.py'); continue
            z.write(p, p.relative_to(SRC))
    h = hashlib.sha256(open(out, 'rb').read(1 << 30)).hexdigest()[:16] if os.path.getsize(out) < (1 << 30) else 'sha(partial)'
    print(f'{out}: {os.path.getsize(out)/1e9:.2f} GB', flush=True); return h
h1 = zipdir(a.out, True); h2 = zipdir(a.out.replace('.zip', '_pipe.zip'), False)
print(json.dumps({'zip': a.out, 'model': str(m), 'vocab': len(c)}), flush=True)
