"""kemas_es.py — rakit submission.zip es-en: salin main.py + lit_es.py + assets/{ckpt_r2,ckpt_r1,base} (tanpa state optimizer), verifikasi dengan
MEMBUKA (config.json, safetensors terbaca, tensor sampel finite, chat_template.json ada), zip STORED (bobot tak terkompres), sha256, ukuran.
Pakai: kemas_es.py --r2 DIR --r1 DIR --base DIR --src DIR(main.py,lit_es.py) --out submission.zip . Tanpa fallback."""
import argparse, hashlib, json, os, shutil, zipfile
from pathlib import Path
from safetensors.torch import load_file
import torch
ap = argparse.ArgumentParser(); [ap.add_argument(f'--{k}', required=True) for k in ('r2', 'r1', 'base', 'src', 'out')]
ap.add_argument('--r2ft', default=None)   # v3: aset ke-4 (r2 + SFT devset penuh) → assets/ckpt_r2ft
ap.add_argument('--whisper', default=None)   # v4: faster-whisper large-v3 (ct2) → assets/whisper_lv3
ap.add_argument('--vibevoice', default=None); ap.add_argument('--qwentok', default=None)   # v6: VibeVoice-ASR (HF) + tokenizer Qwen2.5-7B
ap.add_argument('--stage', default=None); a = ap.parse_args()
if a.stage is None:   # release: default stage folder under $LIT_DATA (was a fixed folder in the VM home)
    if not os.environ.get('LIT_DATA'): raise SystemExit('kemas_es.py: pass --stage or set LIT_DATA')
    a.stage = os.path.join(os.environ['LIT_DATA'], 'kemas_stage')
ST = Path(a.stage); shutil.rmtree(ST, ignore_errors=True); (ST / 'assets').mkdir(parents=True)
for f in ('main.py', 'inferensi.py', 'lit_es.py'): shutil.copy(Path(a.src) / f, ST / f)
if (Path(a.src) / 'tahap_vllm.py').exists(): shutil.copy(Path(a.src) / 'tahap_vllm.py', ST / 'tahap_vllm.py')   # v6b
VV_KODE = Path(a.src) / 'vv_kode'   # release (repair R13): the vendored VibeVoice code ships once, in submission/vv_kode
if not VV_KODE.is_dir(): VV_KODE = Path(a.src).resolve().parents[2] / 'submission' / 'vv_kode'
if VV_KODE.is_dir(): shutil.copytree(VV_KODE, ST / 'vv_kode', ignore=shutil.ignore_patterns('__pycache__'))   # v6
IGN = shutil.ignore_patterns('optimizer.pt', 'scheduler.pt', 'rng_state*', 'trainer_state.json', 'training_args.bin', '.complete', '*.lock', '.gitattributes', 'README.md')
ASET = [('ckpt_r2', a.r2), ('ckpt_r1', a.r1), ('base', a.base)] + ([('ckpt_r2ft', a.r2ft)] if a.r2ft else [])
for tag, d in ASET:
    d = Path(d); assert (d / 'config.json').exists() and list(d.glob('*.safetensors')), f'model tidak utuh: {d}'
    for f in d.glob('*.safetensors'):
        t = load_file(str(f)); k = next(iter(t)); assert torch.isfinite(t[k]).all(), f'tensor non-finite {f}'; print(f'buka {tag}/{f.name}: {len(t)} tensor OK', flush=True); del t
    assert (d / 'chat_template.json').exists() and (d / 'preprocessor_config.json').exists(), f'{tag}: chat_template/preprocessor hilang (§2.6)'
    shutil.copytree(d, ST / 'assets' / tag, ignore=IGN)
if a.whisper:   # v4: aset ct2 (struktur BERBEDA dari HF: model.bin + config.json + tokenizer.json + vocabulary.txt)
    d = Path(a.whisper); mb = d / 'model.bin'
    assert mb.exists() and mb.stat().st_size > 2e9, f'whisper model.bin hilang/kekecilan: {mb}'
    for f in ('config.json', 'tokenizer.json', 'preprocessor_config.json'): assert (d / f).exists(), f'whisper {f} hilang'
    print(f'buka whisper/model.bin: {mb.stat().st_size/1e9:.2f} GB OK', flush=True)
    shutil.copytree(d, ST / 'assets' / 'whisper_lv3', ignore=IGN)

if a.vibevoice:   # v6: bobot HF VibeVoice-ASR (sharded safetensors) + tokenizer Qwen2.5-7B (json/txt saja)
    d = Path(a.vibevoice); sh = sorted(d.glob('*.safetensors')); assert (d / 'config.json').exists() and sh, f'vibevoice tak utuh: {d}'
    t = load_file(str(sh[0])); k = next(iter(t)); assert torch.isfinite(t[k].float()).all(), 'tensor vibevoice non-finite'; print(f'buka vibevoice/{sh[0].name}: {len(t)} tensor OK ({len(sh)} shard)', flush=True); del t
    shutil.copytree(d, ST / 'assets' / 'vibevoice_asr', ignore=IGN)
    q = Path(a.qwentok); assert (q / 'tokenizer.json').exists() and (q / 'tokenizer_config.json').exists(), f'tokenizer qwen tak utuh: {q}'
    shutil.copytree(q, ST / 'assets' / 'qwen25_tok', ignore=shutil.ignore_patterns('*.safetensors', '.cache', '*.md', '.gitattributes'))
    assert (ST / 'vv_kode' / 'vibevoice' / 'modular' / 'modeling_vibevoice_asr.py').exists(), 'vv_kode tak ikut'

with zipfile.ZipFile(a.out, 'w', zipfile.ZIP_STORED) as z:
    for p in sorted(ST.rglob('*')):
        if p.is_file(): z.write(p, p.relative_to(ST))
names = zipfile.ZipFile(a.out).namelist(); assert all(f in names for f in ('main.py', 'inferensi.py', 'lit_es.py')), 'main.py harus di ROOT zip'
h = hashlib.sha256()
with open(a.out, 'rb') as f:
    for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
print(json.dumps({'zip': a.out, 'GB': round(os.path.getsize(a.out) / 1e9, 2), 'sha256': h.hexdigest(), 'berkas': len(names)}), flush=True)
