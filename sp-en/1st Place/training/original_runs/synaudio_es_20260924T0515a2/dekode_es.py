"""Dekode Qwen3-ASR (base HF atau checkpoint SFT lokal) atas folder wav 16k → TSV (nama\tteks). RESUME per baris (skip-done), DENYUT tiap batch.
DOKCEK qwen-asr 0.0.6 (f1_base_dev.py jv lulus runtime; eval_qwen.py nah): Qwen3ASRModel.from_pretrained(path, max_inference_batch_size, dtype, device_map='cuda')
  .transcribe(audio=[path...], language=None|'Spanish'|'English') → objek .text. Jebakan §2.6: device_map WAJIB (default CPU 40× lambat).
Batas token: p99 huruf/dtk devset 17,7 × 60 dtk ≈ 1.060 huruf → max_new_tokens dinaikkan ke 1024 bila atribut tersedia (pelajaran nah §3: pemotongan senyap)."""
import argparse, os, time, torch
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--wav', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--lang', default='none'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--batch', type=int, default=8); ap.add_argument('--maxnew', type=int, default=1024)
a = ap.parse_args(); lang = None if a.lang.lower() == 'none' else a.lang
def log(*x): print(f'[{time.strftime("%H:%M:%S")}]', *x, flush=True)
files = sorted(f for f in os.listdir(a.wav) if f.endswith('.wav'))
if a.limit: files = files[:a.limit]
have = {l.split('\t')[0] for l in open(a.out, encoding='utf-8')} if os.path.exists(a.out) else set()
todo = [f for f in files if f not in have]; log(f'model={a.model} lang={lang} klip={len(files)} sudah={len(have)} sisa={len(todo)}')
if not todo: log('SELESAI (tak ada sisa)'); raise SystemExit(0)
assert torch.cuda.is_available(), 'CUDA tidak tersedia'
from qwen_asr import Qwen3ASRModel
qwen = Qwen3ASRModel.from_pretrained(a.model, max_inference_batch_size=a.batch, dtype=torch.bfloat16, device_map='cuda')
set_ok = []
for obj, nm in ((qwen, 'max_new_tokens'), (getattr(qwen, 'model', None), 'generation_config')):
    if obj is None: continue
    if nm == 'max_new_tokens' and hasattr(obj, nm): setattr(obj, nm, a.maxnew); set_ok.append('qwen.max_new_tokens')
    if nm == 'generation_config' and hasattr(obj, nm) and obj.generation_config is not None: obj.generation_config.max_new_tokens = a.maxnew; set_ok.append('model.generation_config.max_new_tokens')
log('model dimuat; batas token diset di:', set_ok or 'TIDAK ADA ATRIBUT (pakai bawaan lib — periksa pemotongan!)')
with open(a.out, 'a', encoding='utf-8') as o:
    for i in range(0, len(todo), a.batch):
        seg = todo[i:i + a.batch]; res = qwen.transcribe(audio=[os.path.join(a.wav, f) for f in seg], language=lang)
        assert len(res) == len(seg), (len(res), len(seg))
        for f, r in zip(seg, res):
            t = (r.text if hasattr(r, 'text') else str(r)).replace('\t', ' ').replace('\n', ' ').strip(); o.write(f'{f}\t{t}\n')
        o.flush(); log(f'DENYUT {os.path.basename(a.out)} {min(i + a.batch, len(todo))}/{len(todo)}')
n = sum(1 for _ in open(a.out, encoding='utf-8')); assert n == len(files), f'baris {n} != klip {len(files)}'; log(f'SELESAI n={n} → {a.out}')
