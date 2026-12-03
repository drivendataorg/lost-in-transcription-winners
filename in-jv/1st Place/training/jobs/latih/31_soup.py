"""31_soup.py — model soup: rata-rata bobot (safetensors) beberapa checkpoint/final Qwen3-ASR (arsitektur sama) → direktori model baru + berkas processor.
Pakai: 31_soup.py --out DIR --models A B [C ...] [--bobot 0.5 0.5 ...]. Verifikasi: jumlah tensor & bentuk identik; hasil dibuka kembali (torch.load-able). Tanpa fallback."""
import argparse, json, os, shutil, glob
import torch
from safetensors.torch import load_file, save_file
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--models', nargs='+', required=True); ap.add_argument('--bobot', nargs='*', type=float, default=None); a = ap.parse_args()
w = a.bobot or [1.0 / len(a.models)] * len(a.models); assert len(w) == len(a.models) and abs(sum(w) - 1) < 1e-6, 'bobot harus berjumlah 1'
def shards(d):
    fs = sorted(glob.glob(os.path.join(d, '*.safetensors'))); assert fs, f'tidak ada safetensors di {d}'; return fs
acc = {}; names = None
for mi, (d, wi) in enumerate(zip(a.models, w)):
    cur = {}
    for f in shards(d): cur.update(load_file(f))
    if names is None: names = set(cur)
    assert set(cur) == names, f'kunci tensor beda di {d}: {len(set(cur) ^ names)} selisih'
    for k, v in cur.items():
        t = v.float() * wi; acc[k] = t if k not in acc else acc[k] + t
        if mi == 0: pass
    print(f'+ {d} bobot {wi:.3f} ({len(cur)} tensor)', flush=True)
os.makedirs(a.out, exist_ok=True)
ref = {}
for f in shards(a.models[0]): ref.update({k: v.dtype for k, v in load_file(f).items()})
out = {k: acc[k].to(ref[k]) for k in acc}
save_file(out, os.path.join(a.out, 'model.safetensors'), metadata={'format': 'pt'})
for fn in os.listdir(a.models[0]):
    if fn.endswith(('.json', '.txt')) and not fn.startswith('model.safetensors.index'): shutil.copy2(os.path.join(a.models[0], fn), os.path.join(a.out, fn))
chk = load_file(os.path.join(a.out, 'model.safetensors')); assert len(chk) == len(out) and all(torch.isfinite(chk[k]).all() for k in list(chk)[:50]), 'hasil soup tidak utuh'
open(os.path.join(a.out, '.complete'), 'w').write('soup'); json.dump({'models': a.models, 'bobot': w, 'n_tensor': len(out)}, open(os.path.join(a.out, 'soup.json'), 'w'), indent=1)
print('SOUP selesai', a.out, len(out), 'tensor', flush=True)
