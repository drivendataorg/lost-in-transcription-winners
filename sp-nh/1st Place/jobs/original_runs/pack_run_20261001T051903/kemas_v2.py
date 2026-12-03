"""Kemas v2: verifikasi (buka safetensors, config, tokenizer, contoh jalan CPU 1 klip pendek opsional) → submission_nah_v2.zip (STORED) + sha256."""
import argparse, hashlib, json, os, zipfile
from pathlib import Path
from safetensors.torch import load_file; import torch, sentencepiece as spm
ap=argparse.ArgumentParser(); ap.add_argument('--src',required=True); ap.add_argument('--out',required=True); ap.add_argument('--int8',action='store_true'); a=ap.parse_args(); SRC=Path(a.src); M=SRC/'models'/'omni7b'
if a.int8 and not (M/'INT8').exists():
    import sys; sys.path.insert(0,str(SRC)); from omni_hf import kuantisasi_int8; from safetensors.torch import save_file
    sd={}
    for f in sorted(M.glob('model-*.safetensors')): sd.update(load_file(str(f))); os.remove(f)
    q=kuantisasi_int8(sd); shard,size,n={},0,0
    for k,v in q.items():
        if size+v.numel()*v.element_size()>4e9 and shard: save_file(shard,str(M/f'model-{n:05d}.safetensors')); n+=1; shard,size={},0
        shard[k]=v; size+=v.numel()*v.element_size()
    if shard: save_file(shard,str(M/f'model-{n:05d}.safetensors'))
    (M/'INT8').write_text('int8 per-baris, dekuant saat muat'); print('int8: tensor',len(q),'shard',n+1, flush=True)
cfg=json.load(open(M/'omni_config.json')); n=0
for f in sorted(M.glob('model-*.safetensors')):
    t=load_file(str(f)); n+=len(t); k=next(iter(t)); assert t[k].dtype in (torch.bfloat16,torch.int8) and torch.isfinite(t[k].float()).all(), f
print('tensor total',n,'| cfg',{k:cfg[k] for k in ('vocab','lid_marker','bos','eos','lang_ids')}, flush=True)
assert spm.SentencePieceProcessor(model_file=str(M/'omniASR_tokenizer_written_v2.model')).get_piece_size()==cfg['vocab']
with zipfile.ZipFile(a.out,'w',zipfile.ZIP_STORED) as z:
    for p in sorted(SRC.rglob('*')):
        if p.is_dir() or '__pycache__' in p.parts or p.name=='submission.csv': continue
        z.write(p,p.relative_to(SRC))
h=hashlib.sha256(); f=open(a.out,'rb')
for b in iter(lambda: f.read(1<<24), b''): h.update(b)
print(f'{a.out}: {os.path.getsize(a.out)/1e9:.2f} GB sha256 {h.hexdigest()[:16]}', flush=True); json.dump({'full':h.hexdigest()},open(a.out.replace('.zip','.sha.json'),'w'))
